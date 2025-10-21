import numpy as np
import torch
import concurrent.futures
from functools import partial

# Assuming your RSMA environment class is already defined and imported.
# Ensure process_power_action is also accessible.
from envs import RSMA_2 
from envs.RSMA_2 import process_power_action # Assuming this utility function is available

################################################
# 1. Policy Definition (The parameters to optimize)
################################################

class LinearPolicy:
    """
    Maps state (AoI) to action (Power, Decoding Order, Phases) using a linear layer.
    """
    def __init__(self, obs_dim, act_dim, env):
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        # W: (act_dim x obs_dim), B: (act_dim)
        self.W = np.random.uniform(-1/np.sqrt(obs_dim), 1/np.sqrt(obs_dim), (act_dim, obs_dim)).astype(np.float32)
        self.B = np.zeros(act_dim, dtype=np.float32)
        self.param_dim = self.W.size + self.B.size
        
        self.low = env.action_space.low
        self.high = env.action_space.high
        self.n_message_parts = env.n_message_parts
        self.n_users = env.n_users
        self.SUBMESSAGES = env.SUBMESSAGES
        self.POWER_MAX = env.POWER_MAX

    def get_params(self):
        """Flatten parameters (W and B) into a single vector (theta)."""
        return np.concatenate([self.W.flatten(), self.B])

    def set_params(self, theta):
        """Load parameters from a single vector (theta)."""
        W_size = self.W.size
        self.W = theta[:W_size].reshape(self.W.shape)
        self.B = theta[W_size:]

    def act(self, obs):
        """
        Calculates the state-dependent action, clips it, and applies power constraints.
        """
        obs = np.asarray(obs, dtype=np.float32)
        # Linear transformation: raw_action = W @ obs + B
        raw_action = self.W @ obs + self.B
        
        # 1. Clip raw output to environment's bounds
        action_clipped = np.clip(raw_action, self.low, self.high)
        
        # 2. Apply power constraint logic (required by your RSMA environment)
        action_tensor = torch.tensor(action_clipped, dtype=torch.float32)
        
        # Separate power part
        powers_in = action_tensor[:self.n_message_parts]
        
        # Apply the complex power constraint logic from your environment
        constrained_powers = process_power_action(powers_in, self.n_users, self.SUBMESSAGES, self.POWER_MAX)
        
        # Reconstruct the final action vector
        final_action = action_tensor.clone()
        final_action[:self.n_message_parts] = constrained_powers
        
        return final_action


################################################
# 2. Evaluation Function (Rollout)
################################################

def evaluate_policy_return(env_seed, policy_params, env_factory, temp_policy_model):
    """
    Runs an episode with a perturbed policy (theta_i) and returns the discounted reward.
    This function is designed to be executed in parallel.
    """
    # Create a fresh environment and policy instance for isolation
    env = env_factory(seed=env_seed)
    policy = temp_policy_model(env.observation_space.shape[0], env.action_space.shape[0], env)
    policy.set_params(policy_params)
    
    obs = env.reset()
    episode_reward = 0
    done = False
    Gamma = 0.99
    discount_factor = 1.0
    
    while not done:
        action = policy.act(obs)
        obs, reward, done, _ = env.step(action)
        episode_reward += discount_factor * reward
        discount_factor *= Gamma
    
    env.close()
    return episode_reward


################################################
# 3. Main ES Training Loop
################################################

def train_es(env_factory, config):
    """Evolution Strategies training loop."""
    
    # 1. Setup
    temp_env = env_factory()
    obs_dim = temp_env.observation_space.shape[0]
    act_dim = temp_env.action_space.shape[0]
    
    # Initialize Base Policy and Parameters
    base_policy = LinearPolicy(obs_dim, act_dim, temp_env)
    theta_base = base_policy.get_params()
    param_dim = theta_base.size
    temp_env.close()

    # Hyperparameters
    N = config['population_size']
    sigma = config['sigma']
    alpha = config['learning_rate']
    max_iterations = config['max_iterations']
    
    best_score = -np.inf
    best_params = theta_base.copy()

    # Function to evaluate a single worker (for parallelism)
    eval_func = partial(evaluate_policy_return, env_factory=env_factory, temp_policy_model=LinearPolicy)
    worker_seeds = np.random.randint(0, 100000, size=N)

    print(f"Starting ES training. Policy Parameter Dimension: {param_dim}")

    for iteration in range(max_iterations):
        # Dynamic sigma (Optional, but often helpful)
        current_sigma = sigma * (1.0 - iteration / max_iterations) # Simple linear decay
        
        # 2. Generate a Population (Parameter Perturbation)
        # epsilon: N samples of noise, each param_dim long
        epsilon = np.random.randn(N, param_dim).astype(np.float32)
        population = theta_base + current_sigma * epsilon
        rewards = np.zeros(N)
        
        # 3. Evaluate Performance (Parallel Evaluation)
        with concurrent.futures.ThreadPoolExecutor(max_workers=N) as executor:
            future_to_reward = {
                executor.submit(eval_func, worker_seeds[i], population[i]): i 
                for i in range(N)
            }
            for future in concurrent.futures.as_completed(future_to_reward):
                i = future_to_reward[future]
                try:
                    rewards[i] = future.result()
                except Exception as exc:
                    print(f'Worker {i} failed: {exc}')
                    rewards[i] = -1e9 # Assign a very low reward on failure

        # 4. Parameter Update (Gradient Estimation)
        
        # Check for better policy in the population
        max_pop_reward = np.max(rewards)
        if max_pop_reward > best_score:
            best_score = max_pop_reward
            best_params = population[np.argmax(rewards)].copy()

        # Compute standardized rewards (Z-score normalization for stability)
        std_reward = np.std(rewards)
        if std_reward > 1e-8:
            A_norm = (rewards - np.mean(rewards)) / std_reward
        else:
            A_norm = np.zeros_like(rewards)
            
        # Estimate the gradient of the expected reward: Gradient = 1/N * sum(R_norm_i * epsilon_i)
        gradient_estimate = np.dot(epsilon.T, A_norm) / N
        
        # Update the base parameters
        theta_base += alpha * gradient_estimate
        base_policy.set_params(theta_base)

        # Log Progress
        mean_reward = np.mean(rewards)
        print(f"Iter {iteration+1}/{max_iterations}: Mean Reward = {mean_reward:.2f}, Max Pop Reward = {max_pop_reward:.2f}, Best Ever: {best_score:.2f}, Sigma: {current_sigma:.4f}")

    # Return the best policy parameters found
    final_policy = LinearPolicy(obs_dim, act_dim, env_factory())
    final_policy.set_params(best_params)
    return final_policy, best_score

################################################
# 4. Example Usage
################################################

if __name__ == '__main__':
    
    # You must define your environment factory function
    def make_rsma_env(seed=None):
        """Factory function to create RSMA environments."""
        # Note: Replace RSMA_2 with the actual class name if different
        env = RSMA_2(n_users=2, seed=seed) 
        return env

    # ES Hyperparameters (Tune these!)
    es_config = {
        'population_size': 32,      # N: Number of workers/samples per iteration
        'sigma': 0.1,               # Initial Noise scale
        'learning_rate': 0.05,      # Alpha: Step size for parameter update
        'max_iterations': 300,      # Number of generations
    }

    # Run Training
    final_policy, best_reward = train_es(make_rsma_env, es_config)
    
    print("\nTraining Finished.")
    print(f"Best Cumulative Discounted Reward: {best_reward:.2f}")

    # You can now save final_policy.get_params() for deployment/testing