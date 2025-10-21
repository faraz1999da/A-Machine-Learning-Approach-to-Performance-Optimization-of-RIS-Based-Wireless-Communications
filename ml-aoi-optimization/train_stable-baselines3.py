import gymnasium as gym

from stable_baselines3 import PPO, DDPG, TD3
from stable_baselines3.common.env_util import make_vec_env
from envs import RSMA, NOMA, TDMA
# vec_env = make_vec_env(RSMA, n_envs=4)
from stable_baselines3.common.callbacks import BaseCallback

class StateAndDiscountedRewardCallback(BaseCallback):
    """
    A custom callback to log the current observation (state) and discounted episode return during training.
    """
    def __init__(self, log_freq: int, gamma: float = 0.99, verbose: int = 0):
        super().__init__(verbose)
        self.log_freq = log_freq  # How often to log the state (in steps)
        self.gamma = gamma  # Discount factor, matching DDPG's internal gamma
        self.episode_rewards = []  # Store rewards for the current episode
        self.current_episode = 0  # Track episode number

    def _on_step(self) -> bool:
        # Get the current reward and done flag
        reward = self.locals.get('rewards')[0]  # Single env, so take first reward
        done = self.locals.get('dones')[0]  # Single env, so take first done flag

        # Append the reward to the current episode's reward list
        self.episode_rewards.append(reward)

        # Log state if needed
        if self.n_calls % self.log_freq == 0:
            current_obs = self.locals.get('new_obs')
            if current_obs is not None:
                state = current_obs[0]  # Single env, take first observation
                # print(f"\n--- Timestep: {self.num_timesteps} ---")
                # print(f"Current State (Observation): {state}")
                # print("-" * 30)

        # When episode ends, compute and log discounted return
        if done:
            # Calculate discounted return
            discounted_return = 0.0
            for t, reward in enumerate(self.episode_rewards):
                discounted_return += (self.gamma ** t) * reward
            # Log to TensorBoard
            self.logger.record('rollout/discounted_ep_rew_mean', discounted_return)
            # Reset episode rewards for the next episode
            self.episode_rewards = []
            self.current_episode += 1

        return True




# Linear schedule from initial_lr to 0
def linear_schedule(initial_value):
    def func(progress_remaining: float) -> float:
        """Decreases learning rate linearly."""
        return progress_remaining * initial_value
    return func


policy_kwargs = dict(
    net_arch=dict(pi=[128, 128, 128], vf=[128, 128, 128])
)
    # net_arch=[128, 128, 128],  # Two hidden layers with 64 neurons each,
                     



# 1. Define the initial learning rate
initial_learning_rate = 3e-4

# # Initialize the environment and model
model = PPO(
    "MlpPolicy",
    RSMA(n_users=4),  # Ensure RSMA is imported from your envs module
    batch_size=256,
    policy_kwargs=policy_kwargs,
    learning_rate=linear_schedule(initial_learning_rate),
    verbose=1,
   
    tensorboard_log='./logs/'  # Ensure a logs directory exists
)

# # Instantiate the callback with the same gamma as DDPG
state_logger = StateAndDiscountedRewardCallback(log_freq=2000, gamma=0.99)

# # Train the model
model.learn(total_timesteps=500000, callback=state_logger)
model.save("RSMA.pt")











