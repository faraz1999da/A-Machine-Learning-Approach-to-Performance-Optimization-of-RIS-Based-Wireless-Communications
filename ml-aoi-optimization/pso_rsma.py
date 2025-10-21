import numpy as np
import torch
from uuid import uuid4

# Assuming RSMA environment is defined as provided
# Import your RSMA environment here
from envs import RSMA_2  # Uncomment and adjust if needed
from envs.RSMA_2 import process_power_action

class PSO:
    def __init__(self, env, n_particles=30, w=0.7, c1=1.4, c2=1.4, max_iterations=100):
        """
        Initialize PSO for the RSMA environment.
        
        Args:
            env: RSMA environment instance.
            n_particles: Number of particles in the swarm.
            w: Inertia weight.
            c1: Cognitive coefficient (personal best).
            c2: Social coefficient (global best).
            max_iterations: Maximum number of PSO iterations.
        """
        self.env = env
        self.n_particles = n_particles
        self.w = w
        self.c1 = c1
        self.c2 = c2
        self.max_iterations = max_iterations
        
        # Action space dimensions
        self.action_dim = env.action_space.shape[0]
        self.low = env.action_space.low
        self.high = env.action_space.high
        
        # Initialize particles: positions, velocities, personal bests
        self.positions = np.random.uniform(self.low, self.high, (n_particles, self.action_dim))
        self.velocities = np.random.uniform(-1, 1, (n_particles, self.action_dim)) * (self.high - self.low)
        self.pbest_positions = self.positions.copy()
        self.pbest_scores = np.full(n_particles, -np.inf)
        self.gbest_position = self.positions[0].copy()
        self.gbest_score = -np.inf
        
    def evaluate_fitness(self, position):
        """
        Evaluate the fitness of a particle by running an episode with fixed actions.
        
        Args:
            position: Action vector (transmit powers, decoding orders, phase shifts).
            
        Returns:
            float: Cumulative reward for the episode.
        """
        state = self.env.reset()
        total_reward = 0
        done = False
        action = torch.tensor(position, dtype=torch.float32)
        
        while not done:
            state, reward, done, _ = self.env.step(action)
            total_reward += reward
            
        return total_reward
    
    def clip_position(self, position):
        """
        Clip particle position to action space bounds and enforce power constraints.
        
        Args:
            position: Particle's action vector.
            
        Returns:
            np.ndarray: Clipped and constrained action vector.
        """
        # Clip to action space bounds
        position = np.clip(position, self.low, self.high)
        
        # Enforce power constraints using process_power_action
        n_message_parts = self.env.n_message_parts
        powers = torch.tensor(position[:n_message_parts], dtype=torch.float32)
        constrained_powers = process_power_action(powers, self.env.n_users, self.env.SUBMESSAGES, self.env.POWER_MAX)
        position[:n_message_parts] = constrained_powers.numpy()
        
        return position
    
    def optimize(self):
        """
        Run PSO optimization.
        
        Returns:
            tuple: (best action vector, best cumulative reward).
        """
        for iteration in range(self.max_iterations):
            # Evaluate fitness for all particles
            for i in range(self.n_particles):
                fitness = self.evaluate_fitness(self.positions[i])
                if fitness > self.pbest_scores[i]:
                    self.pbest_scores[i] = fitness
                    self.pbest_positions[i] = self.positions[i].copy()
                if fitness > self.gbest_score:
                    self.gbest_score = fitness
                    self.gbest_position = self.positions[i].copy()
            
            # Update velocities and positions
            for i in range(self.n_particles):
                r1, r2 = np.random.random(2)
                # Velocity update
                self.velocities[i] = (self.w * self.velocities[i] +
                                    self.c1 * r1 * (self.pbest_positions[i] - self.positions[i]) +
                                    self.c2 * r2 * (self.gbest_position - self.positions[i]))
                # Position update
                self.positions[i] += self.velocities[i]
                # Clip position to bounds and enforce constraints
                self.positions[i] = self.clip_position(self.positions[i])
            
            # Optional: Print progress
            if (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}/{self.max_iterations}, Best Reward: {self.gbest_score:.2f}")
        
        return self.gbest_position, self.gbest_score

# Example usage
if __name__ == "__main__":
    # Initialize environment
    env = RSMA_2(n_users=4, seed=42)
    
    # Initialize PSO
    pso = PSO(env, n_particles=100, w=0.9, c1=2.0, c2=1.4, max_iterations=100000)
    
    # Run optimization
    best_action, best_reward = pso.optimize()
    print(f"Best Action: {best_action}")
    print(f"Best Cumulative Reward: {best_reward}")