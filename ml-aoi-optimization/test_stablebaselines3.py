import numpy as np
import gymnasium as gym
from stable_baselines3 import DDPG, PPO
from envs import RSMA # Assuming RSMA is defined in 'envs.py' or in the same script
import sys
import torch


# --- 1. Load the Trained Model and Initialize the Environment ---
MODEL_FILE = "RSMA.pt"
# MODEL_FILE = "RSMA_20users_20risElements_DDPG.pt"
# MODEL_FILE = "model.pt"
NUM_EPISODES = 100
LOG_FILE = "file.txt"
N_USERS = 4 # The environment was trained with 4 users


# if sys.argv:
#   # Create the evaluation environment instance
# #   print(sys.argv)
eval_env = RSMA(n_users=N_USERS) 

# Load the trained DDPG model
try:
    model = PPO.load(MODEL_FILE, env=eval_env)
    # model = torch.load(MODEL_FILE)
    # model = PPO.load(MODEL_FILE, env=eval_env)
    print(f"Successfully loaded model: {MODEL_FILE}")
except Exception as e:
    print(f"Error loading model: {e}")
    # Exit if model fails to load
    exit()

# --- 2. Evaluation Loop ---
episode_returns = []

for episode in range(NUM_EPISODES):
    # Reset the environment for a new episode
    obs = eval_env.reset()
    done = False
    episode_reward = 0.0

    # Run the episode until termination
    while not done:
        # Predict the action using the trained model
        # 'deterministic=True' ensures the policy is used without exploration noise
        # action, _ = model.predict(obs, deterministic=True)
        # print(obs)
        # power_actions = action[:eval_env.n_message_parts]
        # print(f"Power min: {np.min(power_actions)}, Power max: {np.max(power_actions)}")
        # This is for random policy
        action = eval_env.action_space.sample()

        
        # Take a step in the environment
        obs, reward, done, info = eval_env.step(action)
        
        # Accumulate the reward
        episode_reward += reward
        
 

    # Record the total return (reward) for the episode
    episode_returns.append(episode_reward)

    print(f"Episode {episode + 1}/{NUM_EPISODES}: Return = {episode_reward:.2f}")

# --- 3. Calculate Average and Save to File ---

# Calculate the average return
average_return = np.mean(episode_returns)

# Prepare the content for the log file
log_content = (
    # f"--- Evaluation Results ---\n"
    # f"Total Episodes: {NUM_EPISODES}\n"
    f"{average_return:.4f}\n"
    # f"Standard Deviation of Returns: {np.std(episode_returns):.4f}\n"
)

# Save the average return to 'log.txt'
with open(LOG_FILE, 'a') as f:
    f.write(log_content)

print("\n" + "="*40)
print("Evaluation Complete.")
print(f"Average Return: {average_return:.4f}")
print(f"Results saved to '{LOG_FILE}'")
print("="*40)