import torch
import numpy as np
from envs import RSMA,RSMA_NO_RIS,NOMA,TDMA 
from stable_baselines3 import PPO, DDPG
import sys
# Setup environment and configurations for inference/testing
# env = NOMA(n_users=20)
# env = NOMA(n_users=4)
# env = TDMA(n_users=4)
env = RSMA(n_users=4, seed=int(sys.argv[1]))
# env = NOMA(n_users=4, seed=int(sys.argv[1]))
# env = TDMA(n_users=4, seed=int(sys.argv[1]))
GAMMA = 1
num_episodes = 100


# Load the pretrained model
# actor_model = torch.load('./models/qppo-20users-40elmentsRIS-NOMA.pt')
# actor_model = torch.load('./models/qppo-20users-40elmentsRIS-RSMA.pt')
# actor_model = torch.load('./rsma_2users_20ris_ppo.pt')
# actor_model = torch.load('./rsma_4users_20ris_ppo.pt')
# actor_model = torch.load('./rsma_6users_20ris_ppo.pt')
# actor_model = torch.load('./rsma_8users_20ris_ppo.pt')
# actor_model = torch.load('./rsma_4user_25ris_ppo.pt')
# actor_model = torch.load('./rsma_4user_30ris_ppo.pt')
# actor_model = torch.load('./rsma_4user_35ris_ppo.pt')
actor_model = torch.load('./rsma_4user_40ris_ppo.pt')

# actor_model = torch.load('./model_20_4_TDMA.pt')
# actor_model = torch.load('./model_20_4_RSMA.pt')
# actor_model = torch.load('./RSMA_20.zip')
# actor_model = torch.load('./model_20_4_NOMA.pt')
# actor_model = torch.load('./noma_4user_40ris_ppo.pt')
# actor_model = torch.load('./tdma_4user_25ris__ppo.pt')
# actor_model = torch.load('./tdma_4user_30ris__ppo.pt')
# actor_model = torch.load('./tdma_4user_35ris_ppo.pt')
# actor_model = torch.load('./tdma_4user_40ris_ppo.pt')
# actor_model = torch.load('./noma_4user_25ris_ppo.pt')
# actor_model = torch.load('./noma_4user_30ris_ppo.pt')
# actor_model = torch.load('./noma_4user_35ris_ppo.pt')
# actor_model = torch.load('./noma_4user_40ris_ppo.pt')
# actor_model = torch.load('./model_20_NOMA.pt')

# model_path = './model.pt'
# loaded_model = PPO.load(model_path, env=env) 

total_rewards = []

for episode in range(num_episodes):
    disc_epi_reward, disc_factor, state = 0, 1, env.reset()
    done = False
    episode_reward = 0

    while not done:
        # Preprocess the state if needed
        
        state_tensor = torch.tensor(state, dtype=torch.float32).unsqueeze(0)  
      
        
        with torch.no_grad():
            action = actor_model(state_tensor).squeeze(0).numpy()  
        

        # Step in the environment
        next_state, reward, done, info = env.step(action)
        # print(state)
        disc_epi_reward += disc_factor * reward
        disc_factor*= GAMMA
        # episode_reward += reward
        state = next_state

    total_rewards.append(disc_epi_reward)
    # print(np.percentile(total_rewards, 0.25 * 100))
    # print(f"Episode {episode + 1}: Reward = {disc_epi_reward}")

with open("file.txt", "a", encoding="utf-8") as f:
    f.write(f"{sum(total_rewards) / num_episodes}\n")


print("Average reward over", num_episodes, "episodes:", sum(total_rewards) / num_episodes)
print("Quantile reward over", num_episodes, "episodes:", np.percentile(total_rewards, 0.25 * 100))


