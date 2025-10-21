
from torch.utils.tensorboard import SummaryWriter

import numpy as np
import gym
from gym import spaces
import numpy as np
import scipy.stats as stats
from scipy.special import erfinv
import math
import torch
# from .envs import RSMA
from envs import RSMA




# env = RSMA(n_users=2)
# env = RSMA(n_users=4)
# env = RSMA(n_users=6)
# env = RSMA(n_users=8)
env = RSMA(n_users=10)
total_reward = 0
# print(env.action_space)
rewards = []
for i in range(10000):
    sample = env.action_space.sample()
    state, reward, done, _ = env.step(torch.tensor(sample))
    rewards.append(reward)
    # print(f'phase-shifts:\n{sample[6:]}')
    # print(f'decoding-orders:\n{sample[3:6]}')
    if done:
          total_reward = np.sum(rewards)
          print(total_reward)
          total_reward = 0
          rewards = []
          env.reset()
    
    # print(f'transmit_power:\n{sample[3:6]}')





# env = ToyEnv()
# observation = env.reset()
# while True:
#     print(observation)
#     action = env.action_space.sample()
#     print(action)
#     observation, reward, done, info = env.step(action)
#     print(reward)
#     if done:
#         break







# env = RSMA_RANDOM(n_users = 2)
# observation = env.reset()
# max_episode = 100000
# rewards = []
# disc_epi_rewards = []
# q_alpha = 0.25
# est_interval = 100
# writer = SummaryWriter(log_dir='./logs/ToyEnv/Random_Policy_1')

# for i_episode in range(max_episode+1):
#   disc_epi_reward, disc_factor, state = 0, 1, env.reset()

#   while True:
#       action = env.action_space.sample()
#       # print(action)
#       print('EPISODE:', i_episode)
#       observation, reward, done, info = env.step(action)
#       # print(observation)
#       disc_epi_reward += disc_factor * reward
#       disc_factor*=0.99
#       # rewards.append(reward)
#       # print(reward)
#       if done:
#           break
#   # print('REWARDS:----->',rewards)
#   print('DISCOUNTED EPISODIC REWARD: ----->', disc_epi_reward)
#   disc_epi_rewards.append(disc_epi_reward)
#   writer.add_scalar('disc_reward/raw_reward', disc_epi_reward, i_episode)
#   if i_episode % 100 == 0 and i_episode != 0:
#                 lb = max(0, len(disc_epi_rewards) - est_interval)
#                 disc_a_reward, disc_q_reward = np.mean(disc_epi_rewards[lb:]), np.percentile(disc_epi_rewards[lb:], q_alpha * 100)
#                 # error_w = np.mean((self.actor.model[0].weight.data.cpu().numpy().squeeze(0)-np.ones((self.env.n,)))**2)
#                 # self.writer.add_scalar('error/weights', error_w, i_episode)
#                 writer.add_scalar('disc_reward/aver_reward', disc_a_reward, i_episode)
#                 writer.add_scalar('disc_reward/quantile_reward', disc_q_reward, i_episode)
#                 print(f'Epi:{i_episode:05d} || disc_a_r:{disc_a_reward:.03f} disc_q_r:{disc_q_reward:.03f}')





# #           self.writer.add_scalar('disc_reward/raw_reward', disc_epi_reward, i_episode)

#             # if i_episode % self.log_interval == 0 and i_episode != 0:
#             #     lb = max(0, len(disc_epi_rewards) - self.est_interval)
#             #     disc_a_reward, disc_q_reward = np.mean(disc_epi_rewards[lb:]), np.percentile(disc_epi_rewards[lb:], self.q_alpha * 100)
#             #     # error_w = np.mean((self.actor.model[0].weight.data.cpu().numpy().squeeze(0)-np.ones((self.env.n,)))**2)
#             #     # self.writer.add_scalar('error/weights', error_w, i_episode)
#             #     self.writer.add_scalar('disc_reward/aver_reward', disc_a_reward, i_episode)
#             #     self.writer.add_scalar('disc_reward/quantile_reward', disc_q_reward, i_episode)
#             #     print(f'Epi:{i_episode:05d} || disc_a_r:{disc_a_reward:.03f} disc_q_r:{disc_q_reward:.03f}')