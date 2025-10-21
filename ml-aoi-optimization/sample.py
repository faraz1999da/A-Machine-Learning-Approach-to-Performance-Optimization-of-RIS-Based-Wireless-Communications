import numpy as np


# env = RSMA(n_users = 2)
# observation = env.reset()
max_episode = 100000
rewards = []
disc_epi_rewards = []
q_alpha = 0.25
# est_interval = 100
users = 10

state = [1]*users
import numpy as np

disc_epi_reward, disc_factor = 0, 1
for i in range(20):
    state = [i+1]*users
    # state[1] = 1
    print(state)
    #   action = env.action_space.sample()
      # print(action)
    # print('EPISODE:', i_episode)
    #   observation, reward, done, info = env.step(action)
    reward = np.sum(np.array(state))
    print(reward)
      # print(observation)
    disc_epi_reward += disc_factor * reward
    disc_factor*=1
    rewards.append(reward)
    # print(disc_epi_reward)
      # print(reward)
    #   if done:
    #       break

print(np.sum(disc_epi_reward))






# def ris_offsets_2d(num_x, num_y):
#     # d_elem = element_spacing_factor * wavelength
#     d_elem = 0.5
    
#     # x positions (columns)
#     x_positions = (np.arange(num_x) - (num_x - 1) / 2.0) * d_elem
#     # y positions (rows)
#     y_positions = (np.arange(num_y) - (num_y - 1) / 2.0) * d_elem
    
#     # Create grid
#     xx, yy = np.meshgrid(x_positions, y_positions)
    
#     # Flatten into list of [x, y, z]
#     offsets = np.stack([xx.ravel(), yy.ravel()], axis=1)
    
#     return offsets

# offsets=ris_offsets_2d(2,2)
# a = np.array([500,500])
# positions = offsets + a.reshape(1, 2).repeat(4, axis=0)

# # print(offsets.shape)
# # print(offsets)
# # print(positions)



# def los_steering_vector_from_distances(tx_pos, ris_elem_pos):
#     """
#     Compute LOS steering vector from tx_pos to each RIS element using exact per-element distance phases,
#     then normalize to unit norm.
#     """
#     print(np.linalg.norm(ris_elem_pos[0] - tx_pos))
#     r = np.linalg.norm(ris_elem_pos - tx_pos, axis=1)  # shape (M,)
#     print(r)
#     phases = np.exp(-1j * 2.0 * np.pi * r)
#     # normalize to unit norm
#     return phases / np.linalg.norm(phases)



# h_tilda = los_steering_vector_from_distances(np.array([200,400]), np.array([[499.75, 499.75], [500, 500]]))
# h_tilda_prime = los_steering_vector_from_distances(np.array([[499.75, 499.75], [500, 500]]), np.array([200,400]))
# print(h_tilda)
# print(h_tilda.shape)
# print(h_tilda_prime.shape)