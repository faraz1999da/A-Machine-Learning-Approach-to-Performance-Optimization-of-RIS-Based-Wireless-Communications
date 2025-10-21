import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from envs.RSMA import RSMA, process_power_action  # Import RSMA environment and utility

# Set random seed for reproducibility
torch.manual_seed(0)
np.random.seed(0)

# Environment setup
n_users = 4
env = RSMA(n_users=n_users, seed=0)
num_states = env.observation_space.shape[0]
print("Size of State Space -> {}".format(num_states))
num_actions = env.action_space.shape[0]
print("Size of Action Space -> {}".format(num_actions))

# Convert action bounds to tensors and move to device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
upper_bound = torch.FloatTensor(env.action_space.high).to(device)
lower_bound = torch.FloatTensor(env.action_space.low).to(device)
print("Max Value of Action -> {}".format(upper_bound.cpu().numpy()))
print("Min Value of Action -> {}".format(lower_bound.cpu().numpy()))

# Ornstein-Uhlenbeck Noise for exploration
class OUActionNoise:
    def __init__(self, mean, std_deviation, theta=0.15, dt=1e-2, x_initial=None):
        self.theta = theta
        self.mean = mean
        self.std_dev = std_deviation
        self.dt = dt
        self.x_initial = x_initial
        self.reset()

    def __call__(self):
        x = (
            self.x_prev
            + self.theta * (self.mean - self.x_prev) * self.dt
            + self.std_dev * np.sqrt(self.dt) * np.random.normal(size=self.mean.shape)
        )
        self.x_prev = x
        return x

    def reset(self):
        if self.x_initial is not None:
            self.x_prev = self.x_initial
        else:
            self.x_prev = np.zeros_like(self.mean)

# Experience Replay Buffer
class Buffer:
    def __init__(self, buffer_capacity=100000, batch_size=64):
        self.buffer_capacity = buffer_capacity
        self.batch_size = batch_size
        self.buffer_counter = 0
        self.state_buffer = np.zeros((self.buffer_capacity, num_states))
        self.action_buffer = np.zeros((self.buffer_capacity, num_actions))
        self.reward_buffer = np.zeros((self.buffer_capacity, 1))
        self.next_state_buffer = np.zeros((self.buffer_capacity, num_states))

    def record(self, obs_tuple):
        index = self.buffer_counter % self.buffer_capacity
        self.state_buffer[index] = obs_tuple[0]
        self.action_buffer[index] = obs_tuple[1]
        self.reward_buffer[index] = obs_tuple[2]
        self.next_state_buffer[index] = obs_tuple[3]
        self.buffer_counter += 1

    def sample(self):
        record_range = min(self.buffer_counter, self.buffer_capacity)
        batch_indices = np.random.choice(record_range, self.batch_size)
        state_batch = torch.FloatTensor(self.state_buffer[batch_indices]).to(device)
        action_batch = torch.FloatTensor(self.action_buffer[batch_indices]).to(device)
        reward_batch = torch.FloatTensor(self.reward_buffer[batch_indices]).to(device)
        next_state_batch = torch.FloatTensor(self.next_state_buffer[batch_indices]).to(device)
        return state_batch, action_batch, reward_batch, next_state_batch

# Actor Network
class Actor(nn.Module):
    def __init__(self):
        super(Actor, self).__init__()
        self.fc1 = nn.Linear(num_states, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, num_actions)
        # Initialize last layer weights to small values
        nn.init.uniform_(self.fc3.weight, -0.003, 0.003)
        nn.init.uniform_(self.fc3.bias, -0.003, 0.003)

    def forward(self, state):
        x = torch.relu(self.fc1(state/20.0))
        x = torch.relu(self.fc2(x))
        # Scale actions to environment bounds using sigmoid
        x = torch.sigmoid(self.fc3(x))  # [0, 1]
        # Scale to [low, high] for each action dimension
        x = x * (upper_bound - lower_bound) + lower_bound
        return x

# Critic Network
class Critic(nn.Module):
    def __init__(self):
        super(Critic, self).__init__()
        # State branch
        # self.state_fc1 = nn.Linear(num_states, 16)
        # self.state_fc2 = nn.Linear(16, 32)
        # Action branch
        # self.action_fc1 = nn.Linear(num_actions, 32)
        # Combined layers
        self.fc1 = nn.Linear(num_states + num_actions, 128)
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 1)

    def forward(self, state, action):
        

        x = torch.cat([state/20.0, action], dim=-1)
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        x = self.fc3(x)
        return x

# Soft update for target networks
def update_target(target, source, tau):
    for target_param, source_param in zip(target.parameters(), source.parameters()):
        target_param.data.copy_(tau * source_param.data + (1.0 - tau) * target_param.data)

# Policy function for action selection
def policy(state, actor_model, noise_object, device):
    state = torch.FloatTensor(state).unsqueeze(0).to(device)
    action = actor_model(state).cpu().detach().numpy().flatten()
    noise = noise_object()
    action = action + noise
    # Clip actions to environment bounds
    action = np.clip(action, lower_bound.cpu().numpy(), upper_bound.cpu().numpy())
    # Process powers to respect constraints
    action[:env.n_message_parts] = process_power_action(
        torch.tensor(action[:env.n_message_parts]), env.n_users, env.SUBMESSAGES, env.POWER_MAX
    ).numpy()
    return action

# Training hyperparameters
std_dev = 0.2
ou_noise = OUActionNoise(mean=np.zeros(num_actions), std_deviation=float(std_dev) * np.ones(num_actions))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

actor_model = Actor().to(device)
critic_model = Critic().to(device)
target_actor = Actor().to(device)
target_critic = Critic().to(device)

# Copy weights to target networks
target_actor.load_state_dict(actor_model.state_dict())
target_critic.load_state_dict(critic_model.state_dict())

# Optimizers
actor_optimizer = optim.Adam(actor_model.parameters(), lr=0.00001)
critic_optimizer = optim.Adam(critic_model.parameters(), lr=0.00001)

# Hyperparameters
total_episodes = 500000
gamma = 0.99  # Discount factor
tau = 0.0005   # Target network update rate
# tau = 0.005   # Target network update rate
buffer = Buffer(50000, 128)

# Training loop
ep_reward_list = []
avg_reward_list = []

for ep in range(total_episodes):
    prev_state = env.reset()
    episodic_reward = 0
    while True:
        action = policy(prev_state, actor_model, ou_noise, device)
        state, reward, done, _ = env.step(action)
        buffer.record((prev_state, action, reward, state))
        episodic_reward += reward

        # Learn from a batch
        if buffer.buffer_counter >= buffer.batch_size:
            state_batch, action_batch, reward_batch, next_state_batch = buffer.sample()
            # Critic update
            target_actions = target_actor(next_state_batch)
            target_q = target_critic(next_state_batch, target_actions)
            y = reward_batch + gamma * target_q
            critic_value = critic_model(state_batch, action_batch)
            critic_loss = nn.MSELoss()(critic_value, y)

            critic_optimizer.zero_grad()
            critic_loss.backward()
            critic_optimizer.step()

            # Actor update
            actions = actor_model(state_batch)
            critic_value = critic_model(state_batch, actions)
            actor_loss = -critic_value.mean()

            actor_optimizer.zero_grad()
            actor_loss.backward()
            actor_optimizer.step()

            # Update target networks
            update_target(target_actor, actor_model, tau)
            update_target(target_critic, critic_model, tau)

        if done:
            break
        prev_state = state

    ep_reward_list.append(episodic_reward)
    avg_reward = np.mean(ep_reward_list[-100:])
    if ep % 100 == 0 :
      print(f"Episode * {ep} * Avg Reward is ==> {avg_reward}")
    avg_reward_list.append(avg_reward)

# Plotting
plt.plot(avg_reward_list)
plt.xlabel("Episode")
plt.ylabel("Avg. Episodic Reward")
plt.show()

# Save models
torch.save(actor_model.state_dict(), "rsma_actor.pth")
torch.save(critic_model.state_dict(), "rsma_critic.pth")
torch.save(target_actor.state_dict(), "rsma_target_actor.pth")
torch.save(target_critic.state_dict(), "rsma_target_critic.pth")