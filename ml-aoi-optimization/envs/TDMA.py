import gym
from gym import spaces
import numpy as np
import scipy.stats as stats
from scipy.special import erfinv
from scipy.stats import norm

import math
import torch

# np.random.seed(2)

################################################
# ------------- Utility Methods -------------- # 
################################################

# **********
# BEGIN
# **********

def path_loss(d, d0=1, PL_d0=30, n=2):
    # DONE
    """
    Calculate the path loss using the Log-Distance Path Loss Model.
    
    Parameters:
    d (float): Distance at which path loss is calculated.
    d0 (float): Reference distance (default is 1 meter).
    PL_d0 (float): Path loss at reference distance d0 (default is -20 dB).
    n (float): Path loss exponent (default is 2 for free space).
    
    Returns:
    float: Path loss at distance d.
    """
    return PL_d0 + 10 * n * np.log10(d / d0)







""" Main Code Starts Here: """

# **********
# CONSTANTS
# **********
# N_RIS_ELEMENTS = 0
# N_RIS_ELEMENTS = 10
# N_RIS_ELEMENTS = 15
N_RIS_ELEMENTS = 20 
# N_RIS_ELEMENTS = 25 
# N_RIS_ELEMENTS = 30 
# N_RIS_ELEMENTS = 35 
# N_RIS_ELEMENTS = 40 
# N_RIS_ELEMENTS = 50 

# DISTANCE_USER_BS = 300 # 300m = 300 meters

EPILENGTH = 20

AOI_MAX = 20


L0 = 1e-3 # Path-loss average channel power gain at reference distance d0 = 1m
ERROR_PROB = 1e-5 # This is the error probability
C = 3e8    # Speed of light in m/s
F = 2.4e9  # Frequency in Hz (e.g., 2.4 GHz)
WAVE_LENGTH = C / F
# NOISE_DB = -110
NOISE_DB = -110

POWER_MAX = 0.2
# POWER_MAX = 0.5

BANDWIDTH = 18e4
# BANDWIDTH = 1e6
# BANDWIDTH = 50e4


PL_EXP_NLOS = 4.2
# PL_EXP_LOS = 2
# PL_EXP_NLOS = 3.9
PL_EXP_LOS = 2.1
K_RICIAN_LINEAR = 20
PACKET_LENGTH = 250
# PACKET_LENGTH = 500
# PACKET_LENGTH = 750
# PACKET_LENGTH = 1000
# PACKET_LENGTH = 250

BS_POS = np.array([0, 0])
RIS_POS = np.array([100, 0])



# element_indices = np.arange(N_RIS_ELEMENTS)
# Generate array response vector for RIS
# np.random.seed(20)  # pick a fixed seed value
# angle_rad = np.random.uniform(-np.pi/2, np.pi/2)
# np.random.seed()  # pick a fixed seed value


# DONE
def calculate_path_loss_factor(distance, pathloss_exponent):
    return L0 * (distance**(-pathloss_exponent))
# DONE
def generate_steering_vector(N, angle_rad):
    """
    Generates the steering vector for a ULA with half-wavelength spacing.
    """
    n = np.arange(N)
    phase_vector = -1j * np.pi * n * np.sin(angle_rad)
    return np.exp(phase_vector)

# DONE
def generate_rayleigh_scalar_fading():
    """
    Generates a single complex Rayleigh fading coefficient.
    """
    real_part = np.random.normal(0, np.sqrt(0.5))
    imag_part = np.random.normal(0, np.sqrt(0.5))
    return real_part + 1j * imag_part





def generate_rician_vector_fading(k_factor_linear, num_elements, phases):
    """
    Generates a complex vector of Rician fading coefficients.
    """
    los_power = k_factor_linear / (k_factor_linear + 1)
    scattered_power = 1 / (k_factor_linear + 1)
    
    # los_component_vector = np.sqrt(los_power) * np.exp(1j * np.random.uniform(0, 2 * np.pi, num_elements))
    los_component_vector = np.sqrt(los_power) * phases 
    

    # Scattered (NLoS) component: Independent per element
    # Generate real and imaginary parts as i.i.d. Gaussian with variance scattered_power/2
    real_part = np.random.normal(0, np.sqrt(scattered_power / 2), num_elements)
    imag_part = np.random.normal(0, np.sqrt(scattered_power / 2), num_elements)
    scattered_component_vector = real_part + 1j * imag_part
    
    return los_component_vector + scattered_component_vector




def channel_gain(distance_user_ris, distance_ris_bs, distance_user_bs, phase_shifts, user_ris_phase, ris_bs_phase, ris_bs_angle, user_ris_angle):

    # --- 1. Direct NLOS Link (User -> BS) ---
    pl_direct_factor = calculate_path_loss_factor(distance_user_bs, PL_EXP_NLOS)
    fading_direct = generate_rayleigh_scalar_fading()
    h_direct = np.sqrt(pl_direct_factor) * fading_direct

    if N_RIS_ELEMENTS == 0:
        return h_direct

    # --- 2. RIS-Assisted LOS Link (User -> RIS -> BS) ---
    
    # User -> RIS sub-link: a vector channel
    pl_user_ris_factor = calculate_path_loss_factor(distance_user_ris, PL_EXP_LOS)
    
    # User to RIS fading vector (N x 1)
    h_user_ris_fading = generate_rician_vector_fading(K_RICIAN_LINEAR, N_RIS_ELEMENTS, user_ris_phase)
    
    # Steering vector for User -> RIS
    # random_angle_user_ris = np.random.uniform(-np.pi / 2, np.pi / 2)
    steering_vec_user_ris = generate_steering_vector(N_RIS_ELEMENTS, user_ris_angle)
    
    # The channel is the Hadamard product of fading and steering vectors
    h_user_ris_vec = np.sqrt(pl_user_ris_factor) * (h_user_ris_fading * steering_vec_user_ris)
    # h_user_ris_vec = np.sqrt(pl_user_ris_factor) * h_user_ris_fading
    
    # RIS -> BS sub-link: a vector channel
    pl_ris_bs_factor = calculate_path_loss_factor(distance_ris_bs, PL_EXP_LOS)
    
    # RIS to BS fading vector (1 x N)
    h_ris_bs_fading = generate_rician_vector_fading(K_RICIAN_LINEAR, N_RIS_ELEMENTS, ris_bs_phase)
    
    # Steering vector for RIS -> BS
    # random_angle_ris_bs = np.random.uniform(-np.pi / 2, np.pi / 2)
    steering_vec_ris_bs = generate_steering_vector(N_RIS_ELEMENTS, ris_bs_angle)
    
    # The channel is the Hadamard product of fading and steering vectors
    h_ris_bs_vec = np.sqrt(pl_ris_bs_factor) * (h_ris_bs_fading * steering_vec_ris_bs)
    # h_ris_bs_vec = np.sqrt(pl_ris_bs_factor) * h_ris_bs_fading 
    
    # --- 3. Full Complex Channel Calculation ---
    diag_matrix = np.diag(np.exp(1j * phase_shifts))

    # The composite RIS channel is a scalar value
    # The channel from RIS to BS should be a row vector for matrix multiplication
    # h_ris_bs_vec_row = h_ris_bs_vec.reshape(1, -1)
    # The channel from User to RIS should be a column vector
    # h_user_ris_vec_col = h_user_ris_vec.reshape(-1, 1)

    # h_ris_assisted is the sum of the element-wise multiplications, which is a scalar
    # h_ris_assisted = h_ris_bs_vec_row @ diag_matrix @ h_user_ris_vec_col
    h_ris_assisted = (h_user_ris_vec.conj().reshape(-1, 1).T @ diag_matrix @ h_ris_bs_vec.reshape(-1,1))[0, 0]

    
    # The result of the matrix multiplication is a 1x1 array; extract the scalar
    # h_ris_assisted = h_ris_assisted[0][0]
    

    # Total channel is the sum of the two paths
    h_full_complex = h_direct + h_ris_assisted
    
    return h_full_complex







# A faster solution
def compute_all_SNRs(power, channel_gains, idx):
    """ This code calculates all SINRS """
    M = len(channel_gains)
    SINRS = np.zeros(M)
    
    noise_variance = dbm_to_linear(NOISE_DB)
    
    desired_signal = np.array(power) * (np.abs(channel_gains[idx]).reshape(-1)**2)  # Shape: (M,)

    
    # Checking if decoding is successfull at the BS
    decoding_err = np.random.uniform()
    
    if decoding_err <= ERROR_PROB:
        SINRS[idx] = 0  
    else:
        SINRS[idx] = desired_signal / (noise_variance)
    
    return SINRS

def dbm_to_linear(rho):
    return 10 ** ((rho-30)/10) # use the formula 10^(rho/10)


def channel_desperation(sinr):
    # DONE: Formula is checked
    """ This function calculates the channel desperation or V for each user-k """
    v = 1 - (1 + sinr) ** -2
    return v


def inverse_Q(epsilon = ERROR_PROB):
    # DONE
    """ This function calculates the inverse of Q-function which is tail distribution function of the standard normal distribution """
    
    # return np.sqrt(2) * erfinv(2 * epsilon)
    return norm.ppf(1 - epsilon)
    


def rate(sinr):
    # DONE
    """ This function calculates rate for each user-k with URLLC condition"""
    # packet_length = 250 # Candidate values could be 250bits, 500bits, 1500bits and 2500bits 
    inverse_Q_err = inverse_Q(epsilon = ERROR_PROB)
    v = channel_desperation(sinr)
    # print('First part: ', np.log2(1 + sinr))
    # print('Second part: ', inverse_Q_err * np.sqrt(v / packet_length))

    # return 180000 * (np.log2(1 + sinr) - inverse_Q_err * np.sqrt(v / packet_length))
    return max(0, BANDWIDTH  * (np.log2(1 + sinr) - inverse_Q_err * np.sqrt(v / PACKET_LENGTH)))

    
# def age_of_information(user_idx, current_time, generation_times, r_user, aoi_default = 1):
def age_of_information(prev_aoi, r_user):
    # DONE
    """ This function calculates the AoI of user-k at timeslot t
  
    Parameters:
    t: the timestep(seconds)
    r_user: Current rate of user-k
    packet_length: finite-blocklength size. Candidate values could be 250bits, 500bits, 1500bits and 2500bits 

    """
    # decoding_err = np.random.uniform()
    # packet_length = 250 # Candidate values could be 250bits, 500bits, 1500bits and 2500bits 
    r_min = PACKET_LENGTH / 1e-3 # delay is considered 1ms

    # if current_time == 1 :
    #     aoi = aoi_default
    if r_user >= r_min:
        # if decoding_err <= ERROR_PROB:
            # aoi = current_time - generation_times[user_idx] + 1
            
        # else: 
            aoi = 1
    else:
        aoi = prev_aoi + 1

    return aoi


class TDMA(gym.Env):
    """
    This class defines the environment for wireless communications model
    """
    def __init__(self, n_users=2, seed= None):
        self.epilength = EPILENGTH 
        # self.epilength = 10
        # self.epilength = 10
        np.random.seed(seed)
        self.USER_RIS_DISTANCES = []
        self.USER_BS_DISTANCES = []
        self.RIS_BS_DISTANCE = np.linalg.norm(RIS_POS - BS_POS)
        self.USER_POSITIONS = []
        self.user_ris_phases = []
        # Base-station position is (0, 500), RIS position is (500, 500) and the users positions
        # are uniformly choosen(uniform distribution)
        # np.random.seed(seed)  # pick a fixed seed value
        self.ris_bs_phases = np.exp(1j * np.random.uniform(0, 2 * np.pi, N_RIS_ELEMENTS))
       

        for _ in range(n_users):
            x_i = np.random.uniform(0, 500)
            # x_i = np.random.uniform(-400, 400)
            # y_i = np.random.uniform(-400, 400)
            y_i = np.random.uniform(0, 500)
            # print(x_i, y_i)
            # x_i = np.random.uniform(250, 500)
            # y_i = np.random.uniform(250, 500)
            distance_user_ris = np.sqrt((x_i - RIS_POS[0])**2 + (y_i - RIS_POS[1])**2)
            distance_user_bs = np.sqrt((x_i - BS_POS[0])**2 + (y_i - BS_POS[1])**2)

            





            self.user_ris_phases.append(np.exp(1j * np.random.uniform(0, 2 * np.pi, N_RIS_ELEMENTS)))
                
            self.USER_RIS_DISTANCES.append(distance_user_ris)
            self.USER_BS_DISTANCES.append(distance_user_bs)
            self.USER_POSITIONS.append([x_i, y_i])
            
        




        self.user_ris_angles = [np.arctan2(y_i - RIS_POS[1], x_i - RIS_POS[0]) for [x_i, y_i] in self.USER_POSITIONS]
        self.ris_bs_angle = np.arctan2(RIS_POS[1] - BS_POS[1], RIS_POS[0] - BS_POS[0])








        #############################################
        # DONE: Section 1: Build the Action vector
        #############################################

        # Number of users and message parts
        self.n_users = n_users
        self.n_message_parts = self.n_users  
        self.n_ris_elements = N_RIS_ELEMENTS  # Number of RIS reflective elements
        
        # Action Space Definition
        
        # Transmit powers: Continuous, one value per message part
        self.transmit_power_low = np.zeros(1)
        # self.transmit_power_high = np.ones(self.n_message_parts) * 0.63  # or define appropriate max power in watts
        self.transmit_power_high = np.ones(1) * POWER_MAX # or define appropriate max power in watts
        

        
        # Phase shifts: Continuous between [0, 2π) for each RIS element
        self.phase_shift_low = np.zeros(self.n_ris_elements)
        self.phase_shift_high = np.ones(self.n_ris_elements) * 2 * np.pi
        
        # Combine continuous actions into a single action space
       
        # Decoding orders: Continuous between (0, 1) for each message part
        self.transmition_order_low = np.zeros(self.n_message_parts)
        self.transmition_order_high = np.ones(self.n_message_parts)

        # Combine all action spaces
        low = np.concatenate([self.transmit_power_low, self.transmition_order_low,self.phase_shift_low])
        high = np.concatenate([self.transmit_power_high, self.transmition_order_high,self.phase_shift_high])
        
        self.action_space = spaces.Box(low, high, dtype=np.float32)

        ######################################################
        # DONE: Section 2: Build the State(observation) vector
        ######################################################

        # Observation Space: AoI for each user
        # AoI is typically a non-negative integer, but we can define it as continuous for flexibility
        aoi_low = np.ones((self.n_users, ))  # Lower bound for AoI (1 for each user)
        aoi_high = np.ones((self.n_users, )) * AOI_MAX  # Upper bound for AoI (no practical upper limit) 
        self.observation_space = spaces.Box(low=aoi_low, high=aoi_high, dtype=np.float64)

        # self.order = np.arange(n)
        self.step_count = 1
        self.aoi = np.ones(self.n_users)
        self.generation_times = np.ones(self.n_users)
       
        # self.std_buf = None

    def step(self, action):
        # DONE: Finish the step function
        ############################
        # My Code
        ############################
        
        # Apply transformations
        action = torch.tensor(action)

        ################################################
        # The Faster Way of solving
        ################################################
        # action = torch.sigmoid(action)
        # action = torch.clamp(action, 0, 1)
        power = torch.clamp(action[0], 0, POWER_MAX)
        # power = action_power * POWER_MAX 
        transmition_order = torch.clamp(action[1: self.n_message_parts+1],0,1) 

        phase_shifts = torch.clamp(action[self.n_message_parts+1:],0, 2*np.pi)


      
        # phase_shifts = action[1:] * 2 * np.pi
       




        channel_gains = [0] * self.n_message_parts
        # channel_gains = [channel_gain( self.USER_RIS_DISTANCES[c], 500, self.USER_BS_DISTANCES[c], phase_shifts, self.H_TILDA_USER_RIS[c], self.H_TILDA_RIS_BS ) for c in range(len(channel_gains))]

        for c in range(0, len(channel_gains)):
            # print('*'*20)
            channel_gains[c] = channel_gain( self.USER_RIS_DISTANCES[c], self.RIS_BS_DISTANCE, self.USER_BS_DISTANCES[c], phase_shifts, self.user_ris_phases[c], self.ris_bs_phases, self.ris_bs_angle, self.user_ris_angles[c])
            

        ######################################
        #       Faster Solution       #
        ######################################

        idx_max = np.argmax(transmition_order)
        # idx_max = self.step_count % self.n_users

        SINRS = list(compute_all_SNRs(power, channel_gains, idx_max))
        
        # Calculate the rate
        # This for-loop is considered when the messages
        #  of all users(except K the last user) are splitted
        #  into even parts
        RATES = []
        for k in range(0, len(SINRS)):
            
            RATES.append(rate(SINRS[k]))
        
        # Update the step_count(time step)
        self.step_count += 1
        
        # self.aoi = np.array([age_of_information(i,self.step_count, self.generation_times, r_user, aoi_default=self.aoi[i]) for i,r_user in enumerate(RATES)])
        self.aoi = np.array([age_of_information(self.aoi[i], r_user) for i,r_user in enumerate(RATES)])

        # Define immediate reward
        reward = -1 * np.sum(self.aoi)
        # reward = np.sum(RATES)
        # reward = -1 * np.percentile(self.aoi, 25)
        
        # state = np.zeros((self.n,))
        state = self.aoi
        
        if self.step_count==self.epilength:
            return state, reward, True,{}
        else:
            # state[self.order[self.step_count]] += 1.
            return state, reward, False,{}

    def reset(self):
        # DONE : Finish the reset function
        self.step_count = 1
        # self.std_buf = []
        # np.random.shuffle(self.order)
        # state[self.order[self.step_count]] += 1.
        # return state
        # Reset AoI for all users (e.g., assume initially all are fresh at AoI = 1)
        state = np.ones((self.n_users,))
        self.aoi = np.ones(self.n_users)
        self.generation_times = np.ones(self.n_users)
        
        return state

    def close(self):
        return None

    def render(self, mode=None):
        return np.array(self.std_buf)
    


# env = RSMA(6)

# print(env.action_space)

# for i in range(40):
#     env.reset()
#     sample = env.action_space.sample()
#     observation, reward, done, info = env.step(torch.tensor(sample))
#     # print(f'phase-shifts:\n{sample[6:]}')
#     # print(f'decoding-orders:\n{sample[3:6]}')
#     print(np.sum(sample[0:2]))
#     print(f'ACTION is {sample}')
#     print(observation)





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











