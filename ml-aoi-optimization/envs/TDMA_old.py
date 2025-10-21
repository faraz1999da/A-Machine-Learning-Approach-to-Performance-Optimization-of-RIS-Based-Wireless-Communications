import gym
from gym import spaces
import numpy as np
import scipy.stats as stats
from scipy.special import erfinv
from scipy.stats import norm

import math
import torch





################################################
# ------------- Utility Methods -------------- # 
################################################

# **********
# BEGIN
# **********

# def path_loss(d, d0=1, PL_d0=0, n=2):
#     # DONE
#     """
#     Calculate the path loss using the Log-Distance Path Loss Model.
    
#     Parameters:
#     d (float): Distance at which path loss is calculated.
#     d0 (float): Reference distance (default is 1 meter).
#     PL_d0 (float): Path loss at reference distance d0 (default is -20 dB).
#     n (float): Path loss exponent (default is 2 for free space).
    
#     Returns:
#     float: Path loss at distance d.
#     """
#     return PL_d0 + 10 * n * np.log10(d / d0)

# def transmit_signal(k, n_parts, n_packets, powers):
#     # DONE
#     """
#     This function calculates the transmit signal for user-k 
#     Parameters:
#     powers: a vector of all allocated powers to each user
#     k: user id 
#     n_packets: n_packets
#     n_parts: number message parts
#     """
#     # The last user(User K)'s message is not splitted
#     K = len(powers) - 1 # This is the number of users in the environment
    
#     if k == K:
#         return np.sqrt(powers[k]) * n_packets
#     else:
#         start = k * n_parts

#         return np.sum(np.sqrt(powers[start: start + n_parts]) * n_packets) 

# **********
# END
# **********




""" Main Code Starts Here: """

# **********
# CONSTANTS
# **********
# N_RIS_ELEMENTS = 20 
# N_RIS_ELEMENTS = 25 
# N_RIS_ELEMENTS = 30 
# N_RIS_ELEMENTS = 35 
N_RIS_ELEMENTS = 40 

# DISTANCE_USER_BS = 300 # 300m = 300 meters



# SUBMESSAGES = 1
SUBMESSAGES = 2
# SUBMESSAGES = 3
# SUBMESSAGES = 4
# SUBMESSAGES = 5


# Path-loss average channel power gain at reference distance d0 = 1m
L0 = 0.00001 # Unity channel gain(path-loss average channel gain at reference distance 1m) and its unit is in watts(the dBm is -20dBm)
ERROR_PROB = 1e-5 # This is the error probability

# H_TILDA_USER_RIS = np.exp(1j * np.random.random(size = (N_RIS_ELEMENTS,1)) * 2 * np.pi)
# H_TILDA_RIS_BS = np.exp(1j * np.random.random(size = (N_RIS_ELEMENTS,1)) * 2 * np.pi)
POWER_MAX = 0.63
# BANDWIDTH = 18e4
# BANDWIDTH = 36e4
BANDWIDTH = 1e6


# PACKET_LENGTH = 250
# PACKET_LENGTH = 500
# PACKET_LENGTH = 750
# PACKET_LENGTH = 1000
PACKET_LENGTH = 250


def channel_gain(distance_user_ris, distance_ris_bs, distance_user_bs, phase_shift,H_TILDA_USER_RIS, H_TILDA_RIS_BS ,  K_1=8, K_2=8):
    """ This function calculates the channel gains of user-k ---> RIS and RIS ---> BS """
    # DONE
    # ----------- Channel gain of user k -----> RIS 👇 ------------- #



    # Large-scale fading coefficients between user_k ---> RIS
    delta_user_ris = np.sqrt(L0 * ( distance_user_ris ** -2 ))  # 2 => is the free-space pathloss exponent 

  
    # Rayleigh fading(NLOS componets) 
    h_bar_user_ris = np.random.normal(loc = 0, scale = np.sqrt(2) / 2, size=(len(phase_shift), 2)).view(np.complex128) 

    # Deterministic fixed LoS component from user_k to RIS
    # h_tilda_user_ris  = h_tilda_user_ris 

    # Small-scale fading coefficients
    h_hat_user_ris = np.sqrt(K_1 / (K_1 + 1)) * H_TILDA_USER_RIS  + np.sqrt(1 / (K_1 + 1)) * h_bar_user_ris
    h_user_ris = h_hat_user_ris * delta_user_ris  # Overall channel gain from user-k to RIS

    # ------------- Channel gain of RIS ---> BS 👇 --------------- #

    delta_ris_bs = np.sqrt(L0 * (distance_ris_bs ** -2 )) # 2 => is the free-space pathloss 

    # Rician fading components

    # Rayleigh fading
    h_bar_ris_bs = np.random.normal(loc = 0, scale = np.sqrt(2) / 2, size=(len(phase_shift), 2)).view(np.complex128) 

    # Deterministic fixed LoS component from RIS to BS
    # h_tilda_ris_bs = h_tilda_ris_bs

    # Small-scale fading coefficients
    h_hat_ris_bs = np.sqrt(K_2 / (K_2 + 1)) * H_TILDA_RIS_BS + np.sqrt(1 / (K_2 + 1)) * h_bar_ris_bs
    h_ris_bs = h_hat_ris_bs * delta_ris_bs  # Overall channel gain from RIS to BS

    # --------- Complete Channel Gain Calculation --------- #
    phase_shift_diag = np.diag(np.cos(phase_shift) + 1j * np.sin(phase_shift))  # Create diagonal matrix from phase shifts


    # Consider that there is no direct path and
    # There's scattering(rayleigh fading) between user_k and BS
    # h_direct_nlos = h_direct_nlos
    h_user_bs =  np.sqrt(L0 * (distance_user_bs** -2.7 )) * np.random.normal(loc = 0, scale = np.sqrt(2) / 2, size=(1,2)).view(np.complex128) 

    # Add direct link to the equation
    complete_channel_gain = h_user_bs + h_user_ris.conj().T @ phase_shift_diag @ h_ris_bs  # Applying phase shifts

    return complete_channel_gain
 

# def SINR(k, user_indices,decoding_orders_copy, powers, channel_gains):
#     # DONE
#     """ This function calculates the SINR for user-k  
#     powers ----> is a vector of all allocated powers to each user
#     Transceiver is considered MISO(Multiple-Input Single-Output)
#     """
#     min_idx = user_indices[k]
#     h_interference = 0
#     n_user_messages = len(decoding_orders_copy)

#     # # Calculate the channel gain for user-k
#     # h = channel_gain( distances_user_ris[min_idx], distance_ris_bs, distances_user_bs[min_idx],phase_shifts)
#     # print("CHANNEL GAIN", h)

#     # Scalar receive filter for user i (for simplicity, assume d_i = 1 for all users)
#     # d = np.ones(3)  # Assume the base station applies the same filter to all users messages
    
#     # Initialize interference to zero
#     interference = 0


#     # Calculate the desired signal power for user k
#     desired_signal = powers[min_idx] * abs(channel_gains[min_idx])**2

#     # Calculate the interference from other users that their decoding orders are higher than the decoding order of the current stream
#     for i in range(n_user_messages):
#         if i != k and len(decoding_orders_copy) != 1:
#             # if decoding_orders[i] >= decoding_orders[k]:
#                 idx_intefere = user_indices[i]
                
#                 h_interference = channel_gains[idx_intefere]
#                 interference += powers[idx_intefere] * abs(h_interference)**2
#     # print(k)    
    
#     # print(decoding_orders)
#     # decoding_orders.pop()
    


#     ############################################
#     # Generate AWGN noise (zero mean, 1 standard deviation)
#     noise_variance =  db_to_linear(-174)
#     ############################################
#     # print("Desired Singal:" , desired_signal)

#     # Calculate SINR for user i 
#     sinr = desired_signal / (interference + noise_variance)

#     return sinr




# A faster solution
def compute_SINR(power, channel_gain):
    """ This code calculates all SINRS """

    noise_variance = db_to_linear(-174-30)
    
    desired_signal = np.array(power) * np.abs(channel_gain).reshape(-1)**2  # Shape: (M,)
    
    decoding_err = np.random.uniform()
    
    if decoding_err <= ERROR_PROB:
        SINR = 0 
    else:
        SINR = desired_signal / (noise_variance)
    
    return SINR





def db_to_linear(rho):
    return 10 ** (rho/10) # use the formula 10^(rho/10)


def channel_desperation(sinr):
    # DONE: Formula is checked
    """ This function calculates the channel desperation or V for each user-k """
    v = 1 - (1 + sinr) ** -2
    return v


# def Q(x):
#     # DONE
#     """ This function calculates the tail distribution of the standard normal distribution """
#     return stats.norm.sf(x)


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
    return BANDWIDTH  * (np.log2(1 + sinr) - inverse_Q_err * np.sqrt(v / PACKET_LENGTH))

    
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
    def __init__(self, n_users=2):
        self.epilength = 20
        # self.epilength = 10

        self.H_TILDA_USER_RIS = []
        self.H_TILDA_RIS_BS = np.exp(1j * np.random.random(size = (N_RIS_ELEMENTS, 1)) * 2 * np.pi)

        self.USER_RIS_DISTANCES = []
        self.USER_BS_DISTANCES = []

        # Base-station position is (0, 500), RIS position is (500, 500) and the users positions
        # are uniformly choosen(uniform distribution)
        for i in range(n_users):
            distance_x_i = np.random.uniform(0, 500)
            distance_y_i = np.random.uniform(0, 500)
            distance_user_ris = np.sqrt((distance_x_i - 500)**2 + (distance_y_i - 500)**2)
            distance_user_bs = np.sqrt((distance_x_i - 0)**2 + (distance_y_i - 500)**2)
          
        
            self.USER_RIS_DISTANCES.append(distance_user_ris)
            self.USER_BS_DISTANCES.append(distance_user_bs)

            self.H_TILDA_USER_RIS.append(np.exp(1j * np.random.random(size = (N_RIS_ELEMENTS, 1)) * 2 * np.pi))

        #############################################
        # DONE: Section 1: Build the Action vector
        #############################################

        # Number of users and message parts
        self.n_users = n_users
        self.n_message_parts = (self.n_users - 1) * 1 + 1  
        self.n_ris_elements = N_RIS_ELEMENTS  # Number of RIS reflective elements
        
        # Action Space Definition
        
        # Transmit powers: Continuous, one value per message part
        self.transmit_power_low = np.zeros(1)
        self.transmit_power_high = np.ones(1) * 0.63  # or define appropriate max power in watts
        
        # Decoding orders: Continuous between (0, 1) for each message part
        self.transmition_order_low = np.zeros(self.n_message_parts)
        self.transmition_order_high = np.ones(self.n_message_parts)
        
        # Phase shifts: Continuous between [0, 2π) for each RIS element
        self.phase_shift_low = np.zeros(self.n_ris_elements)
        self.phase_shift_high = np.ones(self.n_ris_elements) * 2 * np.pi
        
        # Combine continuous actions into a single action space
       

        # Combine all action spaces
        low = np.concatenate([self.transmit_power_low, self.transmition_order_low,self.phase_shift_low])
        high = np.concatenate([self.transmit_power_high, self.transmition_order_high, self.phase_shift_high])
        print(high)  
        self.action_space = spaces.Box(low, high, dtype=np.float32)
      

        ######################################################
        # DONE: Section 2: Build the State(observation) vector
        ######################################################

        # Observation Space: AoI for each user
        # AoI is typically a non-negative integer, but we can define it as continuous for flexibility
        aoi_low = np.ones((self.n_users, ))  # Lower bound for AoI (0 for each user)
        aoi_high = np.ones((self.n_users, )) * 10  # Upper bound for AoI (no practical upper limit) 
        self.observation_space = spaces.Box(low=aoi_low, high=aoi_high, dtype=np.float64)

        # self.order = np.arange(n)
        self.step_count = 0
        self.aoi = np.ones(self.n_users)
        
       
        # self.std_buf = None

    def step(self, action):
        # DONE: Finish the step function
        ############################
        # My Code
        ############################
        
        # Apply transformations


        action = torch.tensor(action)
        action = torch.sigmoid(action)



        power = action[0] * POWER_MAX # First 3 dimensions ReLU (0 to pmax = 100mw = 0.1w)


        # powers = torch.clamp(action[self.n_message_parts-1:self.n_message_parts], 0.001, 0.63) # First 3 dimensions ReLU (0 to pmax = 100mw = 0.1w)
        # decoding_orders = torch.clamp(action[self.n_message_parts: 2* self.n_message_parts], 0, 1) # 3 different decoding orders
        transmition_order = action[1: self.n_message_parts] 

        phase_shifts = action[self.n_message_parts:] * 2 * np.pi

        channel_gains = [0] * self.n_message_parts
        channel_gains = [channel_gain( self.USER_RIS_DISTANCES[c], 500, self.USER_BS_DISTANCES[c], phase_shifts, self.H_TILDA_USER_RIS[c], self.H_TILDA_RIS_BS ) for c in range(len(channel_gains))]

        max_idx_transmition = np.argmax(transmition_order)



        SINRS = [0] * self.n_message_parts
        SINRS[max_idx_transmition] = compute_SINR(power, channel_gains[max_idx_transmition])
 

        # Calculate the rate

        RATES = []
        for k in range(0, len(SINRS)):

                RATES.append(rate(SINRS[k]))



        self.step_count += 1


        self.aoi = np.array([age_of_information(self.aoi[i], r_user) for i,r_user in enumerate(RATES)])

        # Define immediate reward
        reward = -1 * np.sum(self.aoi)
        # Update the step_count(time step)
        # state = np.zeros((self.n,))
        state = self.aoi
        if self.step_count==self.epilength:
            return state, reward, True, {}
        else:
            # state[self.order[self.step_count]] += 1.
            return state, reward, False, {}

    def reset(self):
        # DONE : Finish the reset function
        self.step_count = 1

        del self.H_TILDA_USER_RIS[:]

        for i in range(self.n_users):
            self.H_TILDA_USER_RIS.append(np.exp(1j * np.random.random(size = (N_RIS_ELEMENTS, 1)) * 2 * np.pi))
        
        
        self.H_TILDA_RIS_BS = np.exp(1j * np.random.random(size = (N_RIS_ELEMENTS, 1)) * 2 * np.pi)

        # Reset AoI for all users (e.g., assume initially all are fresh at AoI = 1)
        state = np.ones((self.n_users,))
    
        self.aoi = np.ones(self.n_users)
                  
        return state


    def close(self):
        return None

    def render(self, mode=None):
        return np.array(self.std_buf)
    


# env = WirelessEnv()

# print(env.action_space)

# for i in range(10):
#     env.reset()
#     sample = env.action_space.sample()
#     env.step(torch.tensor(sample))
#     # print(f'phase-shifts:\n{sample[6:]}')
#     # print(f'decoding-orders:\n{sample[3:6]}')
    
#     print(f'transmit_power:\n{sample[3:6]}')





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
# env = TDMA()
# observation = env.reset()
# # while True:
# for _ in range(60):
#     print(observation)
#     action = env.action_space.sample()
#     print(action)
#     observation, reward, done, info = env.step(action)
#     print(reward)
#     if done:
#         env.reset()
#     #     break











