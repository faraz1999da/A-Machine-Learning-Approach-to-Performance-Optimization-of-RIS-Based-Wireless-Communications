import matplotlib.pyplot as plt
import numpy as np

# --- 1. Define the coordinates for the three lines (5 points each) ---
# Using the same x-values for all lines for cleaner visualization
# x_coords = np.array([20, 25, 30, 35, 40])
# x_coords = np.array([2, 4, 6, 8, 10])
# x_coords = np.array([3, 4, 5, 7, 8])

# x_coords = np.array([250, 500, 750, 1000, 1250])
x_coords = np.array([2, 3, 4, 5, 6])







# Fo calculating Error Probability

# y1_coords = np.array([148.25019999999999, 145.4094749999999875, 135.4094749999999875, 131.4094749999999875, 131.4094749999999875])  
# y2_coords = np.array([208.25019999999999, 199.23238749999995, 197.636375000000025, 196.388375000000075, 196.12])  





# For packet size

# y1_coords = np.array([135.4094749999999875, 142.4094749999999875, 158.4094749999999875, 167.445648498797, 178.1357467])  
# y2_coords = np.array([197.636375000000025, 200.15465413, 208.1246, 209.13456, 209.4654])  


# For submessages


y1_coords = np.array([135.4094749999999875, 133.4094749999999875, 128.4094749999999875, 127.445648498797, 127.1357467])  
y2_coords = np.array([197.636375000000025, 194.15465413, 192.1246, 192.13456, 192.4654]) 



# For comparing different multiple accesses using number of users
# y1_coords = np.array([125.25019999999999, 135.4094749999999875, 146.636375000000025, 155.388375000000075, 162.861])  
# y2_coords = np.array([124.25019999999999, 140.23238749999995, 152.636375000000025, 160.388375000000075, 170.861])  
# y3_coords = np.array([123.25019999999999, 149.4957125, 159.636375000000025, 165.388375000000075, 178.861])  













# For number of users and algorithm comparison

# y1_coords = np.array([125.25019999999999, 135.4094749999999875, 146.636375000000025, 155.388375000000075, 162.861])  
# y2_coords = np.array([128.25019999999999, 149.23238749999995, 164.636375000000025, 172.388375000000075, 183.861])  
# y3_coords = np.array([194.25019999999999, 196.4957125, 192.636375000000025, 193.388375000000075, 192.861])  



# For comparison of number of elements


# Y-coordinates for three different lines
 # Line 3: Sample data
# y1_coords = np.array([135.4094749999999875, 129.4094749999999875, 125.636375000000025, 122.388375000000075, 121.861])     

# y2_coords = np.array([140.23238749999995, 138.83049999999995,  132.048212500000025, 130.450025, 130.450025])      

# y3_coords = np.array([ 149.4957125, 142.079024999999975, 137.5, 134.168075000000025, 133.45645 ])


# --- 2. Define random legends and axis labels ---
# legend1 = "RSMA-PPO"
legend1 = "RSMA-PPO-with_RIS"
# legend2 = "RSMA-SPSA"
legend2 = "RSMA-PPO-NO_RIS"
# legend3 = "RSMA-RANDOM"

# legend2 = "NOMA-PPO"
# legend3 = "TDMA-PPO"
# legend4 = "NO-RIS-PPO"

# x_axis_label = "Number of RIS elements"
x_axis_label = "Number of submessages"
y_axis_label = "Average sum AoI"

# --- 3. Create and configure the plot ---
plt.figure(figsize=(10, 6))

# Plot the three lines, adding markers and different line styles for clarity
plt.plot(x_coords, y1_coords, marker='o', linestyle='-', label=legend1)
plt.plot(x_coords, y2_coords, marker='s', linestyle='-', label=legend2)
# plt.plot(x_coords, y3_coords, marker='^', linestyle='-', label=legend3)


# Apply axis labels (including LaTeX for $\tau$ and $\mu$V)
plt.xlabel(x_axis_label)
plt.ylabel(y_axis_label)
plt.title("Packet size Comparison")

# --- 4. Add the legend ---
# 'best' tells matplotlib to automatically choose the best location
plt.legend(loc='best') 

# Add grid for better readability
plt.grid(True, linestyle='--', alpha=0.6)

# Display the plot (or save it to a file)
# plt.show()
plt.savefig('ris_elements.png')