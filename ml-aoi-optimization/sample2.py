import numpy as np

# --- System Constants ---
# Path loss exponent for Non-Line-of-Sight (NLOS) links
PL_EXP_NLOS = 3.5
# Path loss exponent for Line-of-Sight (LOS) links
PL_EXP_LOS = 2.0
# Rician K-factor in dB for LOS links (ratio of direct path power to scattered power)
K_RICIAN_DB = 10
# Convert Rician K-factor from dB to linear scale
K_RICIAN_LINEAR = 10**(K_RICIAN_DB / 10)

# --- Fading Model Functions ---

def generate_rayleigh_fading_coefficient():
    """
    Generates a complex Rayleigh fading coefficient.
    The real and imaginary parts are drawn from a zero-mean Gaussian distribution
    with variance 0.5, ensuring the average power E[|h|^2] = 1.
    """
    real_part = np.random.normal(0, np.sqrt(0.5))
    imag_part = np.random.normal(0, np.sqrt(0.5))
    return real_part + 1j * imag_part

def generate_rician_fading_coefficient(k_factor_linear):
    """
    Generates a complex Rician fading coefficient with unit average power.
    It comprises a deterministic Line-of-Sight (LOS) component and a random
    scattered component (Rayleigh).

    Args:
        k_factor_linear (float): The Rician K-factor in linear scale.

    Returns:
        complex: A complex Rician fading coefficient.
    """
    # Calculate the magnitude of the LOS component. For simplicity, its phase
    # is assumed to be 0 for consistency when combining with other complex terms.
    los_component_magnitude = np.sqrt(k_factor_linear / (k_factor_linear + 1))
    los_component = los_component_magnitude # Phase of LOS set to 0

    # Calculate the power contribution for the scattered (Rayleigh) component
    scattered_power_factor = np.sqrt(1 / (k_factor_linear + 1))
    scattered_component = generate_rayleigh_fading_coefficient() * scattered_power_factor

    return los_component + scattered_component

def _calculate_path_loss_factor(distance, pathloss_exponent):
    """
    Calculates the path loss factor (1/L) for a given distance and path loss exponent.
    This uses a simplified model where path loss at a 1-meter reference distance is 0 dB.

    Args:
        distance (float): The distance in meters.
        pathloss_exponent (float): The path loss exponent.

    Returns:
        float: The path loss factor (a value between 0 and 1).
    Raises:
        ValueError: If the distance is not positive.
    """
    if distance <= 0:
        raise ValueError("Distance must be positive for path loss calculation.")
    return distance**(-pathloss_exponent)

# --- Main Channel Gain Calculation Function ---

def calculate_full_channel_gain_for_single_user(
    distance_user_bs: float,
    distance_user_ris: float,
    distance_ris_bs: float,
    num_ris_elements: int
) -> float:
    """
    Calculates the total channel power gain for a single user.
    This considers two main paths:
    1. A direct NLOS link from the User to the Base Station (BS).
    2. A RIS-assisted LOS link from the User to the RIS, and then from the RIS to the BS.

    Args:
        distance_user_bs (float): Direct distance between the user and the BS (meters).
        distance_user_ris (float): Distance between the user and the Reconfigurable Intelligent Surface (RIS) (meters).
        distance_ris_bs (float): Distance between the RIS and the BS (meters).
        num_ris_elements (int): The number of reflecting elements on the RIS.

    Returns:
        float: The total channel power gain (linear scale) for the user.
               This is the squared magnitude of the effective complex channel coefficient.
    """

    # --- 1. Direct NLOS Link (User -> BS) ---
    # Calculate path loss factor for the direct link
    pl_direct_factor = _calculate_path_loss_factor(distance_user_bs, PL_EXP_NLOS)
    # Generate Rayleigh fading coefficient for the NLOS link
    fading_direct = generate_rayleigh_fading_coefficient()
    # Complex channel coefficient for the direct link (h = sqrt(PL_factor) * fading_coefficient)
    h_direct = np.sqrt(pl_direct_factor) * fading_direct

    # --- 2. RIS-Assisted LOS Link (User -> RIS -> BS) ---
    # User -> RIS sub-link
    pl_user_ris_factor = _calculate_path_loss_factor(distance_user_ris, PL_EXP_LOS)
    fading_user_ris = generate_rician_fading_coefficient(K_RICIAN_LINEAR)
    h_user_ris = np.sqrt(pl_user_ris_factor) * fading_user_ris

    # RIS -> BS sub-link
    pl_ris_bs_factor = _calculate_path_loss_factor(distance_ris_bs, PL_EXP_LOS)
    fading_ris_bs = generate_rician_fading_coefficient(K_RICIAN_LINEAR)
    h_ris_bs = np.sqrt(pl_ris_bs_factor) * fading_ris_bs

    # Cascaded RIS-assisted channel complex coefficient:
    # Assuming optimal phase alignment at the RIS, the RIS effectively introduces
    # an array gain. This is often modeled as multiplying the individual complex
    # channel coefficients of the two sub-links (User-RIS and RIS-BS) and scaling
    # by the number of RIS elements (num_ris_elements) to represent the coherent combining gain.
    h_ris_assisted = num_ris_elements * h_user_ris * h_ris_bs

    # --- 3. Full Complex Channel Coefficient ---
    # The total received signal is the sum of the signals arriving via the
    # direct path and the RIS-assisted path. Therefore, their complex channel
    # coefficients are added.
    h_full_complex = h_direct + h_ris_assisted

    # --- 4. Full Channel Power Gain ---
    # The channel power gain is the squared magnitude of the full complex
    # channel coefficient, representing the power attenuation/amplification.
    full_channel_power_gain = np.abs(h_full_complex)**2

    return full_channel_power_gain

# --- Example Usage for Multiple Users ---

if __name__ == "__main__":
    print("--- Simulating Wireless Environment with RIS ---")

    # Define locations for BS, RIS, and users
    bs_location = np.array([0, 0])  # Base Station at the origin
    ris_location = np.array([50, 0]) # RIS positioned 50m from BS on x-axis
    # Four users at different locations
    user_locations = {
        "User 1": np.array([20, 20]),
        "User 2": np.array([30, -10]),
        "User 3": np.array([-10, 30]),
        "User 4": np.array([-20, -20])
    }

    # Number of elements on the RIS
    N_RIS_ELEMENTS = 100 # A typical number of elements for a large RIS

    # Calculate fixed distance between RIS and BS
    distance_ris_bs = np.linalg.norm(ris_location - bs_location)
    print(f"Distance between RIS and BS: {distance_ris_bs:.2f} meters")
    print(f"Number of RIS elements: {N_RIS_ELEMENTS}\n")

    # Store calculated channel gains for each user
    all_users_channel_gains = {}

    # Iterate through each user to calculate their full channel gain
    for user_name, user_loc in user_locations.items():
        print(f"Calculating for {user_name} (Location: {user_loc}):")

        # Calculate distances for the current user
        distance_user_bs = np.linalg.norm(user_loc - bs_location)
        distance_user_ris = np.linalg.norm(user_loc - ris_location)

        print(f"  - Distance User-BS: {distance_user_bs:.2f}m (NLOS, Rayleigh)")
        print(f"  - Distance User-RIS: {distance_user_ris:.2f}m (LOS, Rician)")
        print(f"  - Distance RIS-BS: {distance_ris_bs:.2f}m (LOS, Rician)")

        # Call the function to get the full channel gain for this user
        full_gain = calculate_full_channel_gain_for_single_user(
            distance_user_bs,
            distance_user_ris,
            distance_ris_bs,
            N_RIS_ELEMENTS
        )
        all_users_channel_gains[user_name] = full_gain
        print(f"  - Full Channel Power Gain: {full_gain:.6f}\n")

    print("--- Summary of Full Channel Gains ---")
    for user, gain in all_users_channel_gains.items():
        print(f"{user}: {gain:.6f}")
