import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os

# --- Configuration ---
FILE_PATHS = ['rewards_ppo.txt','rewards_spsa.txt','rewards_random.txt' ]
SMOOTHING_WINDOW = 200  # Number of points for the Moving Average
AREA_BAND_PERCENTAGE = 20  # The shadowy area represents +/- this percentage

# New Padding Configuration (Increased plot area)
X_AXIS_PADDING_PERCENT = 5  # Adds 5% extra space to the right of the plot end
Y_AXIS_PADDING_PERCENT = 25 # Adds 15% extra space above and below the data range (Y-axis)

# Define color schemes for the three datasets
PLOT_STYLES = [
    {'label': 'PPO(Proposed Method) (Green)', 'line_color': 'green', 'band_color': 'lightgreen'},
    {'label': 'SPSA (Orange)', 'line_color': 'darkorange', 'band_color': 'sandybrown'},
    {'label': 'Random Policy (Blue)', 'line_color': 'darkblue', 'band_color': 'skyblue'},
    

]


def create_sample_data_files():
    """Creates three sample data files if they don't exist for easy testing."""
    data_a = [
        12.5, 15.2, 14.8, 16.0, 18.1, 17.5, 19.0, 21.3, 20.5, 23.1, 22.0, 
        25.5, 24.9, 27.0, 26.2, 29.5, 28.8, 31.1, 30.0, 33.5, 32.8, 35.0, 
        34.1, 36.5, 35.9, 38.0, 37.2, 39.5, 38.8, 41.0, 40.1, 42.5, 41.5, 
        44.0, 42.8, 45.5, 44.1, 47.0, 45.5, 48.5, 46.8, 50.0, 48.1, 51.5, 
        49.4, 53.0, 50.8, 54.5, 52.1, 56.0
    ]
    # Data B starts lower and increases faster
    data_b = [v * 0.8 + 5 for v in data_a] 
    # Data C starts at a medium level and has a slight oscillation
    data_c = [v * 0.9 + 10 + (np.cos(i / 7) * 4) for i, v in enumerate(data_a)]
    
    for path, data in zip(FILE_PATHS, [data_a, data_b, data_c]):
        if not os.path.exists(path):
            with open(path, 'w') as f:
                for val in data:
                    f.write(f"{val:.2f}\n")
            print(f"Created sample data file: '{path}'.")


def process_and_plot_data(file_path, style, ax, window_size, band_percent):
    """Loads, smooths, calculates bounds, and plots a single dataset."""
    
    # 1. Load Data
    try:
        with open(file_path, 'r') as f:
            lines = f.readlines()
    except Exception as e:
        print(f"Error reading file {file_path}: {e}")
        return None, None, None
    
    # Filter and convert to numbers
    raw_data = [float(line.strip()) for line in lines[:500000] if line.strip() ]
    
    if not raw_data:
        print(f"Warning: File '{file_path}' is empty or contains no valid numbers. Skipping.")
        return None, None, None

    # Use a pandas Series
    series = pd.Series(raw_data)
    x_indices = series.index.to_numpy() 

    # 2. Smooth Data (Moving Average)
    smoothed_data = series.rolling(window=window_size, min_periods=1, center=False).mean()

    # 3. Calculate Variance Band Bounds
    # Note: Band is based on percentage of the smoothed value
    lower_bound = smoothed_data * (1 - band_percent / 100)
    upper_bound = smoothed_data * (1 + band_percent / 100)

    # 4. Plotting
    
    # A. Shadowy Area (Variance Band)
    ax.fill_between(
        x_indices, 
        lower_bound, 
        upper_bound, 
        color=style['band_color'], 
        alpha=0.35,  # Transparency
        # label=f"{style['label']} Band ($\pm{band_percent}\%$)"
    )

    # B. Smooth Line
    ax.plot(
        x_indices, 
        smoothed_data, 
        color=style['line_color'], 
        linewidth=3, 
        label=f"{style['label']}"
    )
    
    # Return max index and max/min values to help set overall plot limits
    return x_indices.max(), series.min(), series.max()


def plot_dual_data(file_paths, styles, window_size, band_percent, x_pad_percent, y_pad_percent):
    """Coordinates the plotting of multiple datasets."""
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Track overall data range for consistent axis limits
    max_x = 0
    min_y_global = float('inf')
    max_y_global = float('-inf')
    valid_data_found = False
    
    # 1. Process and Plot Each Dataset
    for path, style in zip(file_paths, styles):
        try:
            x_max, y_min, y_max = process_and_plot_data(path, style, ax, window_size, band_percent)
            
            # Update global limits only if data was successfully loaded
            if x_max is not None:
                valid_data_found = True
                max_x = max(max_x, x_max)
                min_y_global = min(min_y_global, y_min)
                max_y_global = max(max_y_global, y_max)
                
        except FileNotFoundError:
            print(f"Error: File not found at '{path}'. Skipping this dataset.")
        except Exception as e:
            print(f"An unexpected error occurred while processing '{path}': {e}")
            
    if not valid_data_found:
        print("No valid data found in any file to plot.")
        return

    # 2. Final Aesthetics and Labels
    
    # Calculate Y-axis limits with the new padding
    y_range = max_y_global - min_y_global
    # Ensure there is a minimum range for flat data
    if y_range == 0: 
        y_range = 1 
        
    y_buffer = y_range * (y_pad_percent / 100)
    ax.set_ylim(min_y_global - y_buffer, max_y_global + y_buffer)
    
    # Calculate X-axis limits with the new padding
    x_buffer = max_x * (x_pad_percent / 100)
    ax.set_xlim(0, max_x + x_buffer) # Keep start at 0, add buffer to the end

    ax.set_title(f'Convergence')
    ax.set_xlabel('Number of episodes')
    ax.set_ylabel('Discounted cumulative reward')
    
    ax.grid(True, linestyle='-', alpha=0.5, color='lightgray') 
    
    ax.legend(loc='best')
    plt.tight_layout()
    plt.show()

# --- Execution ---

if __name__ == "__main__":
    # Ensure the sample files exist if the user hasn't provided their own
    create_sample_data_files()
    
    # Pass the new padding configurations to the plotting function
    plot_dual_data(
        FILE_PATHS, 
        PLOT_STYLES, 
        SMOOTHING_WINDOW, 
        AREA_BAND_PERCENTAGE,
        X_AXIS_PADDING_PERCENT,
        Y_AXIS_PADDING_PERCENT
    )
