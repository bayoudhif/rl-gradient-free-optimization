import matplotlib.pyplot as plt
import numpy as np
import argparse
import os
import glob

def read_log_file(filename):
    """
    Read the training results from a log file.
    Returns: episode numbers, scores, and training settings
    """
    episodes = []
    returns = []
    params = {}
    
    with open(filename, 'r') as f:
        in_params_section = False
        
        # Read the settings used for training
        for line in f:
            if line.startswith('Parameters:'):
                in_params_section = True
                continue
                
            if in_params_section and line.startswith('- '):
                parts = line.strip('- ').split(': ')
                if len(parts) == 2:
                    key, value = parts
                    params[key] = value
            
            if in_params_section and line.startswith('Results:'):
                break
        
        # Skip the header line
        next(f)
        
        # Read the training results
        for line in f:
            if line.startswith('\nFinal Statistics:') or not ',' in line:
                break
            
            parts = line.strip().split(',')
            if len(parts) == 2:
                try:
                    episode, return_val = parts
                    episodes.append(int(episode))
                    returns.append(float(return_val))
                except ValueError:
                    # Skip lines that can't be read
                    continue
    
    return np.array(episodes), np.array(returns), params

def filter_outliers(episodes, returns, threshold=3.0):
    """
    Remove very unusual scores that might make the graph hard to read.
    This helps make the learning curve smoother and easier to understand.
    """
    if len(returns) <= 10:
        return episodes, returns
        
    median = np.median(returns)
    q75, q25 = np.percentile(returns, [75, 25])
    iqr = q75 - q25
    
    # Define bounds using modified IQR approach
    lower_bound = q25 - threshold * iqr
    upper_bound = q75 + threshold * iqr
    
    # Filter data
    mask = (returns >= lower_bound) & (returns <= upper_bound)
    return episodes[mask], returns[mask]

def moving_average(data, window_size):
    """
    Calculate the average score over a window of episodes.
    This makes the learning curve smoother and easier to see the trend.
    """
    weights = np.ones(window_size) / window_size
    return np.convolve(data, weights, mode='valid')

def plot_results(zeroth_files=None, population_files=None, 
                window_size=10, save_path='learning_curve.png', filter_data=True):
    """
    Create a graph showing how the robot's performance improved over time.
    Can show results from both training methods on the same graph.
    """
    # Create img directory if it doesn't exist
    img_dir = 'img'
    if not os.path.exists(img_dir):
        os.makedirs(img_dir)
        
    # Put the graph in the img folder
    if not os.path.isabs(save_path):
        save_path = os.path.join(img_dir, save_path)
    
    # Use a larger window for smoothing if we have lots of training data
    num_episodes = 0
    for files in [zeroth_files, population_files]:
        if files:
            for file in files:
                if "ep1000_" in file:  # If we trained for 1000 episodes
                    window_size = max(window_size, 50)  # Use more smoothing
                    break
    
    # Create a new graph
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Plot the zeroth-order method results
    if zeroth_files:
        for i, zeroth_file in enumerate(zeroth_files):
            try:
                zeroth_episodes, zeroth_returns, zeroth_params = read_log_file(zeroth_file)
                
                # Filter outliers if requested
                if filter_data:
                    zeroth_episodes, zeroth_returns = filter_outliers(zeroth_episodes, zeroth_returns)
                
                # Fix episode numbers if they look wrong
                if len(zeroth_episodes) > 0 and max(zeroth_episodes) > 5000:
                    zeroth_episodes = np.arange(len(zeroth_episodes))
                
                # Apply smoothing with moving average
                if window_size > 1 and len(zeroth_returns) > window_size:
                    smoothed_returns = moving_average(zeroth_returns, window_size)
                    plot_episodes = zeroth_episodes[window_size-1:len(smoothed_returns)+window_size-1]
                    
                    label = f"Zeroth-order (lr={zeroth_params.get('Learning rate', 'N/A')}, eval={zeroth_params.get('Evaluation episodes', 'N/A')})"
                    ax.plot(plot_episodes, smoothed_returns, label=label, linewidth=2)
                
                # Show individual scores as small dots
                colors = ['blue', 'green', 'red', 'cyan', 'magenta', 'yellow']
                if not filter_data:
                    ax.scatter(zeroth_episodes, zeroth_returns, s=1, alpha=0.1, color=colors[i % len(colors)])
                
                num_episodes = max(num_episodes, len(zeroth_episodes))
            except FileNotFoundError:
                print(f"Warning: {zeroth_file} not found")
    
    # Plot the population method results
    if population_files:
        for i, population_file in enumerate(population_files):
            try:
                pop_episodes, pop_returns, pop_params = read_log_file(population_file)
                
                # Remove unusual scores if requested
                if filter_data:
                    pop_episodes, pop_returns = filter_outliers(pop_episodes, pop_returns)
                
                # Fix episode numbering if needed
                if len(pop_episodes) > 0 and max(pop_episodes) > 5000:  # Probably wrong numbering
                    # Reset to incremental episode numbers
                    pop_episodes = np.arange(len(pop_episodes))
                
                # Apply smoothing with moving average
                if window_size > 1 and len(pop_returns) > window_size:
                    smoothed_returns = moving_average(pop_returns, window_size)
                    plot_episodes = pop_episodes[window_size-1:len(smoothed_returns)+window_size-1]
                    
                    label = f"Population (size={pop_params.get('Population size', 'N/A')}, eval={pop_params.get('Evaluation episodes', 'N/A')})"
                    ax.plot(plot_episodes, smoothed_returns, label=label, linewidth=2)
                
                # Plot raw data as scatter with different colors, but with smaller points
                colors = ['orange', 'brown', 'pink', 'olive', 'navy', 'purple']
                if not filter_data:
                    ax.scatter(pop_episodes, pop_returns, s=1, alpha=0.1, color=colors[i % len(colors)])
                
                num_episodes = max(num_episodes, len(pop_episodes))
            except FileNotFoundError:
                print(f"Warning: {population_file} not found")
    
    # Set the graph limits and labels
    if num_episodes > 0:
        ax.set_xlim(0, num_episodes)
        ax.set_ylim(-300, 300)  # Reasonable range for LunarLander
    
    ax.set_xlabel('Episodes')
    ax.set_ylabel('Return')
    ax.set_title('Learning Curves for Gradient-Free Methods')
    ax.legend()
    ax.grid(True, linestyle='--', alpha=0.7)
    
    # Save figure
    plt.tight_layout()
    plt.savefig(save_path)
    print(f"Plot saved to {save_path}")
    
    # Show figure
    plt.show()

def main():
    # Set up command line options
    parser = argparse.ArgumentParser(description='Plot RL learning curves')
    parser.add_argument('--zeroth', type=str, action='append', default=[],
                        help='Log file for zeroth-order method (can be used multiple times)')
    parser.add_argument('--population', type=str, action='append', default=[],
                        help='Log file for population method (can be used multiple times)')
    parser.add_argument('--window', type=int, default=10,
                        help='Window size for smoothing')
    parser.add_argument('--output', type=str, default='learning_curve.png',
                        help='Output file for the plot')
    parser.add_argument('--latest', action='store_true',
                        help='Use latest log files from logs directory')
    parser.add_argument('--no-filter', action='store_true',
                        help='Disable outlier filtering')
    
    args = parser.parse_args()
    
    if args.latest:
        # Find the most recent log files
        zeroth_files = glob.glob('logs/zeroth_*.txt')
        pop_files = glob.glob('logs/pop_*.txt')
        
        if zeroth_files:
            args.zeroth.append(max(zeroth_files, key=os.path.getctime))
        if pop_files:
            args.population.append(max(pop_files, key=os.path.getctime))
    
    plot_results(
        zeroth_files=args.zeroth,
        population_files=args.population,
        window_size=args.window,
        save_path=args.output,
        filter_data=not args.no_filter
    )

if __name__ == "__main__":
    main() 