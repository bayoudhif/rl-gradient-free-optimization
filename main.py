import argparse
from zeroth_order import zeroth_order_optimization
from population import population_method

def main():
    # Set up command line arguments to control the training process
    parser = argparse.ArgumentParser(description='RL Gradient-Free Optimization')
    parser.add_argument('--method', type=str, default='both', choices=['zeroth', 'population', 'both'],
                        help='Optimization method to use (zeroth, population, or both)')
    parser.add_argument('--episodes', type=int, default=200,
                        help='Number of episodes to train')
    parser.add_argument('--lr', type=float, default=0.01,
                        help='Learning rate for zeroth-order method')
    parser.add_argument('--pop_size', type=int, default=10,
                        help='Population size for population method')
    parser.add_argument('--eval_episodes', type=int, default=3,
                        help='Number of episodes to evaluate each perturbation')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Run the zeroth-order method if selected
    if args.method == 'zeroth' or args.method == 'both':
        print("Running Zeroth-Order Optimization...")
        zeroth_order_optimization(
            num_episodes=args.episodes,
            learning_rate=args.lr,
            eval_episodes=args.eval_episodes,
            seed=args.seed
        )
    
    # Run the population method if selected
    if args.method == 'population' or args.method == 'both':
        print("Running Population Method...")
        population_method(
            num_episodes=args.episodes,
            population_size=args.pop_size,
            eval_episodes=args.eval_episodes,
            seed=args.seed
        )
    
    # Tell the user where to find the results and how to view them
    print("Training complete. Results logged to the logs/ directory with descriptive filenames.")
    print("To visualize results, use the plot_results.py script. For example:")
    print(f"  python plot_results.py --latest --output latest_results.png")
    print(f"  python plot_results.py --zeroth logs/zeroth_*.txt --population logs/pop_*.txt --output comparison.png")

if __name__ == "__main__":
    main() 