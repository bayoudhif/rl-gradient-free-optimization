# Reinforcement Learning Gradient-Free Optimization

This project implements two gradient-free reinforcement learning methods for policy optimization:
1. Zeroth-order Optimization
2. Population Method

Both methods are applied to the LunarLanderContinuous environment from OpenAI Gym/Gymnasium.

## Project Goals

The main objectives of this project are:
1. Implement a parametric policy using PyTorch (8 inputs, 128 hidden neurons, 2 outputs)
2. Implement and compare two gradient-free optimization methods:
   - Zeroth-order optimization: Uses two opposite perturbations to estimate gradient
   - Population method: Uses multiple perturbations and selects the best one
3. Evaluate both methods on LunarLanderContinuous-v3 environment
4. Compare learning curves and performance of both methods

## Requirements

Install the required packages:
```
pip install -r requirements.txt
```

Or install them individually:
```
pip install torch numpy gymnasium[box2d] matplotlib
```

## Project Structure

- `policy.py`: Implementation of the policy network (PyTorch nn.Module with 8 inputs, 128 hidden neurons, 2 outputs)
- `zeroth_order.py`: Implementation of the Zeroth-order optimization method
- `population.py`: Implementation of the Population method
- `main.py`: Main script to run both methods and compare them
- `plot_results.py`: Script to visualize learning curves
- `logs/`: Directory containing experiment log files
- `img/`: Directory containing generated plots
- `requirements.txt`: List of required dependencies

## Environment Description

The LunarLanderContinuous-v3 environment from Gymnasium:
- **State space**: 8-dimensional vector
  - (x, y) coordinates of the lander
  - (vx, vy) velocities
  - Angle and angular velocity
  - Left and right leg contact points
- **Action space**: 2-dimensional continuous vector 
  - Main engine throttle (-1 to +1)
  - Side engines throttle (-1 to +1)
- **Goal**: Land the spacecraft safely between the flags without crashing
- **Rewards**:
  - Successful landing: +100 to +140 points
  - Crashing: -100 points
  - Using engine fuel: small negative rewards
  - Moving away from landing pad: negative rewards

## Algorithm Details

### Zeroth-Order Optimization

This method approximates gradients without computing derivatives:

1. Generate a random perturbation vector δ
2. Create two perturbed parameter sets:
   - θ+ = θ + δ
   - θ- = θ - δ
3. Evaluate the reward R(θ+) and R(θ-) for each perturbation
4. Compute the gradient estimate: g = (R(θ+) - R(θ-)) * δ / 2
5. Update parameters: θ = θ + lr * g
6. Repeat for multiple iterations

### Population Method

This method evolves a population of policies:

1. Generate N random perturbations of the current parameters θ
2. Evaluate the reward for each perturbed parameter set
3. Select the best-performing parameters 
4. Replace the current parameters with the best ones
5. Repeat for multiple generations

## Running the Project

### Basic Usage

To run both methods with default parameters:
```
python main.py
```

### Command-line Options

```
python main.py --method [zeroth|population|both] --episodes N --lr LR --pop_size N --eval_episodes N --seed N
```

Options:
- `--method`: Optimization method to use (default: both)
- `--episodes`: Number of episodes to train (default: 200)
- `--lr`: Learning rate for zeroth-order method (default: 0.01)
- `--pop_size`: Population size for population method (default: 10)
- `--eval_episodes`: Number of episodes to evaluate each perturbation (default: 3)
- `--seed`: Random seed for reproducibility (default: 42)

## Detailed Experiment Guide

### 1. Initial Test Run
First, verify everything works with a small number of episodes:
```
python main.py --method both --episodes 20 --eval_episodes 2
```
This should:
- Run both methods for 20 episodes
- Use 2 evaluation episodes per perturbation
- Create log files with initial results

### 2. Learning Rate Experiment (Zeroth-order)
Test different learning rates to find optimal value:
```
python main.py --method zeroth --episodes 100 --lr 0.001 --eval_episodes 3
python main.py --method zeroth --episodes 100 --lr 0.01 --eval_episodes 3
python main.py --method zeroth --episodes 100 --lr 0.1 --eval_episodes 3
```
Expected results:
- Too small learning rate (0.001): Slow learning
- Too large learning rate (0.1): Unstable learning
- Optimal learning rate (0.01): Balanced learning speed and stability

### 3. Population Size Experiment
Test different population sizes:
```
python main.py --method population --episodes 100 --pop_size 5 --eval_episodes 3
python main.py --method population --episodes 100 --pop_size 10 --eval_episodes 3
python main.py --method population --episodes 100 --pop_size 20 --eval_episodes 3
```
Expected results:
- Small population (5): Less exploration, faster but potentially suboptimal
- Large population (20): Better exploration but slower learning
- Medium population (10): Good balance of exploration and learning speed

### 4. Evaluation Stability Experiment
Test different numbers of evaluation episodes:
```
python main.py --method both --episodes 100 --eval_episodes 1
python main.py --method both --episodes 100 --eval_episodes 3
python main.py --method both --episodes 100 --eval_episodes 5
```
Expected results:
- Single evaluation (1): High variance in results
- Multiple evaluations (3-5): More stable and reliable performance estimates

### 5. Final Comparison
Run both methods with optimal parameters:
```
python main.py --method both --episodes 500 --eval_episodes 3 --lr 0.01 --pop_size 10
```
This should:
- Run both methods for 500 episodes
- Use optimal parameters found from previous experiments
- Generate comprehensive learning curves

## Expected Results

### Learning Curves
The learning curves should show:
1. Initial random performance (around -200 to -100)
2. Gradual improvement over episodes
3. Eventual convergence to a stable policy
4. Possible final performance around +50 to +200

### Method Comparison
Expected differences between methods:
1. Zeroth-order Optimization:
   - More stable learning
   - Potentially slower convergence
   - Better for fine-tuning

2. Population Method:
   - More exploration
   - Potentially faster initial learning
   - Better at escaping local optima

## Visualizing Results

### Plotting Script Details

The `plot_results.py` script provides several features:
- Smoothing the learning curves with a moving average
- Filtering outliers for better visualization
- Supporting multiple runs for each method
- Saving high-quality plots to the img/ directory

### Plotting Commands

All plots will be saved to the `img/` directory. Here are the commands to generate the different visualizations:

#### 1. Learning Rate Comparison (Zeroth-order)
```
python plot_results.py --zeroth logs/zeroth_lr0.001_ep100_eval3_20250510-153040.txt --zeroth logs/zeroth_lr0.01_ep100_eval3_20250510-153056.txt --zeroth logs/zeroth_lr0.1_ep100_eval3_20250510-153122.txt --output learning_rates.png
```

#### 2. Population Size Comparison
```
python plot_results.py --population logs/pop_size5_ep100_eval3_20250510-153145.txt --population logs/pop_size10_ep100_eval3_20250510-153203.txt --population logs/pop_size20_ep100_eval3_20250510-153231.txt --output population_sizes.png
```

#### 3. Evaluation Episodes Comparison (Zeroth-order)
```
python plot_results.py --zeroth logs/zeroth_lr0.01_ep100_eval1_20250510-153436.txt --zeroth logs/zeroth_lr0.01_ep100_eval3_20250510-153056.txt --zeroth logs/zeroth_lr0.01_ep100_eval5_20250510-153823.txt --output eval_episodes_zeroth.png
```

#### 4. Evaluation Episodes Comparison (Population Method)
```
python plot_results.py --population logs/pop_size10_ep100_eval1_20250510-153439.txt --population logs/pop_size10_ep100_eval3_20250510-153203.txt --population logs/pop_size10_ep100_eval5_20250510-153836.txt --output eval_episodes_pop.png
```

#### 5. Final Method Comparison (500 episodes)
```
python plot_results.py --zeroth logs/zeroth_lr0.01_ep500_eval3_20250510-154058.txt --population logs/pop_size10_ep500_eval3_20250510-154131.txt --output final_comparison.png
```

#### 6. Latest Run Comparison
```
python plot_results.py --latest --output latest_comparison.png
```

### Customizing Plots

The plotting script supports several options:
```
python plot_results.py --help
```

- `--zeroth FILE`: Add a zeroth-order log file to plot (can be used multiple times)
- `--population FILE`: Add a population method log file to plot (can be used multiple times)
- `--window N`: Set the smoothing window size (default: 10)
- `--output FILE`: Specify the output filename (saved to img/ directory)
- `--latest`: Use the latest log files from the logs directory
- `--no-filter`: Disable outlier filtering

## Reproducibility

To ensure reproducible results:
- All random seeds are set at the beginning of each experiment
- The seed value affects:
  - Policy parameter initialization
  - Random perturbation generation
  - Environment randomness
- Use the same seed across experiments for fair comparison
- Running multiple seeds (e.g., 42, 43, 44) and averaging results is recommended for robust evaluation

## Analysis Points

When analyzing results, consider:
1. Convergence speed: How quickly does each method learn?
2. Final performance: What is the highest average reward achieved?
3. Stability of learning: How consistent are the results?
4. Sample efficiency: How many episodes are needed to achieve good performance?
5. Variance in performance: How much do results vary between runs?
6. Computational efficiency: How much time does each method take?

## File Details

Here's what each Python file does:

- `policy.py`: 
  - Defines the Policy class (PyTorch nn.Module)
  - Implements the neural network architecture
  - Provides methods for action selection and parameter management

- `zeroth_order.py`:
  - Implements the zeroth_order_optimization function
  - Handles perturbation generation, evaluation, and parameter updates
  - Includes logging and reporting functionality

- `population.py`:
  - Implements the population_method function
  - Handles population generation, evaluation, and selection
  - Includes logging and reporting functionality

- `main.py`:
  - Provides a command-line interface for running experiments
  - Handles argument parsing and method selection
  - Calls either or both optimization methods

- `plot_results.py`:
  - Reads log files and extracts performance data
  - Applies smoothing and outlier filtering
  - Generates and saves comparison plots

## Notes

- LunarLanderContinuous-v3 is a challenging environment
- Results may vary between runs due to randomness
- Multiple runs with different seeds recommended for robust comparison
- Learning curves may show high variance initially
- Both methods should eventually learn to land the lunar lander safely
- Training time can vary from minutes to hours depending on episodes and evaluation settings 