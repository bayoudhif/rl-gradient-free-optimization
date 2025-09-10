import numpy as np
import torch
import gymnasium as gym
from policy import Policy
import time
import os
import random

def zeroth_order_optimization(env_name="LunarLanderContinuous-v3", num_episodes=1000, 
                              learning_rate=0.01, eval_episodes=3, log_file=None, seed=42):
    """
    Zeroth-order optimization for policy optimization
    Args:
        env_name: name of the environment
        num_episodes: number of episodes to train
        learning_rate: learning rate for parameter updates
        eval_episodes: number of episodes to evaluate each perturbation
        log_file: file to log results (if None, will create based on parameters)
        seed: random seed for reproducibility
    """
    # Set random seeds for reproducibility
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Create logs directory if it doesn't exist
    if not os.path.exists('logs'):
        os.makedirs('logs')
    
    # Create log filename with experiment details if not provided
    if log_file is None:
        timestamp = time.strftime("%Y%m%d-%H%M%S")
        log_file = f"logs/zeroth_lr{learning_rate}_ep{num_episodes}_eval{eval_episodes}_{timestamp}.txt"
    
    # Initialize environment and policy
    env = gym.make(env_name)
    if seed is not None:
        env.reset(seed=seed)  # Set environment seed
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    policy = Policy(state_dim, 128, action_dim)
    
    # Open log file and write experiment details
    f = open(log_file, "w")
    f.write(f"Experiment: Zeroth-order Optimization\n")
    f.write(f"Parameters:\n")
    f.write(f"- Learning rate: {learning_rate}\n")
    f.write(f"- Number of episodes: {num_episodes}\n")
    f.write(f"- Evaluation episodes: {eval_episodes}\n")
    f.write(f"- Environment: {env_name}\n")
    f.write(f"- Random seed: {seed}\n")
    f.write(f"Results:\n")
    f.write(f"Episode,Return\n")
    
    total_episodes = 0
    start_time = time.time()
    
    for episode in range(num_episodes):
        # Get current policy parameters
        params = policy.get_params()
        
        # Generate perturbation
        perturbations = []
        for param in params:
            perturbations.append(np.random.randn(*param.shape))
        
        # Create positive and negative perturbations
        params_plus = []
        params_minus = []
        for i, param in enumerate(params):
            params_plus.append(param + perturbations[i])
            params_minus.append(param - perturbations[i])
        
        # Evaluate positive perturbation
        policy.set_params(params_plus)
        plus_reward = evaluate_policy(env, policy, eval_episodes, f, total_episodes)
        total_episodes += eval_episodes
        
        # Evaluate negative perturbation
        policy.set_params(params_minus)
        minus_reward = evaluate_policy(env, policy, eval_episodes, f, total_episodes)
        total_episodes += eval_episodes
        
        # Compute gradient estimate
        gradient = []
        for i, param in enumerate(params):
            gradient.append(0.5 * (plus_reward - minus_reward) * params_plus[i])
        
        # Update parameters
        new_params = []
        for i, param in enumerate(params):
            new_params.append(param + learning_rate * gradient[i])
        
        # Set new parameters
        policy.set_params(new_params)
        
        # Evaluate updated policy
        eval_reward = evaluate_policy(env, policy, 1, f, total_episodes)
        total_episodes += 1
        
        # Print progress
        elapsed_time = time.time() - start_time
        print(f"Episode {episode}/{num_episodes}, Reward: {eval_reward:.2f}, Time: {elapsed_time:.1f}s")
    
    # Write final statistics
    f.write(f"\nFinal Statistics:\n")
    f.write(f"- Total episodes: {total_episodes}\n")
    f.write(f"- Total time: {time.time() - start_time:.1f}s\n")
    
    f.close()
    env.close()
    return policy

def evaluate_policy(env, policy, episodes, log_file, episode_offset):
    """
    Evaluate policy for a number of episodes
    Args:
        env: gym environment
        policy: policy to evaluate
        episodes: number of episodes to evaluate
        log_file: file to log results
        episode_offset: episode number offset for logging
    Returns:
        average reward over episodes
    """
    rewards = []
    
    for i in range(episodes):
        state, _ = env.reset()
        episode_reward = 0
        done = False
        truncated = False
        
        while not (done or truncated):
            action = policy.get_action(state)
            next_state, reward, done, truncated, _ = env.step(action)
            episode_reward += reward
            state = next_state
        
        rewards.append(episode_reward)
        log_file.write(f"{episode_offset + i},{episode_reward}\n")
        log_file.flush()
    
    return np.mean(rewards)

if __name__ == "__main__":
    zeroth_order_optimization() 