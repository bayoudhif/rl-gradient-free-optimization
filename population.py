import numpy as np
import torch
import gymnasium as gym
from policy import Policy
import time
import os
import random

def population_method(env_name="LunarLanderContinuous-v3", num_episodes=1000, 
                     population_size=10, eval_episodes=3, log_file=None, seed=42):
    """
    Population method for policy optimization
    Args:
        env_name: name of the environment
        num_episodes: number of episodes to train
        population_size: number of perturbations to generate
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
        log_file = f"logs/pop_size{population_size}_ep{num_episodes}_eval{eval_episodes}_{timestamp}.txt"
    
    # Initialize environment and policy
    env = gym.make(env_name)
    if seed is not None:
        env.reset(seed=seed)  # Set environment seed
    
    state_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    policy = Policy(state_dim, 128, action_dim)
    
    # Open log file and write experiment details
    f = open(log_file, "w")
    f.write(f"Experiment: Population Method\n")
    f.write(f"Parameters:\n")
    f.write(f"- Population size: {population_size}\n")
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
        
        # Generate population of perturbations
        population_rewards = []
        population_params = []
        
        for i in range(population_size):
            # Generate perturbation
            perturbed_params = []
            for param in params:
                # Generate random perturbation
                noise = np.random.randn(*param.shape) * 0.1  # Scale factor for perturbation
                perturbed_params.append(param + noise)
            
            # Set policy parameters to the perturbed ones
            policy.set_params(perturbed_params)
            
            # Evaluate perturbed policy
            reward = evaluate_policy(env, policy, eval_episodes, f, total_episodes)
            total_episodes += eval_episodes
            
            # Store results
            population_rewards.append(reward)
            population_params.append(perturbed_params)
        
        # Find the best perturbation
        best_idx = np.argmax(population_rewards)
        best_params = population_params[best_idx]
        
        # Update policy with the best parameters
        policy.set_params(best_params)
        
        # Evaluate best policy
        reward = evaluate_policy(env, policy, 1, f, total_episodes)
        total_episodes += 1
        
        # Print progress
        elapsed_time = time.time() - start_time
        print(f"Episode {episode}/{num_episodes}, Best Reward: {population_rewards[best_idx]:.2f}, Eval Reward: {reward:.2f}, Time: {elapsed_time:.1f}s")
    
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
    population_method() 