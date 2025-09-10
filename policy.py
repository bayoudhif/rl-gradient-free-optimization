import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class Policy(nn.Module):
    def __init__(self, state_dim=8, hidden_dim=128, action_dim=2):
        super(Policy, self).__init__()
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, action_dim)
        
    def forward(self, state):
        """
        Forward pass through the network
        Args:
            state: the state of the environment (8-dimensional vector)
        Returns:
            action: continuous action values (2-dimensional vector)
        """
        x = F.relu(self.fc1(state))
        action = torch.tanh(self.fc2(x))  # Using tanh to bound actions between -1 and 1
        return action
        
    def get_action(self, state):
        """
        Get action from state
        Args:
            state: numpy array of state
        Returns:
            action: numpy array of action
        """
        state = torch.FloatTensor(state)
        with torch.no_grad():
            action = self.forward(state).numpy()
        return action
        
    def get_params(self):
        """
        Returns the parameters of the policy as a list of numpy arrays
        """
        params = []
        for param in self.parameters():
            params.append(param.data.numpy().copy())
        return params
        
    def set_params(self, params):
        """
        Set the parameters of the policy
        Args:
            params: list of numpy arrays
        """
        for i, param in enumerate(self.parameters()):
            param.data = torch.FloatTensor(params[i]) 