# {filename}
import torch
import torch.nn as nn
import torch.nn.functional as F

class ImageProcessor(nn.Module):
    """Neural network for state management."""
    
    def __init__(self, input_dim: int = 128, hidden_dim: int = 128, output_dim: int = 100):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim // 2)
        self.fc3 = nn.Linear(hidden_dim // 2, output_dim)
        self.dropout = nn.Dropout(0.2)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = F.relu(self.fc2(x))
        x = self.fc3(x)
        return x
