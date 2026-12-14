import torch
import torch.nn as nn

class MNISTModel(nn.Module):
  
  def __init__(self):
    super().__init__()
    
    self.flatten = nn.Flatten()
    
    self.network = nn.Sequential(
      nn.Linear(28 * 28, 128),
      nn.ReLU(),
      nn.Linear(128, 10)
    )
    
  def forward(self, x):
    x = self.flatten(x)
    x = self.network(x)
    return x