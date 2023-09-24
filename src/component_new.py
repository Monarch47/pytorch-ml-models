# {filename}
import torch
from torch.utils.data import Dataset, DataLoader
from typing import Tuple, List

class FeatureDetector(Dataset):
    """Custom dataset for state management."""
    
    def __init__(self, data: List, labels: List, transform=None):
        self.data = data
        self.labels = labels
        self.transform = transform
        
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.data[idx]
        label = self.labels[idx]
        
        if self.transform:
            sample = self.transform(sample)
            
        return torch.tensor(sample, dtype=torch.float32), torch.tensor(label, dtype=torch.long)


def create_dataloader(dataset: Dataset, batch_size: int = 128, shuffle: bool = True) -> DataLoader:
    """Create a DataLoader with standard configuration."""
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=2)
