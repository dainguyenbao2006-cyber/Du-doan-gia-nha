import torch
import torch.nn as nn

class HousingPriceModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        
        self.model = nn.Sequential(
            nn.Linear(input_size, 128),
            nn.BatchNorm1d(128),
            nn.LeakyReLU(),
            nn.Dropout(0.2),

           
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(),

            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(),

            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.model(x)

