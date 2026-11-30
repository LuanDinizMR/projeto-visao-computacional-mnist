
import torch
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, hidden1=128, hidden2=64):
        super().__init__()

        self.rede = nn.Sequential(
            nn.Flatten(),

            nn.Linear(784, hidden1),
            nn.ReLU(),

            nn.Linear(hidden1, hidden2),
            nn.ReLU(),

            nn.Linear(hidden2, 10)
        )

    def forward(self, x):
        return self.rede(x)
