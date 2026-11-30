
import torch
import torch.nn as nn


class CNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.rede = nn.Sequential(
            # Primeira convolucao: 1 canal de entrada e 6 filtros
            nn.Conv2d(1, 6, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # Reduz para 14x14

            # Segunda convolucao: 6 canais de entrada e 16 filtros
            nn.Conv2d(6, 16, kernel_size=5),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # Reduz para 5x5

            # Transforma os mapas de caracteristicas em um vetor
            nn.Flatten(),

            # Camadas totalmente conectadas
            nn.Linear(16 * 5 * 5, 120),
            nn.ReLU(),

            nn.Linear(120, 84),
            nn.ReLU(),

            # Saida: 10 classes (digitos de 0 a 9)
            nn.Linear(84, 10)
        )

    # Define como os dados passam pela rede
    def forward(self, x):
        return self.rede(x)
