
import torch.nn as nn


class MLP(nn.Module):
    def __init__(self, camadas_ocultas=(128, 64)):
        super().__init__()

        camadas = [nn.Flatten()]
        entrada = 784

        # Cria as camadas ocultas dinamicamente
        for neuronios in camadas_ocultas:
            camadas.append(nn.Linear(entrada, neuronios))
            camadas.append(nn.ReLU())
            entrada = neuronios

        # Camada de saida com 10 classes
        camadas.append(nn.Linear(entrada, 10))

        self.rede = nn.Sequential(*camadas)

    def forward(self, x):
        return self.rede(x)
