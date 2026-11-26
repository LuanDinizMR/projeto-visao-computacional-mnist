
import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
import matplotlib.pyplot as plt


def carregar_dados(batch_size=64):
    # Baixar o MNIST sem normalizar inicialmente
    transform = transforms.ToTensor()

    treino_completo = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    teste = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    # Calcular estatísticas do conjunto de treinamento
    pixels = treino_completo.data.float() / 255.0

    media = pixels.mean().item()
    desvio = pixels.std(unbiased=False).item()

    print(f"Media dos pixels: {media:.4f}")
    print(f"Desvio padrao: {desvio:.4f}")

    # Normalizar usando as estatísticas calculadas
    normalizacao = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((media,), (desvio,))
    ])

    treino_completo.transform = normalizacao
    teste.transform = normalizacao

    # Separar treino e validação (80% / 20%)
    gerador = torch.Generator().manual_seed(42)

    treino, validacao = random_split(
        treino_completo,
        [48000, 12000],
        generator=gerador
    )

    treino_loader = DataLoader(
        treino, batch_size=batch_size, shuffle=True
    )

    validacao_loader = DataLoader(
        validacao, batch_size=batch_size, shuffle=False
    )

    teste_loader = DataLoader(
        teste, batch_size=batch_size, shuffle=False
    )

    print(f"Treino: {len(treino)} imagens")
    print(f"Validacao: {len(validacao)} imagens")
    print(f"Teste: {len(teste)} imagens")

    # Quantidade de exemplos por classe
    contagens = torch.bincount(
        treino_completo.targets, minlength=10
    )

    for digito, quantidade in enumerate(contagens):
        print(f"Digito {digito}: {quantidade.item()} imagens")

    return treino_loader, validacao_loader, teste_loader


def visualizar_exemplos():
    dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True
    )

    fig, axes = plt.subplots(2, 5, figsize=(10, 5))

    for digito in range(10):
        indice = (dataset.targets == digito).nonzero()[0].item()
        imagem, rotulo = dataset[indice]

        ax = axes[digito // 5, digito % 5]
        ax.imshow(imagem, cmap="gray")
        ax.set_title(f"Digito {rotulo}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("results/exemplos_mnist.png", dpi=150)
    plt.show()
