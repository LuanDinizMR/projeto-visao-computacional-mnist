
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path

import time

def treinar_modelo(
    modelo,
    treino_loader,
    validacao_loader,
    epocas=10,
    taxa_aprendizado=0.01,
    nome_modelo="mlp"
):
    dispositivo = torch.device("cpu")

    modelo = modelo.to(dispositivo)

    criterio = nn.CrossEntropyLoss()

    otimizador = torch.optim.SGD(
        modelo.parameters(),
        lr=taxa_aprendizado
    )

    historico_treino = []
    historico_validacao = []

    melhor_perda = float("inf")

    Path("results").mkdir(exist_ok=True)
    #Timer para comparação de tempo
    inicio = time.perf_counter()
    for epoca in range(epocas):
        # Treinamento
        modelo.train()

        perda_total = 0.0

        for imagens, rotulos in treino_loader:
            imagens = imagens.to(dispositivo)
            rotulos = rotulos.to(dispositivo)

            otimizador.zero_grad()

            saidas = modelo(imagens)

            perda = criterio(saidas, rotulos)

            perda.backward()

            otimizador.step()

            perda_total += perda.item() * imagens.size(0)

        perda_treino = perda_total / len(
            treino_loader.dataset
        )

        # Validação
        modelo.eval()

        perda_total_validacao = 0.0

        with torch.no_grad():
            for imagens, rotulos in validacao_loader:
                imagens = imagens.to(dispositivo)
                rotulos = rotulos.to(dispositivo)

                saidas = modelo(imagens)

                perda = criterio(saidas, rotulos)

                perda_total_validacao += (
                    perda.item() * imagens.size(0)
                )

        perda_validacao = (
            perda_total_validacao /
            len(validacao_loader.dataset)
        )

        historico_treino.append(perda_treino)
        historico_validacao.append(perda_validacao)

        print(
            f"Epoca {epoca + 1}/{epocas} | "
            f"Treino: {perda_treino:.4f} | "
            f"Validacao: {perda_validacao:.4f}"
        )

        # Salvar melhor modelo
        if perda_validacao < melhor_perda:
            melhor_perda = perda_validacao

            torch.save(
                modelo.state_dict(),
                f"results/{nome_modelo}_melhor.pth"
            )
            
    #Resultado do temporisador
    tempo_total = time.perf_counter() - inicio

    print(f"\nTempo total de treinamento: {tempo_total:.2f} segundos")
    # Salva o tempo para a comparacao entre os modelos
    with open(f"results/tempo_{nome_modelo}.txt", "w") as arquivo:
        arquivo.write(f"Modelo: {nome_modelo.upper()}\n")
        arquivo.write(f"Epocas: {epocas}\n")
        arquivo.write(f"Tempo total: {tempo_total:.2f} segundos\n")
        
    return historico_treino, historico_validacao


def plotar_perdas(treino, validacao, nome_modelo="mlp"):
    epocas = range(1, len(treino) + 1)

    plt.figure(figsize=(8, 5))

    plt.plot(epocas, treino, label="Treino")
    plt.plot(epocas, validacao, label="Validacao")

    plt.xlabel("Epoca")
    plt.ylabel("Perda (Cross-Entropy)")
    plt.title(f"Curvas de perda - {nome_modelo.upper()}")

    plt.legend()
    plt.grid(True)

    plt.savefig(
        f"results/perda_{nome_modelo}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.show()
