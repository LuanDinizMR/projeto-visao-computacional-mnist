
import csv
import time
from pathlib import Path

import torch
import torch.nn as nn

from src.dataset import carregar_dados
from src.model import MLP


def testar_arquitetura(
    camadas_ocultas,
    treino_loader,
    validacao_loader,
    epocas=5
):
    modelo = MLP(camadas_ocultas=camadas_ocultas)
    criterio = nn.CrossEntropyLoss()
    otimizador = torch.optim.SGD(
        modelo.parameters(),
        lr=0.01
    )

    melhor_perda = float("inf")
    inicio = time.perf_counter()

    for epoca in range(epocas):
        modelo.train()

        for imagens, rotulos in treino_loader:
            otimizador.zero_grad()

            saidas = modelo(imagens)
            perda = criterio(saidas, rotulos)

            perda.backward()
            otimizador.step()

        # Avaliar no conjunto de validacao
        modelo.eval()
        perda_total = 0.0

        with torch.no_grad():
            for imagens, rotulos in validacao_loader:
                saidas = modelo(imagens)
                perda = criterio(saidas, rotulos)

                perda_total += perda.item() * imagens.size(0)

        perda_validacao = (
            perda_total / len(validacao_loader.dataset)
        )

        melhor_perda = min(
            melhor_perda, perda_validacao
        )

        print(
            f"  Epoca {epoca + 1}/{epocas} | "
            f"Validacao: {perda_validacao:.4f}"
        )

    tempo = time.perf_counter() - inicio

    parametros = sum(
        p.numel() for p in modelo.parameters()
    )

    return melhor_perda, parametros, tempo


def main():
    torch.manual_seed(42)

    treino, validacao, _ = carregar_dados()

    arquiteturas = {
        "MLP-A": (64,),
        "MLP-B": (128, 64),
        "MLP-C": (256, 128, 64)
    }

    resultados = []

    for nome, camadas in arquiteturas.items():
        print(f"\n=== {nome}: {camadas} ===")

        # Mesma inicializacao aleatoria reproduzivel
        torch.manual_seed(42)

        perda, parametros, tempo = testar_arquitetura(
            camadas,
            treino,
            validacao,
            epocas=5
        )

        resultados.append({
            "modelo": nome,
            "camadas": str(camadas),
            "parametros": parametros,
            "perda_validacao": perda,
            "tempo_segundos": tempo
        })

    Path("results").mkdir(exist_ok=True)

    with open(
        "results/comparacao_arquiteturas.csv",
        "w",
        newline="",
        encoding="utf-8"
    ) as arquivo:
        escritor = csv.DictWriter(
            arquivo,
            fieldnames=resultados[0].keys()
        )
        escritor.writeheader()
        escritor.writerows(resultados)

    melhor = min(
        resultados,
        key=lambda r: r["perda_validacao"]
    )

    print("\n=== Comparacao final ===")

    for resultado in resultados:
        print(
            f"{resultado['modelo']} | "
            f"Parametros: {resultado['parametros']} | "
            f"Perda: {resultado['perda_validacao']:.4f} | "
            f"Tempo: {resultado['tempo_segundos']:.2f}s"
        )

    print(
        f"\nMelhor arquitetura: {melhor['modelo']}"
    )


if __name__ == "__main__":
    main()
