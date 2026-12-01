
import torch
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay
)


def avaliar_modelo(modelo, teste_loader, nome_modelo="mlp"):
    modelo.eval()

    verdadeiros = []
    previstos = []

    with torch.no_grad():
        for imagens, rotulos in teste_loader:
            saidas = modelo(imagens)
            predicoes = torch.argmax(saidas, dim=1)

            verdadeiros.extend(rotulos.numpy())
            previstos.extend(predicoes.numpy())

    verdadeiros = np.array(verdadeiros)
    previstos = np.array(previstos)

    acuracia = accuracy_score(verdadeiros, previstos)
    precisao = precision_score(
        verdadeiros, previstos,
        average="macro", zero_division=0
    )
    revocacao = recall_score(
        verdadeiros, previstos,
        average="macro", zero_division=0
    )
    f1 = f1_score(
        verdadeiros, previstos,
        average="macro", zero_division=0
    )

    print(f"\n=== Resultados {nome_modelo.upper()} ===")
    print(f"Acuracia: {acuracia:.4f}")
    print(f"Precisao macro: {precisao:.4f}")
    print(f"Revocacao macro: {revocacao:.4f}")
    print(f"F1 macro: {f1:.4f}")

    matriz = confusion_matrix(
        verdadeiros,
        previstos,
        labels=list(range(10))
    )

    np.savetxt(
        f"results/matriz_{nome_modelo}.csv",
        matriz,
        fmt="%d",
        delimiter=","
    )

    fig, ax = plt.subplots(figsize=(9, 8))

    display = ConfusionMatrixDisplay(
        confusion_matrix=matriz,
        display_labels=list(range(10))
    )

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        colorbar=False
    )

    plt.title(f"Matriz de Confusao - {nome_modelo.upper()}")
    plt.tight_layout()

    plt.savefig(
        f"results/matriz_{nome_modelo}.png",
        dpi=150
    )

    plt.show()

    # Identificar os pares de classes mais confundidos
    matriz_simetrica = matriz + matriz.T

    pares = []

    for i in range(10):
        for j in range(i + 1, 10):
            pares.append(
                (i, j, matriz_simetrica[i, j])
            )

    pares.sort(key=lambda x: x[2], reverse=True)

    print("\nDigitos mais confundidos:")
    for i, j, total in pares[:5]:
        print(f"{i} e {j}: {total} confusoes")
