
from src.dataset import carregar_dados
from src.model import MLP
from src.train import treinar_modelo, plotar_perdas


def main():
    print("=== Projeto MNIST - Treinamento MLP ===")

    treino, validacao, teste = carregar_dados()

    modelo = MLP(
        hidden1=128,
        hidden2=64
    )

    historico_treino, historico_validacao = treinar_modelo(
        modelo,
        treino,
        validacao,
        epocas=10,
        taxa_aprendizado=0.01
    )

    plotar_perdas(
        historico_treino,
        historico_validacao
    )

    print("Treinamento concluido")


if __name__ == "__main__":
    main()
