
import argparse
import torch

from src.dataset import carregar_dados
from src.model import MLP
from src.train import treinar_modelo, plotar_perdas
from src.evaluate import avaliar_modelo


def main():
    parser = argparse.ArgumentParser(
        description="Projeto MNIST - MLP e CNN"
    )

    parser.add_argument(
        "--modo",
        type=str,
        choices=["treinar", "avaliar"],
        required=True,
        help="Escolha entre treinar ou avaliar o modelo"
    )

    parser.add_argument(
        "--epocas",
        type=int,
        default=10,
        help="Numero de epocas de treinamento"
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.01,
        help="Taxa de aprendizado"
    )

    args = parser.parse_args()

    print("=== Projeto MNIST ===")

    treino, validacao, teste = carregar_dados()

    modelo = MLP(
        hidden1=128,
        hidden2=64
    )

    if args.modo == "treinar":
        print("\n=== Treinamento da MLP ===")

        historico_treino, historico_validacao = treinar_modelo(
            modelo,
            treino,
            validacao,
            epocas=args.epocas,
            taxa_aprendizado=args.lr
        )

        plotar_perdas(
            historico_treino,
            historico_validacao
        )

        print("\nTreinamento concluido")

    elif args.modo == "avaliar":
        print("\n=== Avaliacao da MLP ===")

        modelo.load_state_dict(
            torch.load(
                "results/mlp_melhor.pth",
                map_location="cpu",
                weights_only=True
            )
        )

        print("Modelo carregado com sucesso")

        avaliar_modelo(modelo, teste)


if __name__ == "__main__":
    main()
