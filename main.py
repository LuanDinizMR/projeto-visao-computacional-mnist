
import argparse
import torch

from src.dataset import carregar_dados
from src.model import MLP
from src.cnn import CNN
from src.train import treinar_modelo, plotar_perdas
from src.evaluate import avaliar_modelo


def main():
    parser = argparse.ArgumentParser(
        description="Projeto MNIST - MLP e CNN"
    )

    parser.add_argument(
        "--modelo",
        choices=["mlp", "cnn"],
        required=True,
        help="Modelo a ser utilizado"
    )

    parser.add_argument(
        "--modo",
        choices=["treinar", "avaliar"],
        required=True,
        help="Treinar ou avaliar o modelo"
    )

    parser.add_argument(
        "--epocas",
        type=int,
        default=10
    )

    parser.add_argument(
        "--lr",
        type=float,
        default=0.01
    )

    args = parser.parse_args()

    print(f"=== Projeto MNIST - {args.modelo.upper()} ===")

    treino, validacao, teste = carregar_dados()

    # Selecionar a arquitetura
    if args.modelo == "mlp":
        modelo = MLP(camadas_ocultas=(128, 64))
    else:
        modelo = CNN()

    if args.modo == "treinar":
        # Treinar e salvar os pesos
        historico_treino, historico_validacao = treinar_modelo(
            modelo,
            treino,
            validacao,
            epocas=args.epocas,
            taxa_aprendizado=args.lr,
            nome_modelo=args.modelo
        )

        plotar_perdas(
            historico_treino,
            historico_validacao,
            nome_modelo=args.modelo
        )

        print("\nTreinamento concluido!")

    elif args.modo == "avaliar":
        # Carregar pesos treinados
        caminho = f"results/{args.modelo}_melhor.pth"

        modelo.load_state_dict(
            torch.load(
                caminho,
                map_location="cpu",
                weights_only=True
            )
        )

        print("Modelo carregado com sucesso!")

        avaliar_modelo(
            modelo,
            teste,
            nome_modelo=args.modelo
        )


if __name__ == "__main__":
    main()
