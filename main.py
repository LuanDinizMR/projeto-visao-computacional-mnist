
from src.dataset import carregar_dados, visualizar_exemplos


def main():
    print("=== Projeto MNIST ===")

    treino, validacao, teste = carregar_dados()

    visualizar_exemplos()

    print("Dados preparados com sucesso!")


if __name__ == "__main__":
    main()
