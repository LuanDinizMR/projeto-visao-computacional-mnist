# Projeto de Visão Computacional — MNIST

Implementação e comparação de duas redes neurais para classificação de dígitos manuscritos do conjunto MNIST, utilizando Python e PyTorch.

Modelos implementados:
- **MLP:** rede neural totalmente conectada.
- **CNN:** rede neural convolucional inspirada na LeNet.

## 1. Instalação

Clone o repositório:

```bash
git clone https://github.com/LuanDinizMR/projeto-visao-computacional-mnist.git
cd projeto-visao-computacional-mnist
```

Crie e ative um ambiente virtual no Windows (PowerShell):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Instale as dependências:

```powershell
pip install torch torchvision numpy matplotlib scikit-learn
```

## 2. Execução

Para treinar a MLP:

```bash
python main.py --modelo mlp --modo treinar
```

Para avaliar a MLP:

```bash
python main.py --modelo mlp --modo avaliar
```

Para treinar a CNN:

```bash
python main.py --modelo cnn --modo treinar
```

Para avaliar a CNN:

```bash
python main.py --modelo cnn --modo avaliar
```

Os treinamentos utilizam, por padrão, **10 épocas** e taxa de aprendizado de **0.01**.

Para modificar esses valores:

```bash
python main.py --modelo cnn --modo treinar --epocas 20 --lr 0.005
```

## 3. Teste de hiperparâmetros

Para comparar diferentes arquiteturas da MLP:

```bash
python -m src.tuning
```

O experimento compara três configurações de camadas ocultas, utilizando cinco épocas.

## 4. Resultados

Os resultados são armazenados na pasta `results/`, incluindo:

- Gráficos das perdas de treinamento e validação.
- Matrizes de confusão.
- Pesos dos modelos treinados (`.pth`).
- Tempos de treinamento.
- Comparação de hiperparâmetros da MLP.

O conjunto MNIST é baixado automaticamente na primeira execução.