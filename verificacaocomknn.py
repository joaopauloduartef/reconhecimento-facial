# verificacaocomknn.py

import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from sklearn.neighbors import NearestNeighbors
import matplotlib.pyplot as plt
from PIL import Image
from collections import Counter
import numpy as np


# --- Definição da Classe do Modelo ---
class SqueezeNetRegressor(nn.Module):
    def __init__(self):
        super(SqueezeNetRegressor, self).__init__()
        base = models.squeezenet1_1(pretrained=False)

        base.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(512, 384, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        self.features = base.features
        self.classifier = base.classifier
        self.avg = nn.AdaptiveAvgPool2d((1, 1))

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        x = self.avg(x)
        return x.view(x.size(0), 384)


# --- Definição da Classe de Verificação com KNN ---
class verificacaocomknn:
    def __init__(self, model, dataset, Z_pred, device='cpu'):
        self.model = model
        self.dataset = dataset
        self.device = device

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

        # Calcula os rótulos baseados no índice (índice // 20)
        self.labels = np.array([i // 20 for i in range(len(Z_pred))])

        # Ajusta o KNN com os embeddings do dataset de referência
        self.knn = NearestNeighbors(n_neighbors=5, metric='euclidean')
        self.knn.fit(Z_pred)

    def verifica_nova_imagem(self, image_path, threshold=0.6):
        img = Image.open(image_path).convert("RGB")
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        # Extrai embedding da nova imagem
        self.model.eval()
        with torch.no_grad():
            emb = self.model(img_tensor)

        # Encontra os k vizinhos mais próximos
        distances, indices = self.knn.kneighbors(emb.cpu().numpy().reshape(1, -1))

        distances = distances[0]
        indices = indices[0]

        # Obtém os rótulos dos vizinhos
        labels_5 = self.labels[indices]

        # Contagem de votos por rótulo
        count = Counter(labels_5)
        pessoa_id, votos = count.most_common(1)[0]

        # Calcula médias para tomada de decisão
        mascara_vencedor = (labels_5 == pessoa_id)
        dist_vencedor = distances[mascara_vencedor].mean()
        media = distances.mean()

        print(f"rótulos: {labels_5}")
        print(f"ID da nova imagem: {pessoa_id}")

        # Critérios de aceitação
        if media > threshold:
            existe = False
        elif votos < 3:
            existe = False
        else:
            existe = True

        return votos, pessoa_id, media, existe, distances, indices

    def visualizar_vizinhos(self, query_image_path, distances, indices):
        plt.figure(figsize=(15, 5))

        # Imagem de consulta
        ax = plt.subplot(1, 6, 1)
        img_query = Image.open(query_image_path).convert("RGB")
        plt.imshow(img_query)
        plt.title("Nova Imagem (Consulta)")
        plt.axis("off")

        # Vizinhos mais próximos
        for i in range(0, 5):
            neighbor_idx = indices[i]
            dist = distances[i]

            ax = plt.subplot(1, 6, i + 2)
            # Usa o dataset guardado no self
            img_neighbor, _ = self.dataset[neighbor_idx]
            plt.imshow(img_neighbor.permute(1, 2, 0))
            plt.title(f"Vizinho {i}\nDist: {dist:.2f}")
            plt.axis("off")

        plt.show()


# --- Função para carregar o dataset ---
def carregar_dataset(root_dir):
    """Carrega o dataset de imagens."""
    valid_exts = (".png", ".jpg", ".jpeg", ".bmp", ".gif")
    paths = [
        os.path.join(root_dir, f)
        for f in sorted(os.listdir(root_dir))
        if f.lower().endswith(valid_exts)
    ]

    class ImageFolderIndexed(Dataset):
        def __init__(self, paths):
            self.paths = paths
            self.transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor()
            ])

        def __len__(self):
            return len(self.paths)

        def __getitem__(self, idx):
            img = Image.open(self.paths[idx]).convert("RGB")
            return self.transform(img), idx

    return ImageFolderIndexed(paths)


# --- Script Principal ---
if __name__ == "__main__":
    # --- 1. Configuração do Dispositivo ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Usando dispositivo: {device}")

    # --- 2. Caminhos ---
    pesos_path = "weights/checkpoint_completo.pth.zip"
    dataset_root = "imagens_cadastradas" # Altere se necessário

    # --- 3. Carregar Dataset ---
    print("Carregando dataset...")
    dataset = carregar_dataset(dataset_root)

    # --- 4. Criar DataLoader ---
    # O dataloader deve manter os índices
    dataloader = DataLoader(dataset, batch_size=32, shuffle=False) # Shuffle deve ser False para manter ordem

    # --- 5. Inicializar e Carregar Modelo ---
    print("Inicializando e carregando modelo...")
    model = SqueezeNetRegressor().to(device)

    # Tenta carregar o checkpoint
    try:
        checkpoint = torch.load(pesos_path, map_location=device)
        # Assumindo que o estado do modelo está sob a chave 'model_state_dict'
        # Se estiver diferente no seu checkpoint, ajuste aqui.
        # Por exemplo, se o modelo inteiro foi salvo: model.load_state_dict(checkpoint)
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Modelo carregado com sucesso.")
    except FileNotFoundError:
        print(f"Erro: Arquivo de pesos não encontrado em {pesos_path}")
        exit()
    except KeyError:
        print("Erro: Chave 'model_state_dict' não encontrada no checkpoint. Verifique a estrutura do arquivo.")
        exit()

    model.eval() # Define para modo de avaliação

    # --- 6. Extrair Embeddings do Dataset ---
    print("Extraindo embeddings do dataset...")
    Z_pred = np.zeros((len(dataset), 384))
    model.eval() # Garante modo de avaliação
    with torch.no_grad():
        for i in range(len(dataset)):
            img, _ = dataset[i] # Obtém a imagem e o índice
            img = img.unsqueeze(0).to(device) # Adiciona dimensão de batch
            out = model(img)
            Z_pred[i] = out.cpu().numpy()[0]

    print(f"Embeddings extraídos. Shape: {Z_pred.shape}")

    # --- 7. Inicializar a Classe de Verificação ---
    print("Inicializando verificação KNN...")
    verificacao = verificacaocomknn(model, dataset, Z_pred, device)

    # --- 8. Caminho da Imagem de Consulta ---
    caminho_img = "imagens_cadastradas/imagem_0003_0016.jpg" # Altere se necessário

    # --- 9. Verificar Nova Imagem ---
    print(f"\n--- Comparando a nova imagem '{caminho_img}' com o dataset ---")
    votos, pessoa_id, media, existe, dists, inds = verificacao.verifica_nova_imagem(caminho_img, threshold=0.6)

    if existe:
        print(f"Pessoa identificada: ID {pessoa_id} e média de distancia: {media:.6f}")
    elif votos < 3:
        print(f"Pessoa identificada: não foi possível identificar o id. Média de distância: {media:.6f}")
    else:
        print(f"Pessoa desconhecida. média de distância: {media:.6f}")

    # --- 10. Visualizar Vizinhos ---
    print(f"\n--- Visualizando os vizinhos mais próximos de '{caminho_img}' no dataset ---")
    verificacao.visualizar_vizinhos(caminho_img, dists, inds)
    print("\nScript finalizado.")
