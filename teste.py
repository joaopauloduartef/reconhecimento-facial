#OBS: caso o script dar erro execute "xhost +local:" no terminal e tente novamente
import os
import re
import cv2
import time
import torch
import logging
import tempfile
import matplotlib
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt

from PIL import Image
from datetime import datetime
from collections import Counter
from torchvision import transforms, models
from sklearn.neighbors import NearestNeighbors
from torch.utils.data import Dataset, DataLoader

matplotlib.use('TkAgg')
os.environ.pop("QT_QPA_PLATFORM", None)

#══════════════════════════════════════════════════════════════════════════════
#SISTEMA DE LOGGING
#══════════════════════════════════════════════════════════════════════════════
def setup_logger(log_dir="logs", log_filename="sistema_facial.log"):

    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(log_dir, log_filename)

    logger = logging.getLogger("SistemaFacial")
    logger.setLevel(logging.DEBUG)

    fmt = logging.Formatter(
        fmt="%(asctime)s  [%(levelname)-8s]  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    # ── Arquivo: registra INFO, WARNING e ERROR ──────────────────────────────
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)

    # ── Terminal: exibe apenas WARNING e ERROR ───────────────────────────────
    sh = logging.StreamHandler()
    sh.setLevel(logging.WARNING)
    sh.setFormatter(fmt)

    logger.addHandler(fh)
    logger.addHandler(sh)

    logger.info(f"Logger iniciado. Arquivo de log: {os.path.abspath(log_path)}")
    return logger

# Logger global — instanciado antes de tudo para estar disponível em todo o módulo
logger = setup_logger()
#══════════════════════════════════════════════════════════════════════════════
#MODELO NEURAL
#══════════════════════════════════════════════════════════════════════════════
class SqueezeNetRegressor(nn.Module):
    def __init__(self):
        super(SqueezeNetRegressor, self).__init__()
        base = models.squeezenet1_1(weights=None)  # weights=None substitui pretrained=False
        base.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Conv2d(512, 384, kernel_size=1),
            nn.ReLU(inplace=True)
        )
        self.features   = base.features
        self.classifier = base.classifier
        self.avg        = nn.AdaptiveAvgPool2d((1, 1))
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        x = self.avg(x)
        return x.view(x.size(0), 384)

#══════════════════════════════════════════════════════════════════════════════
#DATASET DE IMAGENS
#══════════════════════════════════════════════════════════════════════════════
class ImageFolderIndexed(Dataset):
    """Dataset simples que carrega imagens de uma pasta em ordem alfabética."""
    VALID_EXTS = (".png", ".jpg", ".jpeg", ".bmp", ".gif")
    def __init__(self, root_dir):
        self.paths = [
            os.path.join(root_dir, f)
            for f in sorted(os.listdir(root_dir))
            if f.lower().endswith(self.VALID_EXTS)
        ]
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, idx):
        img = Image.open(self.paths[idx]).convert("RGB")
        return self.transform(img), idx

#══════════════════════════════════════════════════════════════════════════════
#SISTEMA DE VERIFICAÇÃO KNN
#══════════════════════════════════════════════════════════════════════════════
class VerificacaoKNN:
    """
    Encapsula o modelo neural + KNN para verificar se uma pessoa
    já está cadastrada no banco de imagens.
    """
    def __init__(self, model, device, dataset_root, images_per_person=20):
        self.model            = model
        self.device           = device
        self.dataset_root     = dataset_root 
        self.images_per_person = images_per_person
        self.knn              = None
        self.labels           = None
        self.dataset          = None
        self.transform        = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor()
        ])
        self.rebuild()

    # ------------------------------------------------------------------
    def rebuild(self):
        """
        (Re)constrói o KNN a partir do estado atual da pasta de imagens.
        Deve ser chamado sempre que novas imagens forem salvas no disco.
        """
        if not os.path.isdir(self.dataset_root):
            os.makedirs(self.dataset_root, exist_ok=True)

        self.dataset = ImageFolderIndexed(self.dataset_root)
        n = len(self.dataset)

        if n == 0:
            logger.warning("[KNN] Dataset vazio — verificação desativada até o primeiro cadastro.")
            self.knn    = None
            self.labels = None
            return

        # Extrai embeddings de todas as imagens do dataset
        logger.info(f"[KNN] Extraindo embeddings de {n} imagens...")
        Z = np.zeros((n, 384))
        self.model.eval()
        with torch.no_grad():
            for i in range(n):
                img, _ = self.dataset[i]
                img    = img.unsqueeze(0).to(self.device)
                Z[i]   = self.model(img).cpu().numpy()[0]

        # Rótulos: cada bloco de `images_per_person` imagens pertence a uma pessoa
        self.labels = np.array([i // self.images_per_person for i in range(n)])

        # Número de vizinhos limitado pelo tamanho do dataset
        k = min(5, n)
        self.knn = NearestNeighbors(n_neighbors=k, metric='euclidean')
        self.knn.fit(Z)
        logger.info(f"[KNN] Pronto. {n} imagens · {n // self.images_per_person} pessoa(s) cadastrada(s).")

    # ------------------------------------------------------------------
    def verificar(self, image_path, threshold=0.6):
        """
        Verifica se a pessoa na imagem já está cadastrada.

        Retorna:
            existe   (bool)  – True  → já cadastrada
            pessoa_id (int)  – ID estimado da pessoa
            media    (float) – distância média dos 5 vizinhos
        """
        if self.knn is None:
            # Nenhuma pessoa cadastrada ainda
            return False, -1, float('inf')

        img = Image.open(image_path).convert("RGB")
        img_tensor = self.transform(img).unsqueeze(0).to(self.device)

        self.model.eval()
        with torch.no_grad():
            emb = self.model(img_tensor)

        distances, indices = self.knn.kneighbors(emb.cpu().numpy().reshape(1, -1))
        distances = distances[0]
        indices   = indices[0]

        labels_viz = self.labels[indices]
        count      = Counter(labels_viz)
        pessoa_id, votos = count.most_common(1)[0]
        media = distances.mean()

        logger.info(f"[KNN] Vizinhos rótulos: {labels_viz}  |  distâncias: {np.round(distances, 4)}")
        logger.info(f"[KNN] Candidato: ID={pessoa_id}  votos={votos}  média_dist={media:.4f}")

        # Critérios de aceitação (mesmos do script original)
        if media > threshold:
            existe = False
        elif votos < 3:
            existe = False
        else:
            existe = True

        return existe, pessoa_id, media

#══════════════════════════════════════════════════════════════════════════════
#ALINHADOR FACIAL
#══════════════════════════════════════════════════════════════════════════════
class FaceAlignerSimple:
    def __init__(self, output_size=(128, 128), save_dir="imagens_cadastradas"):
        self.output_size = output_size
        self.save_dir    = save_dir
        self.total_saved = 0
        os.makedirs(self.save_dir, exist_ok=True)
        self._init_cascades()
        self._init_template()
        self.temp_capture_buffer = []
        self.is_registered       = False
        self.verification_done   = False
        self.name_input_done     = False
        self.user_name           = " "

    def _init_cascades(self):
        cascades_path = "src/"
        self.face_cascade = cv2.CascadeClassifier(
            os.path.join(cascades_path, "haarcascade_frontalface_default.xml"))
        self.eye_cascade  = cv2.CascadeClassifier(
            os.path.join(cascades_path, "haarcascade_eye.xml"))
        if self.face_cascade.empty():
            raise FileNotFoundError("Não foi possível carregar haarcascade_frontalface_default.xml")
        if self.eye_cascade.empty():
            raise FileNotFoundError("Não foi possível carregar haarcascade_eye.xml")

    def _init_template(self):
        w, h = self.output_size
        sx, sy = w / 128.0, h / 128.0
        self.dst_left_eye  = (int(40 * sx), int(46 * sy))
        self.dst_right_eye = (int(84 * sx), int(46 * sy))

    def count_existing_images(self):
        pattern = re.compile(r'^.+_\d{8}_\d{6}_\d{3}\.jpg$')
        images  = [f for f in os.listdir(self.save_dir) if pattern.match(f)]
        self.total_saved = len(images)

    def _detect_face_and_eyes(self, image):
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        # 
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(4,4))
        gray = clahe.apply(gray)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 7, minSize=(80, 80))
        if len(faces) == 0:
            return None
        x, y, w, h   = max(faces, key=lambda r: r[2] * r[3])
        face_gray     = gray[y:y+h, x:x+w]
        eye_roi_h     = int(h * 0.5)
        eyes          = self.eye_cascade.detectMultiScale(
            face_gray[:eye_roi_h, :], 1.05, 5, minSize=(18, 18))
        valid_eyes = []
        for (ex, ey, ew, eh) in eyes:
            abs_x, abs_y = x + ex, y + ey
            if abs_y < y + h * 0.6 and ew >= 15 and eh >= 15:
                valid_eyes.append((abs_x, abs_y, ew, eh))
        return {'face': (x, y, w, h), 'eyes': valid_eyes, 'num_eyes': len(valid_eyes)}

    def align_face(self, image, features):
        if features is None or features['num_eyes'] == 0:
            return None, features
        eye_centers = [(ex + ew//2, ey + eh//2) for (ex, ey, ew, eh) in features['eyes']]
        if len(eye_centers) >= 2:
            eye_centers.sort(key=lambda c: c[0])
            left_eye, right_eye = eye_centers[0], eye_centers[1]
            dx    = right_eye[0] - left_eye[0]
            dy    = right_eye[1] - left_eye[1]
            angle = 90.0 if abs(dx) < 1e-5 else np.degrees(np.arctan2(dy, dx))
            dist_eyes     = np.sqrt(dx*dx + dy*dy)
            template_dist = self.dst_right_eye[0] - self.dst_left_eye[0]
            scale  = template_dist / dist_eyes if dist_eyes > 0 else 1.0
            center = ((left_eye[0] + right_eye[0]) / 2,
                      (left_eye[1] + right_eye[1]) / 2)
            M = cv2.getRotationMatrix2D(center, angle, scale)
            tmpl_cx = (self.dst_left_eye[0] + self.dst_right_eye[0]) / 2
            tmpl_cy = (self.dst_left_eye[1] + self.dst_right_eye[1]) / 2
            M[0, 2] += tmpl_cx - center[0]
            M[1, 2] += tmpl_cy - center[1]
        else:
            eye = eye_centers[0]
            face_x, face_y, face_w, face_h = features['face']
            is_left = eye[0] < face_x + face_w // 2
            target  = self.dst_left_eye if is_left else self.dst_right_eye
            scale   = 0.7
            M = np.float32([
                [scale, 0, target[0] - eye[0] * scale],
                [0, scale, target[1] - eye[1] * scale]
            ])
        aligned      = cv2.warpAffine(image, M, self.output_size,
                                      flags=cv2.INTER_LANCZOS4,
                                      borderMode=cv2.BORDER_REPLICATE)
        aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        #aligned_gray = cv2.equalizeHist(aligned_gray)
        return aligned_gray, features

    def save_aligned_face(self, aligned_face, image_index):
        if aligned_face is None:
            return None
        if image_index == 1: 
            self.temp_capture_buffer = []
        self.temp_capture_buffer.append(aligned_face.copy())
        return True

    def save_buffer_to_disk(self, user_name):
        """Salva todas as imagens do buffer com formato {nome}_{YYYYMMDD_HHMMSS_fff}.jpg"""
        if not self.temp_capture_buffer or not user_name:
            return 0
        sanitized = re.sub(r'[^\w\s-]', '_', user_name).strip() or "unknown_user"
        saved = 0
        for face in self.temp_capture_buffer:
            ts       = datetime.now().strftime("%Y%m%d_%H%M%S_") + f"{datetime.now().microsecond // 1000:03d}"
            filename = os.path.join(self.save_dir, f"{sanitized}_{ts}.jpg")
            cv2.imwrite(filename, face)
            self.total_saved += 1
            saved += 1
            time.sleep(0.001)
        self.temp_capture_buffer = []
        return saved

    def draw_detections(self, frame, detections):
        if detections is None:
            return frame
        x, y, w, h = detections['face']
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        for (ex, ey, ew, eh) in detections['eyes']:
            cv2.rectangle(frame, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 1)
        return frame

#══════════════════════════════════════════════════════════════════════════════
#MATPLOTLIB HELPERS
#══════════════════════════════════════════════════════════════════════════════
def setup_matplotlib_window():
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(16, 9))
    fig.patch.set_facecolor('#1c1c1c')
    try:
        fig.canvas.manager.set_window_title('Cadastro Facial')
    except Exception:
        pass
    for ax in axes:
        ax.set_facecolor('#1c1c1c')
        ax.axis('off')
    axes[0].set_title('Câmera  |  Feche a janela para sair', color='white', fontsize=9, pad=5)
    axes[1].set_title('Preview Alinhado', color='white', fontsize=9, pad=5)
    plt.tight_layout(pad=1.5)
    plt.show(block=False)
    #fig.canvas.manager.window.attributes('-fullscreen', True)  
    plt.pause(0.1)

    # ── Pré-cria artistas reutilizáveis (evita clear()+imshow() a cada frame) ──
    blank_main = np.zeros((480, 640, 3), dtype=np.uint8)
    blank_prev = np.zeros((128, 128),    dtype=np.uint8)
    im_main = axes[0].imshow(blank_main)
    im_prev = axes[1].imshow(blank_prev, cmap='gray', vmin=0, vmax=255)

    txt_status = axes[0].text(
        0.5, 0.97, '', transform=axes[0].transAxes,
        color='yellow', fontsize=13, fontweight='bold', ha='center', va='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.65), visible=False)
    txt_progress = axes[0].text(
        0.04, 0.93, '', transform=axes[0].transAxes,
        color='lime', fontsize=15, fontweight='bold', ha='left', va='top',
        bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.65), visible=False)
    txt_total = axes[0].text(
        0.99, 0.01, 'Total salvo: 0', transform=axes[0].transAxes,
        color='white', fontsize=9, ha='right', va='bottom',
        bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))
    txt_no_face = axes[1].text(
        0.5, 0.5, 'Sem rosto\ndetectado', transform=axes[1].transAxes,
        color='gray', fontsize=12, ha='center', va='center', visible=True)

    artists = dict(im_main=im_main, im_prev=im_prev,
                   txt_status=txt_status, txt_progress=txt_progress,
                   txt_total=txt_total, txt_no_face=txt_no_face)

    return fig, axes[0], axes[1], artists

def update_display(fig, ax_main, ax_preview, frame_rgb, artists,
                   aligned=None, status_text="", progress_text="", total_saved=0):
    # ── Downscale do frame para acelerar rendering (máx 640 px de largura) ──
    h, w = frame_rgb.shape[:2]
    if w > 640:
        frame_rgb = cv2.resize(frame_rgb, (640, int(h * 640 / w)),
                               interpolation=cv2.INTER_NEAREST)

    # ── Atualiza imagem principal via set_data (sem recriar artistas) ────────
    artists['im_main'].set_data(frame_rgb)
    artists['im_main'].set_extent([0, frame_rgb.shape[1], frame_rgb.shape[0], 0])

    # ── Textos: altera só o necessário ───────────────────────────────────────
    if status_text:
        artists['txt_status'].set_text(status_text)
        artists['txt_status'].set_visible(True)
    else:
        artists['txt_status'].set_visible(False)

    if progress_text:
        artists['txt_progress'].set_text(progress_text)
        artists['txt_progress'].set_visible(True)
    else:
        artists['txt_progress'].set_visible(False)

    artists['txt_total'].set_text(f"Total salvo: {total_saved}")

    # ── Preview alinhado ──────────────────────────────────────────────────────
    if aligned is not None:
        artists['im_prev'].set_data(aligned)
        artists['im_prev'].set_visible(True)
        artists['txt_no_face'].set_visible(False)
    else:
        artists['im_prev'].set_visible(False)
        artists['txt_no_face'].set_visible(True)

    # draw_idle() agenda o redesenho sem bloquear; flush_events() processa UI
    fig.canvas.draw_idle()
    fig.canvas.flush_events()

def collect_name_in_window(fig, ax_main, ax_preview, frame_rgb, aligned, total_saved, artists):
    """Captura o nome digitado diretamente na janela matplotlib."""
    typed     = []
    confirmed = [False]

    # ── Pré-cria textos fixos e dinâmicos para evitar clear() por tecla ──────
    # Mostra frame congelado como fundo
    h, w = frame_rgb.shape[:2]
    if w > 640:
        frame_rgb = cv2.resize(frame_rgb, (640, int(h * 640 / w)),
                               interpolation=cv2.INTER_NEAREST)
    artists['im_main'].set_data(frame_rgb)
    artists['im_main'].set_extent([0, frame_rgb.shape[1], frame_rgb.shape[0], 0])

    # Remove textos normais do update_display e adiciona os de captura de nome
    artists['txt_status'].set_visible(False)
    artists['txt_progress'].set_visible(False)

    _txt_hint1 = ax_main.text(0.5, 0.27,
        "Pessoa não encontrada no banco de dados.",
        transform=ax_main.transAxes,
        color='orange', fontsize=11, fontweight='bold', ha='center', va='center')
    _txt_hint2 = ax_main.text(0.5, 0.18,
        "Informe o nome do cadastro  [ enter para confirmar ]",
        transform=ax_main.transAxes,
        color="#ff0000", fontsize=10, fontweight='bold', ha='center', va='center')
    _txt_input = ax_main.text(0.5, 0.09, '|',
        transform=ax_main.transAxes,
        color='white', fontsize=12, fontweight='bold', ha='center', va='center',
        bbox=dict(boxstyle='round,pad=0.45', facecolor="#00000000", alpha=0.5,
                  edgecolor="#ffffff00", linewidth=1.8))

    if aligned is not None:
        artists['im_prev'].set_data(aligned)
        artists['im_prev'].set_visible(True)
        artists['txt_no_face'].set_visible(False)

    fig.canvas.draw_idle()
    fig.canvas.flush_events()

    def on_key(event):
        if event.key == 'enter':
            if typed:
                confirmed[0] = True
        elif event.key == 'backspace':
            if typed:
                typed.pop()
        elif event.key and len(event.key) == 1:
            typed.append(event.key)
        _txt_input.set_text(''.join(typed) + '|')
        fig.canvas.draw_idle()
        fig.canvas.flush_events()

    cid = fig.canvas.mpl_connect('key_press_event', on_key)
    while not confirmed[0]:
        plt.pause(0.05)
    fig.canvas.mpl_disconnect(cid)

    # Remove textos temporários de captura de nome
    _txt_hint1.remove()
    _txt_hint2.remove()
    _txt_input.remove()

    return ''.join(typed).strip()

#══════════════════════════════════════════════════════════════════════════════
#FUNÇÃO AUXILIAR: salva frame temporário e verifica com KNN
#══════════════════════════════════════════════════════════════════════════════
def verificar_com_buffer(buffer, verificacao_knn, threshold=0.6):
    if verificacao_knn is None or verificacao_knn.knn is None:
        # Dataset vazio: pessoa definitivamente não cadastrada
        return False, -1, float('inf')
    
    if len(buffer) < 3:
        # Buffer insuficiente, usa o que tem
        idx_lista = [len(buffer) // 2]
    else:
        # Seleciona 3 imagens distribuídas: início (~25%), meio (~50%), fim (~75%)
        idx_lista = [
            len(buffer) // 4,      # ~25% (5ª imagem de 20)
            len(buffer) // 2,      # ~50% (10ª imagem de 20)
            (len(buffer) * 3) // 4 # ~75% (15ª imagem de 20)
        ]
    
    resultados = []
    distancias = []
    pessoa_ids = []
    
    for idx in idx_lista:
        face_arr = buffer[idx]
        
        # Salva num arquivo temporário (PNG)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            tmp_path = tmp.name
        
        try:
            cv2.imwrite(tmp_path, face_arr)
            existe, pessoa_id, media = verificacao_knn.verificar(tmp_path, threshold=threshold)
            resultados.append(existe)
            distancias.append(media)
            pessoa_ids.append(pessoa_id)
            logger.info(f"  [KNN] Imagem {idx+1}/{len(buffer)}: existe={existe}, id={pessoa_id}, dist={media:.4f}")
        finally:
            os.remove(tmp_path)  # garante remoção mesmo em caso de erro
    
    # Votação majoritária: precisa de 2 ou mais "True" para considerar cadastrado
    votos_existe = sum(resultados)
    existe = votos_existe >= 2
    
    # ID da pessoa: usa o ID mais comum entre os que votaram "existe"
    if existe:
        ids_validos = [pessoa_ids[i] for i in range(len(resultados)) if resultados[i]]
        if ids_validos:
            pessoa_id = Counter(ids_validos).most_common(1)[0][0]
        else:
            pessoa_id = -1
    else:
        pessoa_id = -1
    
    # Distância média das 3 verificações
    media = np.mean(distancias) if distancias else float('inf')
    
    logger.info(f"  [KNN] Votação: {votos_existe}/3 imagens indicam cadastrado → {'✅ CADASTRADO' if existe else '❌ NÃO CADASTRADO'}")
    
    return existe, pessoa_id, media

#══════════════════════════════════════════════════════════════════════════════
#MAIN
#══════════════════════════════════════════════════════════════════════════════
def main():
    # ── Configurações ──────────────────────────────────────────────────────
    IMAGES_PER_CAPTURE    = 20
    CAPTURE_INTERVAL      = 1.0 / 20.0
    DETECTION_START_DELAY = 2.5
    TIMEOUT_NO_FACE       = 4.0
    VERIFICATION_THRESHOLD = 0.6
    DATASET_DIR = "imagens_cadastradas"   # pasta de cadastros (banco de dados)
    WEIGHTS_PATH = "weights/checkpoint_completo.pth.zip"

    # ── Dispositivo ────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"[Sistema] Dispositivo: {device}")

    # ── Carrega modelo ─────────────────────────────────────────────────────
    logger.info("[Sistema] Carregando modelo neural...")
    model = SqueezeNetRegressor().to(device)
    try:
        checkpoint = torch.load(WEIGHTS_PATH, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("[Sistema] Modelo carregado com sucesso.")
    except FileNotFoundError:
        logger.error(f"[ERRO] Arquivo de pesos não encontrado: {WEIGHTS_PATH}")
        return
    except KeyError:
        logger.error("[ERRO] Chave 'model_state_dict' não encontrada no checkpoint.")
        return
    model.eval()

    # ── Inicializa KNN (constrói a partir das imagens já cadastradas) ───────
    os.makedirs(DATASET_DIR, exist_ok=True)
    logger.info("[Sistema] Inicializando sistema KNN...")
    verificacao_knn = VerificacaoKNN(model, device, DATASET_DIR,
                                     images_per_person=IMAGES_PER_CAPTURE)

    # ── Alinhador facial ───────────────────────────────────────────────────
    aligner = FaceAlignerSimple(output_size=(128, 128), save_dir=DATASET_DIR)
    aligner.count_existing_images()

    logger.info("=" * 50)
    logger.info("  SISTEMA DE CADASTRO FACIAL")
    logger.info(f"  Banco de dados: {os.path.abspath(DATASET_DIR)}/")
    logger.info(f"  Feche a janela para encerrar")
    logger.info("=" * 50)

    # ── Webcam e janela ────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        logger.error("[ERRO] Não foi possível abrir a webcam.")
        return

    fig, ax_main, ax_preview, artists = setup_matplotlib_window()
    running = True

    def on_close(event):
        nonlocal running
        running = False

    fig.canvas.mpl_connect('close_event', on_close)

    # ── Estados da máquina de estados ──────────────────────────────────────
    WAITING_FACE = "WAITING_FACE"
    COUNTDOWN    = "COUNTDOWN"
    CAPTURING    = "CAPTURING"
    VERIFYING    = "VERIFYING"     # ← novo estado: aguarda resultado KNN
    INPUT_NAME   = "INPUT_NAME"
    MESSAGE      = "MESSAGE"       # ← exibe mensagem sem bloquear o loop

    state               = WAITING_FACE
    face_detected_time  = None
    last_face_seen_time = None
    images_in_cycle     = 0
    last_capture_time   = 0

    # Resultados da verificação (preenchidos em VERIFYING)
    verificacao_resultado = None  # (existe, pessoa_id, media)

    # Controle do estado MESSAGE
    message_text       = ""
    message_start_time = 0.0
    MESSAGE_DURATION   = 2.5      # segundos que a mensagem fica visível
    next_state_after_msg = WAITING_FACE

    # Cap de FPS: limita o redesenho a ~30 fps para não sobrecarregar a UI
    TARGET_FRAME_MS   = 1.0 / 30.0
    last_display_time = 0.0

    # ── Loop principal ─────────────────────────────────────────────────────
    while running:
        ret, frame  = cap.read()
        if not ret:
            break
        if not plt.fignum_exists(fig.number):
            break

        current_time = time.time()
        frame        = cv2.flip(frame, 1)

        features = aligner._detect_face_and_eyes(frame)
        aligned  = None

        if features is not None and features['num_eyes'] > 0:
            aligned, features = aligner.align_face(frame, features)
            if aligned is not None:
                if face_detected_time is None:
                    face_detected_time = current_time
                last_face_seen_time = current_time

        if features is not None:
            frame = aligner.draw_detections(frame, features)

        status_text   = " "
        progress_text = " "

        # ── WAITING_FACE ──────────────────────────────────────────────────
        if state == WAITING_FACE:
            status_text = "POSICIONE O ROSTO"
            if aligned is not None:
                elapsed = current_time - face_detected_time
                if elapsed >= DETECTION_START_DELAY:
                    images_in_cycle   = 0
                    last_capture_time = 0
                    state = CAPTURING
                else:
                    state = COUNTDOWN

        # ── COUNTDOWN ────────────────────────────────────────────────────
        elif state == COUNTDOWN:
            if aligned is None:
                face_detected_time = None
                state = WAITING_FACE
            else:
                elapsed   = current_time - face_detected_time
                remaining = DETECTION_START_DELAY - elapsed
                status_text  = f"INICIANDO EM {remaining:.1f}s"
                if elapsed >= DETECTION_START_DELAY:
                    images_in_cycle   = 0
                    last_capture_time = 0
                    state = CAPTURING

        # ── CAPTURING ────────────────────────────────────────────────────
        elif state == CAPTURING:
            if aligned is None:
                if last_face_seen_time:
                    no_face_time = current_time - last_face_seen_time
                    if no_face_time >= TIMEOUT_NO_FACE:
                        aligner.temp_capture_buffer = []
                        state = WAITING_FACE
                        face_detected_time  = None
                        last_face_seen_time = None
                        images_in_cycle     = 0
                    else:
                        status_text = "POSICIONE O ROSTO"
            else:
                progress_text = f"{images_in_cycle}/{IMAGES_PER_CAPTURE}"
                status_text   = "CAPTURANDO..."

                if (current_time - last_capture_time) >= CAPTURE_INTERVAL:
                    aligner.save_aligned_face(aligned, images_in_cycle + 1)
                    images_in_cycle  += 1
                    last_capture_time = current_time
 
                    if images_in_cycle >= IMAGES_PER_CAPTURE:
                        # 20 fotos capturadas → vai verificar
                        state = VERIFYING
                        verificacao_resultado = None

        # ── VERIFYING ────────────────────────────────────────────────────
        elif state == VERIFYING:
            status_text = "Verificando identidade..."

            if verificacao_resultado is None:
                # Roda a verificação KNN com o buffer atual
                existe, pessoa_id, media = verificar_com_buffer(
                    aligner.temp_capture_buffer,
                    verificacao_knn,
                    threshold=VERIFICATION_THRESHOLD
                )
                verificacao_resultado = (existe, pessoa_id, media)

                if existe:
                    # ✅ Pessoa já cadastrada → exibe mensagem sem travar o loop
                    logger.info(f"[KNN] ✅ Pessoa JÁ cadastrada (ID={pessoa_id}, dist={media:.4f}). Imagens descartadas.")
                    aligner.temp_capture_buffer = []
                    verificacao_resultado = None

                    message_text         = "Pessoa já cadastrada!"
                    message_start_time   = current_time
                    next_state_after_msg = WAITING_FACE
                    state = MESSAGE

                    face_detected_time  = None
                    last_face_seen_time = None
                    images_in_cycle     = 0
                else:
                    # ❌ Pessoa desconhecida → pede nome para cadastrar
                    logger.info(f"[KNN] ❌ Pessoa NÃO encontrada (dist={media:.4f}). Solicitando nome...")
                    state = INPUT_NAME

        # ── MESSAGE (não-bloqueante) ──────────────────────────────────────
        elif state == MESSAGE:
            status_text = message_text
            if current_time - message_start_time >= MESSAGE_DURATION:
                state = next_state_after_msg

        # ── INPUT_NAME ───────────────────────────────────────────────────
        elif state == INPUT_NAME:
            status_text = " "

            frame_rgb          = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            aligner.user_name  = collect_name_in_window(
                fig, ax_main, ax_preview, frame_rgb, aligned, aligner.total_saved, artists)

            if aligner.user_name:
                saved = aligner.save_buffer_to_disk(aligner.user_name)
                logger.info(f"[✓] {saved} imagens salvas para '{aligner.user_name}'.")

                # ─── Reconstrói o KNN com as novas imagens ───────────────
                logger.info("[KNN] Reconstruindo índice com novas imagens...")
                verificacao_knn.rebuild()

                # Exibe mensagem de sucesso sem bloquear
                message_text         = "Cadastro realizado com sucesso!"
                message_start_time   = current_time
                next_state_after_msg = WAITING_FACE
                state = MESSAGE
            else:
                # Nome vazio → descarta sem cadastrar
                logger.warning("[!] Nome não informado. Imagens descartadas.")
                aligner.temp_capture_buffer = []
                state = WAITING_FACE

            face_detected_time    = None
            last_face_seen_time   = None
            images_in_cycle       = 0
            verificacao_resultado = None
            aligner.user_name     = " "
            continue

        # ── Atualiza display com cap de FPS ───────────────────────────────
        if (current_time - last_display_time) >= TARGET_FRAME_MS:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            update_display(fig, ax_main, ax_preview, frame_rgb, artists,
                           aligned=aligned,
                           status_text=status_text, progress_text=progress_text,
                           total_saved=aligner.total_saved)
            last_display_time = current_time

    cap.release()
    try:
        plt.close(fig)
    except Exception:
        pass

    logger.info(f"Sistema finalizado. Total de imagens salvas: {aligner.total_saved}")

if __name__ == "__main__":
    main()