#OBS: caso o script dar erro execulte "xhost +local:" no terminal e tente novamente

import cv2
import numpy as np
import os
import time
import re
from datetime import datetime

import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt

os.environ.pop("QT_QPA_PLATFORM", None)


class FaceAlignerSimple:
    def __init__(self, output_size=(128, 128), save_dir="cadastro"):
        self.output_size = output_size
        self.save_dir = save_dir
        self.total_saved = 0
        os.makedirs(self.save_dir, exist_ok=True)
        self._init_cascades()
        self._init_template()

        self.temp_capture_buffer = []
        self.is_registered = False
        self.verification_done = False
        self.name_input_done = False
        self.user_name = ""

    def _init_cascades(self):
        self.face_cascade = cv2.CascadeClassifier(
            os.path.join("src/haarcascade_frontalface_default.xml"))
        self.eye_cascade = cv2.CascadeClassifier(
            os.path.join("src/haarcascade_eye.xml"))

        if self.face_cascade.empty():
            raise FileNotFoundError("Não foi possível carregar haarcascade_frontalface_default.xml")
        if self.eye_cascade.empty():
            raise FileNotFoundError("Não foi possível carregar haarcascade_eye.xml")

    def _init_template(self):
        w, h = self.output_size
        scale_x, scale_y = w / 128.0, h / 128.0
        self.dst_left_eye  = (int(40 * scale_x), int(46 * scale_y))
        self.dst_right_eye = (int(84 * scale_x), int(46 * scale_y))

    def count_existing_images(self):
        """Conta imagens já salvas no diretório (novo formato: nome_data.jpg)."""
        pattern = re.compile(r'^.+_\d{8}_\d{6}_\d{3}\.jpg$')
        images = [f for f in os.listdir(self.save_dir) if pattern.match(f)]
        self.total_saved = len(images)

    def _detect_face_and_eyes(self, image):
        gray  = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 5, minSize=(80, 80))

        if len(faces) == 0:
            return None

        x, y, w, h = max(faces, key=lambda r: r[2] * r[3])
        face_gray = gray[y:y+h, x:x+w]
        eye_roi_h = int(h * 0.6)
        eyes = self.eye_cascade.detectMultiScale(
            face_gray[:eye_roi_h, :], 1.1, 3, minSize=(15, 15))

        valid_eyes = []
        for (ex, ey, ew, eh) in eyes:
            abs_x, abs_y = x + ex, y + ey
            if abs_y < y + h * 0.65 and ew >= 12 and eh >= 12:
                valid_eyes.append((abs_x, abs_y, ew, eh))

        return {'face': (x, y, w, h), 'eyes': valid_eyes, 'num_eyes': len(valid_eyes)}

    def align_face(self, image, features):
        if features is None or features['num_eyes'] == 0:
            return None, features

        eye_centers = [(ex + ew//2, ey + eh//2) for (ex, ey, ew, eh) in features['eyes']]

        if len(eye_centers) >= 2:
            eye_centers.sort(key=lambda c: c[0])
            left_eye, right_eye = eye_centers[0], eye_centers[1]

            dx = right_eye[0] - left_eye[0]
            dy = right_eye[1] - left_eye[1]
            angle = 90.0 if abs(dx) < 1e-5 else np.degrees(np.arctan2(dy, dx))

            dist_eyes     = np.sqrt(dx*dx + dy*dy)
            template_dist = self.dst_right_eye[0] - self.dst_left_eye[0]
            scale = template_dist / dist_eyes if dist_eyes > 0 else 1.0

            center = ((left_eye[0] + right_eye[0]) / 2,
                      (left_eye[1] + right_eye[1]) / 2)
            M = cv2.getRotationMatrix2D(center, angle, scale)

            tmpl_cx = (self.dst_left_eye[0] + self.dst_right_eye[0]) / 2
            tmpl_cy = (self.dst_left_eye[1] + self.dst_right_eye[1]) / 2
            M[0, 2] += tmpl_cx - center[0]
            M[1, 2] += tmpl_cy - center[1]
        else:
            eye    = eye_centers[0]
            face_x, face_y, face_w, face_h = features['face']
            is_left = eye[0] < face_x + face_w // 2
            target  = self.dst_left_eye if is_left else self.dst_right_eye
            scale   = 0.7
            M = np.float32([
                [scale, 0, target[0] - eye[0] * scale],
                [0, scale, target[1] - eye[1] * scale]
            ])

        aligned = cv2.warpAffine(image, M, self.output_size,
                                 flags=cv2.INTER_LANCZOS4,
                                 borderMode=cv2.BORDER_REPLICATE)
        aligned_gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY)
        aligned_gray = cv2.equalizeHist(aligned_gray)
        return aligned_gray, features

    def save_aligned_face(self, aligned_face, image_index):
        """Armazena imagem no buffer temporário."""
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
            # Timestamp com milissegundos garante unicidade entre imagens do mesmo ciclo
            ts = datetime.now().strftime("%Y%m%d_%H%M%S_") + f"{datetime.now().microsecond // 1000:03d}"
            filename = os.path.join(self.save_dir, f"{sanitized}_{ts}.jpg")
            cv2.imwrite(filename, face)
            self.total_saved += 1
            saved += 1
            time.sleep(0.001)  # Garante timestamps distintos
        self.temp_capture_buffer = []
        return saved

    def check_if_person_is_registered(self):
        # TODO: Implementar reconhecimento facial
        return self.is_registered

    def draw_detections(self, frame, detections):
        if detections is None:
            return frame
        x, y, w, h = detections['face']
        cv2.rectangle(frame, (x, y), (x+w, y+h), (0, 255, 0), 2)
        for (ex, ey, ew, eh) in detections['eyes']:
            cv2.rectangle(frame, (ex, ey), (ex+ew, ey+eh), (255, 0, 0), 1)
        return frame


# ── Matplotlib helpers ─────────────────────────────────────────────────────

def setup_matplotlib_window():
    plt.ion()
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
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
    plt.pause(0.1)
    return fig, axes[0], axes[1]


def update_display(fig, ax_main, ax_preview, frame_rgb,
                   aligned=None, status_text="", progress_text="", total_saved=0):
    ax_main.clear()
    ax_main.imshow(frame_rgb)
    ax_main.axis('off')
    ax_main.set_title('Câmera  |  Feche a janela para sair', color='white', fontsize=9, pad=5)

    if status_text:
        ax_main.text(0.5, 0.97, status_text,
                     transform=ax_main.transAxes,
                     color='yellow', fontsize=13, fontweight='bold',
                     ha='center', va='top',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.65))

    if progress_text:
        ax_main.text(0.04, 0.93, progress_text,
                     transform=ax_main.transAxes,
                     color='lime', fontsize=15, fontweight='bold',
                     ha='left', va='top',
                     bbox=dict(boxstyle='round,pad=0.3', facecolor='black', alpha=0.65))

    ax_main.text(0.99, 0.01, f"Total salvo: {total_saved}",
                 transform=ax_main.transAxes,
                 color='white', fontsize=9, ha='right', va='bottom',
                 bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))

    ax_preview.clear()
    ax_preview.set_facecolor('#1c1c1c')
    ax_preview.axis('off')
    ax_preview.set_title('Preview Alinhado', color='white', fontsize=9, pad=5)

    if aligned is not None:
        ax_preview.imshow(aligned, cmap='gray', vmin=0, vmax=255)
    else:
        ax_preview.text(0.5, 0.5, 'Sem rosto\ndetectado',
                        transform=ax_preview.transAxes,
                        color='gray', fontsize=12, ha='center', va='center')

    fig.canvas.draw()
    fig.canvas.flush_events()


def collect_name_in_window(fig, ax_main, ax_preview, frame_rgb, aligned, total_saved):
    """
    Captura o nome digitado diretamente na janela matplotlib.
    Confirma com Enter, apaga com Backspace.
    """
    typed = []
    confirmed = [False]

    def on_key(event):
        if event.key == 'enter':
            if typed:
                confirmed[0] = True
        elif event.key == 'backspace':
            if typed:
                typed.pop()
        elif event.key and len(event.key) == 1:
            typed.append(event.key)
        _redraw()

    def _redraw():
        ax_main.clear()
        ax_main.imshow(frame_rgb)
        ax_main.axis('off')
        ax_main.set_title('Câmera  |  Feche a janela para sair', color='white', fontsize=9, pad=5)

        ax_main.text(0.5, 0.18,
                     "Informe o nome do cadastro  [ enter para confirmar ]",
                     transform=ax_main.transAxes,
                     color="#ff0000", fontsize=10, fontweight='bold',
                     ha='center', va='center')

        display_text = ''.join(typed) + '|'
        ax_main.text(0.5, 0.09,
                     display_text,
                     transform=ax_main.transAxes,
                     color='white', fontsize=12, fontweight='bold',
                     ha='center', va='center',
                     bbox=dict(boxstyle='round,pad=0.45', facecolor="#00000000", alpha=0.5,
                               edgecolor="#ffffff00", linewidth=1.8))

        ax_main.text(0.99, 0.01, f"Total salvo: {total_saved}",
                     transform=ax_main.transAxes,
                     color='white', fontsize=9, ha='right', va='bottom',
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='black', alpha=0.5))

        ax_preview.clear()
        ax_preview.set_facecolor('#1c1c1c')
        ax_preview.axis('off')
        ax_preview.set_title('Preview Alinhado', color='white', fontsize=9, pad=5)
        if aligned is not None:
            ax_preview.imshow(aligned, cmap='gray', vmin=0, vmax=255)

        fig.canvas.draw()
        fig.canvas.flush_events()

    _redraw()
    cid = fig.canvas.mpl_connect('key_press_event', on_key)
    while not confirmed[0]:
        plt.pause(0.05)
    fig.canvas.mpl_disconnect(cid)
    return ''.join(typed).strip()


# ── Main ───────────────────────────────────────────────────────────────────

def main():
    IMAGES_PER_CAPTURE    = 20
    CAPTURE_INTERVAL      = 1.0/20.0
    DETECTION_START_DELAY = 2.5
    TIMEOUT_NO_FACE       = 4.0

    aligner = FaceAlignerSimple(output_size=(128, 128), save_dir="cadastro")
    aligner.count_existing_images()

    print(f"\nSISTEMA DE CADASTRO FACIAL")
    print(f"Pasta: {os.path.abspath(aligner.save_dir)}/")
    print(f"Formato: {{nome}}_{{YYYYMMDD_HHMMSS_fff}}.jpg")
    print(f"Feche a janela para encerrar\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Erro ao abrir webcam")
        return

    fig, ax_main, ax_preview = setup_matplotlib_window()
    running = True

    def on_close(event):
        nonlocal running
        running = False

    fig.canvas.mpl_connect('close_event', on_close)

    WAITING_FACE = "WAITING_FACE"
    COUNTDOWN    = "COUNTDOWN"
    CAPTURING    = "CAPTURING"
    POST_CAPTURE = "POST_CAPTURE"
    INPUT_NAME   = "INPUT_NAME"

    state               = WAITING_FACE
    face_detected_time  = None
    last_face_seen_time = None
    images_in_cycle     = 0
    last_capture_time   = 0

    while running:
        ret, frame = cap.read()
        if not ret:
            break
        if not plt.fignum_exists(fig.number):
            break

        current_time = time.time()
        frame = cv2.flip(frame, 1)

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

        status_text   = ""
        progress_text = ""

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

        elif state == COUNTDOWN:
            if aligned is None:
                face_detected_time = None
                state = WAITING_FACE
            else:
                elapsed   = current_time - face_detected_time
                remaining = DETECTION_START_DELAY - elapsed
                status_text = f"INICIANDO EM {remaining:.1f}s"
                if elapsed >= DETECTION_START_DELAY:
                    images_in_cycle   = 0
                    last_capture_time = 0
                    state = CAPTURING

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
                        state = POST_CAPTURE
                        aligner.verification_done = False
                        aligner.name_input_done   = False
                        aligner.user_name         = ""

        elif state == POST_CAPTURE:
            if not aligner.verification_done:
                aligner.is_registered = aligner.check_if_person_is_registered()
                if aligner.is_registered:
                    aligner.temp_capture_buffer = []
                    state = WAITING_FACE
                    face_detected_time  = None
                    last_face_seen_time = None
                    images_in_cycle     = 0
                    aligner.verification_done = False
                else:
                    aligner.verification_done = True
                    state = INPUT_NAME

            status_text = "Verificando..."

        elif state == INPUT_NAME:
            status_text = ""

            if not aligner.name_input_done:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                aligner.user_name = collect_name_in_window(
                    fig, ax_main, ax_preview, frame_rgb, aligned, aligner.total_saved)
                aligner.name_input_done = True

                saved = aligner.save_buffer_to_disk(aligner.user_name)
                print(f"[✓] {saved} imagens salvas para '{aligner.user_name}'.")

                state = WAITING_FACE
                face_detected_time     = None
                last_face_seen_time    = None
                images_in_cycle        = 0
                aligner.verification_done = False
                aligner.name_input_done   = False
                aligner.user_name         = ""
                continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        update_display(fig, ax_main, ax_preview, frame_rgb, aligned,
                       status_text=status_text, progress_text=progress_text,
                       total_saved=aligner.total_saved)

    cap.release()
    try:
        plt.close(fig)
    except Exception:
        pass

    print(f"\nSistema finalizado. Total de imagens salvas: {aligner.total_saved}")


if __name__ == "__main__":
    main()