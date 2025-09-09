import streamlit as st
import numpy as np
from ultralytics import YOLO
import tempfile
import time
import os
from PIL import Image, ImageDraw, ImageFont
import io
import cv2
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.mime.image import MIMEImage
from datetime import datetime

# Configuração para evitar problemas de memory leak
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Configuração da página
st.set_page_config(
    page_title="EPI Detection - CCTV",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# CSS personalizado
st.markdown(
    """
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E88E5;
        text-align: center;
        margin-bottom: 1rem;
        padding: 1rem;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 15px;
        color: white;
    }
    .metric-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 15px;
        text-align: center;
        margin: 0.5rem;
        border-left: 4px solid #1E88E5;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .alert-box {
        background: linear-gradient(135deg, #ff6b6b 0%, #ee5a52 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        font-weight: bold;
    }
    .success-box {
        background: linear-gradient(135deg, #4ecdc4 0%, #44a08d 100%);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        margin: 1rem 0;
        font-weight: bold;
    }
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        font-weight: bold;
        width: 100%;
        margin-top: 1rem;
        transition: all 0.3s ease;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 8px rgba(0,0,0,0.2);
    }
    .sidebar .sidebar-content {
        background: linear-gradient(180deg, #f8f9fa 0%, #e9ecef 100%);
    }
</style>
""",
    unsafe_allow_html=True,
)


class EPIDetector:
    def __init__(self, model_path):
        try:
            self.model = YOLO(model_path)
            st.sidebar.success("✅ Modelo carregado com sucesso!")
        except Exception as e:
            st.sidebar.error(f"❌ Erro ao carregar modelo: {e}")
            self.model = None

        # Classes de EPI do seu modelo treinado (baseado no sh17.yaml)
        self.epi_classes = {
            8: "glasses",  # Óculos - classe 8
            9: "gloves",  # Luvas - classe 9
            10: "helmet",  # Capacete - classe 10
            15: "safety-suit",  # Macacão - classe 15
            16: "safety-vest",  # Colete - classe 16
        }

    def detect_epis(self, frame, confidence=0.5):
        """Detecta EPIs no frame com confiança ajustável"""
        if self.model is None:
            return None
        try:
            # Converte numpy array para PIL Image se necessário
            if isinstance(frame, np.ndarray):
                pil_image = Image.fromarray(frame)
            else:
                pil_image = frame

            results = self.model(pil_image, verbose=False, conf=confidence)
            return results[0] if results else None
        except Exception as e:
            st.error(f"Erro na detecção: {e}")
            return None


def calculate_iou(boxA, boxB):
    # determine the (x, y)-coordinates of the intersection rectangle
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    # compute the area of intersection rectangle
    interArea = max(0, xB - xA) * max(0, yB - yA)

    # compute the area of both the prediction and ground-truth rectangles
    boxAArea = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    boxBArea = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])

    # compute the intersection over union by taking the intersection
    # area and dividing it by the sum of prediction + ground-truth
    # areas - the interesection area
    iou = interArea / float(boxAArea + boxBArea - interArea)

    return iou


def draw_detections_pil(pil_image, results, required_epis, confidence):
    """Desenha detecções usando PIL em vez de OpenCV"""
    if results is None or results.boxes is None:
        return pil_image, [], [], []

    draw_image = pil_image.copy()
    draw = ImageDraw.Draw(draw_image)

    boxes = results.boxes.xyxy.cpu().numpy()
    confs = results.boxes.conf.cpu().numpy()
    clss = results.boxes.cls.cpu().numpy()

    # Filtrar por confiança
    valid_indices = confs >= confidence
    boxes, confs, clss = boxes[valid_indices], confs[valid_indices], clss[valid_indices]

    people_boxes = [box for i, box in enumerate(boxes) if clss[i] == 0]
    epi_boxes = {cls: [] for cls in EPI_CLASSES.keys()}
    for i, box in enumerate(boxes):
        if clss[i] in EPI_CLASSES:
            epi_boxes[clss[i]].append(box)

    all_detected_epis = set()
    people_without_epi_count = 0
    all_missing_epis_on_people = set()

    # Desenhar EPIs primeiro
    for cls_id, epi_list in epi_boxes.items():
        epi_name = EPI_CLASSES[cls_id]
        all_detected_epis.add(epi_name)
        for box in epi_list:
            x1, y1, x2, y2 = map(int, box)
            draw.rectangle([x1, y1, x2, y2], outline="green", width=3)
            draw.text((x1, y1 - 15), f"{epi_name}", fill="green")

    # Processar pessoas
    for person_box in people_boxes:
        person_x1, person_y1, person_x2, person_y2 = map(int, person_box)
        worn_epis = set()

        # Verificar quais EPIs estão na pessoa
        for cls_id, epi_list in epi_boxes.items():
            for epi_box in epi_list:
                if calculate_iou(person_box, epi_box) > 0.1:  # Limiar de IoU
                    worn_epis.add(EPI_CLASSES[cls_id])

        missing_epis_for_person = set(required_epis) - worn_epis

        # Se a pessoa está usando algum EPI obrigatório, mas não todos
        if worn_epis and missing_epis_for_person:
            color = "blue"  # Cor neutra para conformidade parcial
            label = "PESSOA"
        # Se a pessoa está com todos os EPIs obrigatórios
        elif not missing_epis_for_person:
            color = "blue"
            label = "PESSOA COM EPI"
        # Se a pessoa não está usando nenhum EPI obrigatório
        else:
            color = "red"
            label = f"FALTANDO: {', '.join(missing_epis_for_person)}"
            people_without_epi_count += 1
            all_missing_epis_on_people.update(missing_epis_for_person)

        draw.rectangle(
            [person_x1, person_y1, person_x2, person_y2], outline=color, width=3
        )
        draw.text((person_x1, person_y1 - 15), label, fill=color)

    final_missing_epis = set(required_epis) - all_detected_epis

    return (
        draw_image,
        list(all_detected_epis),
        list(final_missing_epis),
        people_without_epi_count,
        list(all_missing_epis_on_people),
    )


@st.cache_resource
def load_model():
    """Carrega o modelo com fallback"""
    model_paths = [
        "models/best.pt",
        "runs/detect/epi_correction_training/weights/best.pt",
        "best.pt",
        "yolov8n.pt",  # Fallback
    ]

    for path in model_paths:
        if os.path.exists(path):
            try:
                detector = EPIDetector(path)
                if detector.model is not None:
                    return detector
            except:
                continue
    return EPIDetector("yolov8n.pt")


# Constantes globais
EPI_CLASSES = {
    8: "glasses",
    9: "gloves",
    10: "helmet",
    15: "safety-suit",
    16: "safety-vest",
}


def process_video(video_path, detector, required_epis, confidence):
    """Processa vídeo com detecção de EPI usando apenas PIL"""
    try:
        # Tenta abrir o vídeo com PIL (para frames individuais)
        # Para processamento de vídeo completo, precisaríamos de uma abordagem diferente
        # Vamos processar apenas o primeiro frame como demonstração
        pil_image = Image.open(video_path)

        # Processar frame
        results = detector.detect_epis(pil_image, confidence)
        processed_image, detected_epis, missing_epis, people_without_epi = (
            draw_detections_pil(pil_image, results, required_epis, confidence)
        )

        # Exibir resultados
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("📸 Imagem Original")
            st.image(pil_image, use_column_width=True)

        with col2:
            st.subheader("🎯 Imagem Processada")
            st.image(processed_image, use_column_width=True)

        # Estatísticas
        st.subheader("📊 Estatísticas de Detecção")
        col3, col4, col5 = st.columns(3)

        with col3:
            st.metric("EPIs Detectados", len(detected_epis))
            if detected_epis:
                st.write("✅ " + ", ".join(detected_epis))

        with col4:
            st.metric("EPIs Faltantes", len(missing_epis))
            if missing_epis:
                st.write("❌ " + ", ".join(missing_epis))

        with col5:
            st.metric("Pessoas sem EPI", people_without_epi)

        # Alertas
        if missing_epis:
            st.error(
                f"🚨 ALERTA: {len(missing_epis)} EPI(s) obrigatório(s) não detectado(s)!"
            )
        else:
            st.success("✅ Todos os EPIs obrigatórios foram detectados!")

    except Exception as e:
        st.error(f"❌ Erro ao processar a imagem: {e}")


def main():
    # Header
    st.markdown(
        '<h1 class="main-header">🛡️ SISTEMA DE DETECÇÃO DE EPI</h1>',
        unsafe_allow_html=True,
    )

    # Sidebar
    with st.sidebar:
        st.header("⚙️ CONFIGURAÇÕES")

        # Seleção de EPIs obrigatórios
        st.subheader("🎯 EPIs Obrigatórios")
        required_epis = st.multiselect(
            "Selecione os EPIs obrigatórios:",
            ["helmet", "gloves", "safety-vest", "safety-suit", "glasses"],
            default=["helmet", "gloves"],
        )

        # Configurações de confiança
        st.subheader("🔧 Configurações de Detecção")
        confidence = st.slider("Confiança mínima:", 0.1, 0.9, 0.5, 0.05)

        # Seleção de fonte
        st.subheader("📷 Fonte de Imagem")
        image_source = st.radio(
            "Selecione a fonte:", ["Upload de imagem", "Webcam", "Exemplo"], index=0
        )

        # Informações do sistema
        st.subheader("ℹ️ Informações")
        st.info(
            """
        **Classes detectáveis:**
        - 👷 Capacete (helmet)
        - 🧤 Luvas (gloves)
        - 🦺 Colete (safety-vest) 
        - 🛡️ Macacão (safety-suit)
        - 👓 Óculos (glasses)
        """
        )

        st.subheader("📧 Teste de E-mail")
        if st.button("Enviar E-mail de Teste"):
            if (
                "latest_image" in st.session_state
                and st.session_state.latest_image is not None
            ):
                image_to_send = st.session_state.latest_image
                body = "Teste de envio de imagem a partir da fonte atual."
            else:
                # Fallback para uma imagem de teste simples se nenhuma imagem foi processada
                image_to_send = Image.new("RGB", (200, 50), color="white")
                draw = ImageDraw.Draw(image_to_send)
                draw.text((10, 10), "Nenhuma imagem processada.", fill="black")
                body = "Nenhuma imagem foi processada ainda. Este é um e-mail de teste com uma imagem de fallback."

            subject = "E-mail de Teste do Sistema de Detecção de EPI"
            send_email_alert(image_to_send, subject, body)

    # Carregar modelo
    detector = load_model()

    if "latest_image" not in st.session_state:
        st.session_state.latest_image = None

    # Main content
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header("🖼️ PROCESSAMENTO")
        if image_source == "Upload de imagem":
            uploaded_file = st.file_uploader(
                "📤 Faça upload de uma imagem",
                type=["jpg", "jpeg", "png", "bmp"],
                help="Formatos suportados: JPG, JPEG, PNG, BMP",
            )
            if uploaded_file is not None:
                try:
                    pil_image = Image.open(uploaded_file)
                    if st.button(
                        "🎯 PROCESSAR IMAGEM", type="primary", use_container_width=True
                    ):
                        results = detector.detect_epis(pil_image, confidence)
                        (
                            processed_image,
                            detected_epis,
                            missing_epis,
                            people_without_epi,
                            _,
                        ) = draw_detections_pil(
                            pil_image, results, required_epis, confidence
                        )
                        st.subheader("🎯 Imagem Processada")
                        st.image(processed_image, use_column_width=True)
                        st.session_state.latest_image = processed_image
                except Exception as e:
                    st.error(f"❌ Erro ao processar a imagem: {e}")

        elif image_source == "Webcam":
            process_webcam(detector, required_epis, confidence)

        elif image_source == "Exemplo":
            st.info(
                "📝 Modo de exemplo ativado. Use upload de imagem para processar suas próprias imagens."
            )

    with col2:
        st.header("📊 ESTATÍSTICAS")
        metric_col1, metric_col2 = st.columns(2)
        with metric_col1:
            st.markdown(
                f"""
            <div class="metric-card">
                <h3>⚡ Performance</h3>
                <p>Modelo: YOLOv8</p>
                <p>Confiança: {confidence}</p>
            </div>
            """,
                unsafe_allow_html=True,
            )
        with metric_col2:
            st.markdown(
                """
            <div class="metric-card">
                <h3>🎯 Detecção</h3>
                <p>EPIs: 5 classes</p>
                <p>Pessoas: 1 classe</p>
            </div>
            """,
                unsafe_allow_html=True,
            )

        st.subheader("🎨 LEGENDA")
        st.markdown(
            """
        - <span style='color: green; font-weight: bold'>🟢 VERDE</span>: EPI detectado
        - <span style='color: red; font-weight: bold'>🔴 VERMELHO</span>: EPI faltante
        - <span style='color: blue; font-weight: bold'>🔵 AZUL</span>: Pessoa com EPI
        """,
            unsafe_allow_html=True,
        )

        st.subheader("📈 STATUS")
        if detector.model is not None:
            st.success("✅ Sistema carregado e pronto")
        else:
            st.error("❌ Erro ao carregar modelo")


def process_webcam(detector, required_epis, confidence):
    st.header("🔴 WEBCAM AO VIVO")
    st.write("Pressione 'Iniciar' para começar a detecção e 'Parar' para terminar.")

    # Gerenciamento de estado da webcam
    if "cap" not in st.session_state:
        st.session_state.cap = None

    col1, col2 = st.columns(2)
    start_pressed = col1.button("Iniciar", key="start_webcam")
    stop_pressed = col2.button("Parar", key="stop_webcam")

    if start_pressed:
        if st.session_state.cap is None:
            st.session_state.cap = cv2.VideoCapture(0)
            if not st.session_state.cap.isOpened():
                st.error(
                    "Erro ao abrir a webcam. Verifique se está conectada e não está em uso por outro app."
                )
                st.session_state.cap = None

    if stop_pressed:
        if st.session_state.cap is not None:
            st.session_state.cap.release()
            st.session_state.cap = None

    FRAME_WINDOW = st.image([])

    FRAME_WINDOW = st.image([])

    if st.session_state.cap is not None:
        ret, frame = st.session_state.cap.read()
        if ret:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

            results = detector.detect_epis(pil_image, confidence)
            processed_image, _, _, people_without_epi, missing_on_person = (
                draw_detections_pil(pil_image, results, required_epis, confidence)
            )
            FRAME_WINDOW.image(processed_image)
            st.session_state.latest_image = processed_image

            # Lógica de alerta por e-mail com cooldown
            if "last_alert_time" not in st.session_state:
                st.session_state.last_alert_time = 0

            if people_without_epi > 0:
                current_time = time.time()
                if (
                    current_time - st.session_state.last_alert_time > 30
                ):  # Cooldown de 30 segundos
                    subject = "Alerta de Segurança: Pessoa sem EPI Detectada"
                    body = "Uma pessoa foi detectada sem o EPI obrigatório. Veja a imagem em anexo."
                    send_email_alert(processed_image, subject, body, missing_on_person)
                    st.session_state.last_alert_time = current_time
        else:
            st.error(
                "Não foi possível ler o frame da webcam. A conexão pode ter sido perdida."
            )
            st.session_state.cap.release()
            st.session_state.cap = None
    else:
        st.info("Webcam parada. Clique em 'Iniciar' para começar.")

    # Forçar o rerun para criar um loop de vídeo
    if st.session_state.get("cap") is not None:
        time.sleep(0.01)  # Pequeno delay para não sobrecarregar
        st.rerun()


def send_email_alert(image_pil, subject, body, missing_epis=None):
    try:
        creds = st.secrets["email_credentials"]
        sender_email = creds["sender_email"]
        sender_password = creds["sender_password"]
        receiver_email = creds["receiver_email"]
        smtp_server = creds["smtp_server"]
        smtp_port = creds["smtp_port"]

        msg = MIMEMultipart()
        msg["Subject"] = subject
        msg["From"] = sender_email
        msg["To"] = receiver_email

        now = datetime.now().strftime("%d/%m/%Y %H:%M:%S")
        full_body = f"Data e Hora do Alerta: {now}\n\n"

        if missing_epis:
            full_body += (
                "Equipamentos Faltantes:\n- " + "\n- ".join(missing_epis) + "\n\n"
            )

        full_body += body
        text = MIMEText(full_body)
        msg.attach(text)

        # Anexar imagem
        buffer = io.BytesIO()
        image_pil.save(buffer, format="JPEG")
        image_data = buffer.getvalue()
        image = MIMEImage(image_data, name="alerta_epi.jpg")
        msg.attach(image)

        # Enviar email
        with smtplib.SMTP(smtp_server, smtp_port) as server:
            server.starttls()
            server.login(sender_email, sender_password)
            server.send_message(msg)
        st.toast("📧 Alerta de e-mail enviado com sucesso!")

    except Exception as e:
        st.error(
            f"Erro ao enviar e-mail: {e}. Verifique suas configurações em secrets.toml"
        )


if __name__ == "__main__":
    main()
