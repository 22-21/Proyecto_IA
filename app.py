import os
import io
from typing import Dict

import numpy as np
import streamlit as st
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
import base64

from src.config import MODEL_DIR, MODEL_FILENAME, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH

MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)

CLASS_DISPLAY = {
    "cardboard": "Cartón",
    "glass": "Vidrio",
    "metal": "Metal",
    "paper": "Papel",
    "plastic": "Plástico",
    "trash": "Basura común",
}

CONTAINER_INFO: Dict[str, Dict[str, object]] = {
    "cardboard": {
        "title": "Contenedor azul (papel y cartón)",
        "color": "#2b6cb0",
        "description": "Deposita papel y cartón limpios y secos.",
        "items": [
            "Dobla las cajas para ahorrar espacio.",
            "Evita papel plastificado o muy sucio.",
        ],
    },
    "glass": {
        "title": "Contenedor verde (vidrio)",
        "color": "#1f7a45",
        "description": "Botellas y frascos de vidrio vacíos y sin tapa.",
        "items": [
            "Retira tapas y enjuaga rápidamente.",
            "No deposites cerámica o espejos.",
        ],
    },
    "metal": {
        "title": "Contenedor amarillo (envases metálicos)",
        "color": "#d97706",
        "description": "Latas y envases metálicos limpios.",
        "items": [
            "Aplasta latas para reducir volumen.",
            "No mezcles con pilas o electrónicos.",
        ],
    },
    "paper": {
        "title": "Contenedor azul (papel y cartón)",
        "color": "#2b6cb0",
        "description": "Papeles, sobres y cuadernos sin grapas pesadas.",
        "items": [
            "Evita papel húmedo o con comida.",
            "Quita clips o grapas grandes si es posible.",
        ],
    },
    "plastic": {
        "title": "Contenedor amarillo (plásticos)",
        "color": "#d97706",
        "description": "Envases plásticos, botellas y tapas.",
        "items": [
            "Lávalos y sécalos para evitar olores.",
            "Aplasta botellas para ahorrar espacio.",
        ],
    },
    "trash": {
        "title": "Contenedor gris (no reciclable)",
        "color": "#4b5563",
        "description": "Residuos mezclados o que no se pueden reciclar.",
        "items": [
            "Sella la bolsa para evitar derrames.",
            "Consulta normativa local para residuos especiales.",
        ],
    },
}

RECYCLING_TIPS = {
    "cardboard": "Retira cinta y grapas grandes; dobla las cajas antes de desecharlas.",
    "glass": "Enjuaga los envases y retira tapas; no mezcles vidrio con cerámica.",
    "metal": "Enjuaga latas y aplástalas si es posible para reducir volumen.",
    "paper": "Evita papel húmedo o muy grasoso; retira plásticos o cintas.",
    "plastic": "Separa tapas y etiquetas; enjuaga rápido para evitar olores.",
    "trash": "Si no es reciclable, depósitalo en basura común bien sellada.",
}

CUSTOM_CSS = """
<style>
:root {
  --green: #2fb26b;
  --dark-green: #1a7c4d;
  --yellow: #f4d35e;
  --blue: #2563eb;
  --gray: #4b5563;
  --light: #f9fafb;
  --card: rgba(255,255,255,0.98);
  --shadow: 0 14px 44px rgba(15,23,42,0.12);
}
[data-testid=\"stAppViewContainer\"] {
  background: radial-gradient(circle at 18% 20%, #e8f8ee 0, #e8f8ee 28%, #f5f9ff 60%, #eef2ff 100%);
  color: #0f172a;
  animation: fadeIn 0.8s ease-in;
}
.stApp header {background: transparent;}
h1, h2, h3, h4 {color: #0f172a;}
.hero {padding: 0.5rem 0 1rem 0;}
.hero-pill {display: inline-flex; align-items: center; gap: 0.5rem; padding: 0.45rem 1rem; background: #dff6e9; color: var(--dark-green); border-radius: 999px; font-weight: 800; border: 1px solid #c3ead7; box-shadow: 0 10px 30px rgba(31,122,69,0.08);}
.hero-tags {display: flex; flex-wrap: wrap; gap: 0.5rem; margin: 1rem 0 0.4rem 0;}
.hero-tag {background: #e7f6ed; color: var(--dark-green); padding: 0.3rem 0.85rem; border-radius: 999px; font-weight: 700; font-size: 0.95rem; border: 1px solid #c4e7d3; box-shadow: 0 8px 20px rgba(31,122,69,0.06);}
.card {background: var(--card); border: 1px solid #e2e8f0; border-radius: 22px; padding: 1.4rem 1.5rem; box-shadow: var(--shadow); backdrop-filter: blur(2px);}
.upload-card {margin-top: 0.3rem;}
.prob-container {margin-top: 0.4rem;}
.prob-row {display: flex; align-items: center; gap: 0.6rem; margin-bottom: 0.55rem;}
.prob-label {width: 120px; font-weight: 600; color: #0f172a;}
.prob-bar {flex: 1; background: #e2e8f0; border-radius: 999px; height: 10px; overflow: hidden;}
.prob-fill {display: block; height: 100%; background: linear-gradient(90deg, var(--dark-green), var(--green)); border-radius: 999px;}
.prob-value {width: 68px; text-align: right; font-variant-numeric: tabular-nums; color: #0f172a;}
.result-chip {display: inline-flex; align-items: center; gap: 0.35rem; padding: 0.38rem 0.9rem; background: #e7f6ed; color: var(--dark-green); border-radius: 999px; font-weight: 700; border: 1px solid #c4e7d3;}
.result-title {margin: 0.6rem 0 0.2rem 0;}
.subtext {color: #475569; margin-top: 0.2rem;}
.badge {display: inline-block; padding: 0.35rem 0.75rem; border-radius: 12px; background: #eef2ff; color: #1d4ed8; font-weight: 600; font-size: 0.9rem;}
ul {margin: 0.4rem 0 0.6rem 1.2rem;}
.btn-secondary {display: inline-block; padding: 0.55rem 0.95rem; border-radius: 12px; border: 1px solid #cbd5e1; text-decoration: none; color: #0f172a; font-weight: 600;}
.upload-card {padding: 1.1rem 1.2rem !important;}
.upload-wrapper [data-testid="stFileUploader"] {width: 100%;}
.upload-wrapper [data-testid="stFileUploader"] section {padding: 0; border: none; background: transparent;}
.upload-wrapper [data-testid="stFileUploader"] section div {padding: 0;}
.upload-wrapper [data-testid="stFileUploaderDropzone"] {border: 2px dashed #cbd5e1 !important; background: #f8fafc !important; padding: 1rem 1.1rem !important; border-radius: 16px;}
.upload-wrapper [data-testid="stFileUploaderDropzone"] > div {flex-direction: row; gap: 0.75rem; align-items: center;}
.upload-wrapper [data-testid="stFileUploaderDropzone"] svg {display: none;}
.upload-wrapper [data-testid="stFileUploaderDropzone"] button {color: #0f172a; font-weight: 700;}
.upload-wrapper [data-testid="stFileUploaderDropzone"] p {margin: 0; color: #475569;}
.upload-wrapper .upload-copy {display: flex; align-items: center; gap: 0.75rem;}
.upload-wrapper .upload-icon {width: 48px; height: 48px; border-radius: 14px; background: #e6f5ec; display: grid; place-items: center; font-size: 26px; color: var(--dark-green);}
.upload-wrapper .upload-text h4 {margin: 0 0 0.1rem 0;}
.upload-wrapper .upload-text p {margin: 0; color: #475569;}
.fade-up {animation: fadeUp 0.7s ease both;}
.float {animation: float 5s ease-in-out infinite;}
.glow {box-shadow: 0 0 0 0 rgba(47,178,107,0.35); animation: pulse 3s infinite;}
@keyframes fadeUp {from {opacity: 0; transform: translateY(12px);} to {opacity:1; transform: translateY(0);}}
@keyframes fadeIn {from {opacity: 0;} to {opacity: 1;}}
@keyframes float {0% {transform: translateY(0);}50%{transform: translateY(-4px);}100%{transform: translateY(0);}}
@keyframes pulse {0% {box-shadow: 0 0 0 0 rgba(47,178,107,0.28);} 70% {box-shadow: 0 0 0 16px rgba(47,178,107,0);} 100% {box-shadow: 0 0 0 0 rgba(47,178,107,0);} }
</style>
"""


def load_model():
    """Carga el modelo entrenado desde models/."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {MODEL_PATH}. "
            "Primero ejecuta: python -m src.train"
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    return model

load_model = st.cache_resource(load_model)


def preprocess_image_for_model(image: Image.Image) -> np.ndarray:
    """Convierte una imagen PIL a un tensor listo para el modelo."""
    image = image.convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = np.array(image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)
    img_array = preprocess_input(img_array)
    return img_array


def image_to_base64(image: Image.Image) -> str:
    """Codifica una imagen PIL a base64 para incrustarla en HTML."""
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("utf-8")
    return encoded


def get_recycling_instruction(class_name: str) -> str:
    return RECYCLING_TIPS.get(
        class_name,
        "Limpia y separa el residuo antes de desecharlo en el contenedor adecuado.",
    )


def get_container_details(class_name: str) -> Dict[str, object]:
    return CONTAINER_INFO.get(
        class_name,
        {
            "title": "Contenedor recomendado",
            "color": "#0f172a",
            "description": "Separa, limpia y revisa el contenedor local adecuado.",
            "items": ["Consulta la normativa local si tienes dudas."],
        },
    )


def render_probability_bars(probs: np.ndarray):
    rows = []
    for i, cls in enumerate(CLASS_NAMES):
        rows.append((CLASS_DISPLAY.get(cls, cls), float(probs[i])))
    rows.sort(key=lambda x: x[1], reverse=True)

    html_rows = []
    for name, val in rows:
        html_rows.append(
            f"""
<div class=\"prob-row\">
  <div class=\"prob-label\">{name}</div>
  <div class=\"prob-bar\"><span class=\"prob-fill\" style=\"width:{val*100:.1f}%\"></span></div>
  <div class=\"prob-value\">{val*100:.1f}%</div>
</div>
"""
        )

    st.markdown('<div class="prob-container">' + "".join(html_rows) + "</div>", unsafe_allow_html=True)


def main():
    st.set_page_config(
        page_title="Clasificador de Basura con IA",
        page_icon="♻️",
        layout="wide",
    )

    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

    st.markdown(
        """
<div class="hero fade-up">
  <div class="hero-pill glow">♻️ IA para reciclar mejor</div>
  <h1 style="margin-top:0.35rem;">Clasificador de Basura con IA</h1>
  <p>Sube una imagen de un residuo (plástico, vidrio, papel, metal, cartón o basura común) y el modelo lo clasificará automáticamente.</p>
  <div class="hero-tags">
    <span class="hero-tag float">Plástico</span>
    <span class="hero-tag float">Vidrio</span>
    <span class="hero-tag float">Papel</span>
    <span class="hero-tag float">Metal</span>
    <span class="hero-tag float">Cartón</span>
    <span class="hero-tag float">Basura común</span>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    try:
        model = load_model()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    col1, col2 = st.columns([1.05, 0.95], gap="large")

    with col1:
        st.markdown(
            """
<div class="card fade-up">
  <div class="result-chip">Cómo funciona</div>
  <h3 class="result-title">Sube, analiza y recibe la recomendación</h3>
  <ul>
    <li>Carga una foto del residuo en formato JPG o PNG.</li>
    <li>El modelo MobileNetV2 extrae las características.</li>
    <li>Te mostramos la clase, la confianza y el contenedor recomendado.</li>
  </ul>
  <p class="subtext">Consejo: usa fotos claras y en buena luz para mejores predicciones.</p>
</div>
""",
            unsafe_allow_html=True,
        )

    with col2:
        with st.container():
            st.markdown(
                """
<div class="card upload-card fade-up upload-wrapper">
  <div class="result-chip">Carga tu residuo</div>
  <h3 class="result-title">Sube o arrastra la imagen</h3>
  <p class="subtext">Formatos: JPG o PNG · Máx 200MB</p>
""",
                unsafe_allow_html=True,
            )
            uploaded_file = st.file_uploader(
                "Haz clic o arrastra aquí",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                help="Haz clic en cualquier parte del recuadro o arrastra tu imagen.",
                key="uploader_main",
            )
            st.markdown("</div>", unsafe_allow_html=True)

    if uploaded_file is not None:
        bytes_data = uploaded_file.read()
        image = Image.open(io.BytesIO(bytes_data))

        with st.container():
            st.markdown(
                """
<div class="card fade-up" style="max-width: 540px; margin: 0 auto;">
  <div class="result-chip">Imagen seleccionada</div>
  <p class="subtext">Confirma que se ve bien antes de clasificar.</p>
  <div style="margin-top: 0.6rem; text-align: center;">
    <img src="data:image/png;base64,{preview}" style="max-width: 100%; border-radius: 14px; box-shadow: 0 10px 30px rgba(15,23,42,0.08);" />
  </div>
</div>
""".format(preview=image_to_base64(image)),
                unsafe_allow_html=True,
            )

        if st.button("Clasificar residuo", use_container_width=True, type="primary"):
            with st.spinner("Clasificando..."):
                img_array = preprocess_image_for_model(image)
                preds = model.predict(img_array)
                probs = tf.nn.softmax(preds[0]).numpy()

                pred_idx = int(np.argmax(probs))
                pred_class = CLASS_NAMES[pred_idx]
                confidence = float(np.max(probs))

            st.success("Análisis completado")

            container = get_container_details(pred_class)
            instruction = get_recycling_instruction(pred_class)
            display_name = CLASS_DISPLAY.get(pred_class, pred_class)

            res_col, tips_col = st.columns(2, gap="large")

            with res_col:
                st.markdown(
                    f"""
<div class=\"card\">
  <div class=\"result-chip\">Resultado</div>
  <h3 class=\"result-title\">{display_name}</h3>
  <p class=\"subtext\">Confianza: {confidence*100:.1f}%</p>
  <p class=\"subtext\">Modelo: MobileNetV2 · Imagen {IMG_WIDTH}x{IMG_HEIGHT}</p>
</div>
""",
                    unsafe_allow_html=True,
                )
                st.markdown("#### Probabilidades por clase")
                render_probability_bars(probs)

            with tips_col:
                items_html = "".join(f"<li>{item}</li>" for item in container.get("items", []))
                st.markdown(
                    f"""
<div class=\"card\">
  <div class=\"result-chip\" style=\"background: {container['color']}1a; color: {container['color']}; border-color: {container['color']};\">Contenedor recomendado</div>
  <h4 class=\"result-title\">{container['title']}</h4>
  <p class=\"subtext\">{container['description']}</p>
  <div class=\"badge\">Instrucciones</div>
  <p class=\"subtext\">{instruction}</p>
  <ul>{items_html}</ul>
</div>
""",
                    unsafe_allow_html=True,
                )

    st.markdown(
        """
<div class="card fade-up" style="margin-top: 1rem;">
  <div class="result-chip">Tips de reciclaje</div>
  <p class="subtext">Limpia, seca y separa tus residuos. Consulta la normativa local para residuos especiales como pilas, electrónicos o aceites.</p>
</div>
""",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
