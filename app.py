import os
import io

import streamlit as st
import numpy as np
from PIL import Image
import tensorflow as tf
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

from src.config import MODEL_DIR, MODEL_FILENAME, CLASS_NAMES, IMG_HEIGHT, IMG_WIDTH

MODEL_PATH = os.path.join(MODEL_DIR, MODEL_FILENAME)


@st.cache_resource
def load_model():
    """
    Carga el modelo entrenado desde models/.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"No se encontró el modelo entrenado en {MODEL_PATH}. "
            "Primero ejecuta: python -m src.train"
        )
    model = tf.keras.models.load_model(MODEL_PATH)
    return model


def preprocess_image_for_model(image: Image.Image) -> np.ndarray:
    """
    Convierte una imagen PIL a un tensor listo para pasar al modelo.
    """
    image = image.convert("RGB")
    image = image.resize((IMG_WIDTH, IMG_HEIGHT))
    img_array = np.array(image, dtype=np.float32)
    img_array = np.expand_dims(img_array, axis=0)  # (1, H, W, 3)
    img_array = preprocess_input(img_array)
    return img_array


def get_recycling_instruction(class_name: str) -> str:
    """
    Devuelve una recomendación de reciclaje para cada tipo de residuo.
    """
    mapping = {
        "cardboard": "Depositar en el contenedor de PAPEL/CARTÓN. Aplastar cajas antes de desechar.",
        "glass": "Depositar en el contenedor de VIDRIO. Evitar romper las botellas.",
        "metal": "Depositar en el contenedor de METALES (latas, envases). Enjuagar si es posible.",
        "paper": "Depositar en el contenedor de PAPEL. Evitar papeles muy sucios o grasosos.",
        "plastic": "Depositar en el contenedor de PLÁSTICOS. Separar tapas si corresponde.",
        "trash": "Residuo NO reciclable. Depositar en basura común o según normativa local.",
    }
    return mapping.get(class_name, "Consultar contenedor adecuado para este tipo de residuo.")


def main():
    st.set_page_config(
        page_title="Clasificador de Basura Reciclable",
        page_icon="🗑️",
        layout="centered",
    )

    st.title("♻️ Clasificador de Basura con IA")
    st.write(
        "Sube una imagen de un residuo (plástico, vidrio, papel, metal, cartón, basura común) "
        "y el modelo la clasificará automáticamente."
    )

    # Cargamos el modelo
    try:
        model = load_model()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    uploaded_file = st.file_uploader(
        "Sube una imagen (JPG/PNG)",
        type=["jpg", "jpeg", "png"],
    )

    if uploaded_file is not None:
        bytes_data = uploaded_file.read()
        image = Image.open(io.BytesIO(bytes_data))

        st.image(image, caption="Imagen subida", use_column_width=True)

        if st.button("Clasificar"):
            with st.spinner("Clasificando..."):
                img_array = preprocess_image_for_model(image)
                preds = model.predict(img_array)
                probs = tf.nn.softmax(preds[0]).numpy()

                pred_idx = int(np.argmax(probs))
                pred_class = CLASS_NAMES[pred_idx]
                confidence = float(np.max(probs))

                st.subheader("Resultado de la clasificación")
                st.markdown(
                    f"**Clase predicha:** `{pred_class}`  \n"
                    f"**Confianza:** {confidence*100:.2f}%"
                )

                st.subheader("Recomendación de reciclaje")
                st.write(get_recycling_instruction(pred_class))

                st.subheader("Probabilidades por clase")
                for i, cls in enumerate(CLASS_NAMES):
                    st.write(f"- {cls}: {probs[i]*100:.2f} %")


if __name__ == "__main__":
    main()
