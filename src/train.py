import os
import matplotlib.pyplot as plt
import tensorflow as tf

from .config import MODEL_DIR, MODEL_FILENAME, CLASS_MAPPING_FILENAME, CLASS_NAMES, EPOCHS, PATIENCE
from .data import create_datasets
from .model import build_model


def plot_history(history, output_path):
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])

    epochs_range = range(1, len(acc) + 1)

    plt.figure()
    plt.plot(epochs_range, acc, label="Entrenamiento")
    plt.plot(epochs_range, val_acc, label="Validación")
    plt.xlabel("Épocas")
    plt.ylabel("Exactitud")
    plt.legend()
    plt.title("Exactitud vs Épocas")
    plt.savefig(os.path.join(output_path, "accuracy.png"))
    plt.close()

    plt.figure()
    plt.plot(epochs_range, loss, label="Entrenamiento")
    plt.plot(epochs_range, val_loss, label="Validación")
    plt.xlabel("Épocas")
    plt.ylabel("Pérdida")
    plt.legend()
    plt.title("Pérdida vs Épocas")
    plt.savefig(os.path.join(output_path, "loss.png"))
    plt.close()


def save_class_mapping(output_path):
    mapping_path = os.path.join(output_path, CLASS_MAPPING_FILENAME)
    with open(mapping_path, "w", encoding="utf-8") as f:
        for idx, name in enumerate(CLASS_NAMES):
            # Escribimos algo como: 0:cardboard, 1:glass, etc.
            f.write(f"{idx}:{name}\n")



def main():
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("Creando datasets...")
    train_ds, val_ds, test_ds = create_datasets()

    print("Construyendo modelo...")
    model = build_model()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=PATIENCE,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=os.path.join(MODEL_DIR, MODEL_FILENAME),
            monitor="val_loss",
            save_best_only=True,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            verbose=1,
        ),
    ]

    print("Iniciando entrenamiento...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
    )

    print("Guardando gráficos de entrenamiento...")
    plot_history(history, MODEL_DIR)

    print("Guardando mapeo de clases...")
    save_class_mapping(MODEL_DIR)

    print("Evaluando en test...")
    test_loss, test_acc = model.evaluate(test_ds)
    print(f"Test loss: {test_loss:.4f} | Test acc: {test_acc:.4f}")

    # Guardar explícitamente el modelo entrenado
    model_path = os.path.join(MODEL_DIR, MODEL_FILENAME)
    model.save(model_path)

    print("Entrenamiento completo. Modelo guardado en:", model_path)

    os.path.join(MODEL_DIR, MODEL_FILENAME)


if __name__ == "__main__":
    main()
