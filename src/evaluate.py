import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns
from tensorflow.keras.models import load_model
from tensorflow.keras.layers import BatchNormalization

class PatchedBatchNormalization(BatchNormalization):
    def __init__(self, **kwargs):
        for k in ['renorm', 'renorm_clipping', 'renorm_momentum']:
            kwargs.pop(k, None)
        super().__init__(**kwargs)
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from sklearn.metrics import classification_report, confusion_matrix

# ── Paths ──────────────────────────────────────────────────────────────────────
BASE_DIR   = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "model_cnn.h5")
TEST_DIR   = os.path.join(BASE_DIR, "data", "test")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

CLASS_NAMES = [
    "Bukan Motif Uis",
    "Kain Tidak Dikenali",
    "Uis Beka Buluh",
    "Uis Gara",
    "Uis Gatip",
    "Uis Julu",
    "Uis Ragi Barat",
]


def evaluate_model():
    os.makedirs(RESULTS_DIR, exist_ok=True)

    print("Memuat model...")
    model = load_model(MODEL_PATH, custom_objects={'BatchNormalization': PatchedBatchNormalization})

    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    
    test_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)
    test_generator = test_datagen.flow_from_directory(
        TEST_DIR,
        target_size=(224, 224),
        batch_size=32,
        class_mode="categorical",
        shuffle=False
    )

    # Use class names from generator if available
    idx_to_class = {v: k for k, v in test_generator.class_indices.items()}
    labels = [idx_to_class.get(i, f"Kelas {i}") for i in range(len(idx_to_class))]

    print(f"Jumlah gambar uji: {test_generator.samples}")
    print("Memprediksi...")
    predictions = model.predict(test_generator, verbose=1)
    y_pred = np.argmax(predictions, axis=1)
    y_true = test_generator.classes

    # ── Classification report ──────────────────────────────────────────────────
    report = classification_report(y_true, y_pred, target_names=labels)
    cm     = confusion_matrix(y_true, y_pred)

    # Print to terminal
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    print(report)
    print("CONFUSION MATRIX")
    print("="*60)
    print(cm)

    # ── Save text report ───────────────────────────────────────────────────────
    report_path = os.path.join(RESULTS_DIR, "evaluation_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("LAPORAN EVALUASI MODEL CNN\n")
        f.write("Pengenalan Motif Uis Nipes Karo\n")
        f.write("="*60 + "\n\n")
        f.write(f"Jumlah gambar uji : {test_generator.samples}\n")
        f.write(f"Jumlah kelas      : {len(labels)}\n\n")
        f.write("CLASSIFICATION REPORT\n")
        f.write("-"*60 + "\n")
        f.write(report)
        f.write("\nCONFUSION MATRIX\n")
        f.write("-"*60 + "\n")
        f.write(str(cm) + "\n")
    print(f"\n✅ Laporan disimpan: {report_path}")

    # ── Save confusion matrix plot ─────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
        ax=ax, linewidths=0.5
    )
    ax.set_title("Confusion Matrix\nPengenalan Motif Uis Nipes Karo", fontsize=13, pad=12)
    ax.set_xlabel("Prediksi", fontsize=11)
    ax.set_ylabel("Aktual", fontsize=11)
    plt.xticks(rotation=30, ha="right", fontsize=9)
    plt.yticks(rotation=0, fontsize=9)
    plt.tight_layout()

    cm_path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    fig.savefig(cm_path, dpi=150)
    plt.close(fig)
    print(f"✅ Confusion matrix disimpan: {cm_path}")

    # ── Save per-class accuracy bar chart ─────────────────────────────────────
    per_class_acc = cm.diagonal() / cm.sum(axis=1)
    fig2, ax2 = plt.subplots(figsize=(8, 4))
    bars = ax2.bar(labels, per_class_acc * 100, color="#533483", edgecolor="white")
    ax2.set_ylim(0, 110)
    ax2.set_ylabel("Akurasi (%)", fontsize=11)
    ax2.set_title("Akurasi per Kelas", fontsize=13)
    ax2.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=9)
    plt.xticks(rotation=20, ha="right", fontsize=9)
    plt.tight_layout()

    acc_path = os.path.join(RESULTS_DIR, "accuracy_per_class.png")
    fig2.savefig(acc_path, dpi=150)
    plt.close(fig2)
    print(f"✅ Grafik akurasi per kelas disimpan: {acc_path}")

    print(f"\n📁 Semua hasil tersimpan di folder: {RESULTS_DIR}")


if __name__ == "__main__":
    evaluate_model()
