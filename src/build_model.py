import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, GlobalAveragePooling2D
from tensorflow.keras.applications import MobileNetV2

def build_cnn_model(num_classes):
    """
    Membangun model menggunakan Transfer Learning MobileNetV2.
    Input size disetel ke 224x224.
    """
    # Base model dari MobileNetV2 tanpa top layer (lapisan klasifikasi akhir)
    base_model = MobileNetV2(
        input_shape=(224, 224, 3),
        include_top=False,
        weights='imagenet'
    )
    
    # Freeze base model agar bobot ImageNet tidak berubah di awal
    base_model.trainable = False

    model = Sequential([
        base_model,
        GlobalAveragePooling2D(),
        Dense(256, activation='relu'),
        Dropout(0.5),
        Dense(num_classes, activation='softmax')
    ])

    return model
