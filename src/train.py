import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tensorflow.keras.optimizers import Adam
from src.preprocessing import get_data_generators
from src.build_model import build_cnn_model

TRAIN_DIR = "data/train"
VAL_DIR = "data/val"
MODEL_PATH = "models/model_cnn.h5"

def train_model():

    train_gen, val_gen = get_data_generators(TRAIN_DIR, VAL_DIR)

    model = build_cnn_model(num_classes=len(train_gen.class_indices))

    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )

    history = model.fit(
        train_gen,
        validation_data=val_gen,
        epochs=20
    )

    os.makedirs("models", exist_ok=True)
    model.save(MODEL_PATH)

    print("Model berhasil disimpan di:", MODEL_PATH)

if __name__ == "__main__":
    train_model()
