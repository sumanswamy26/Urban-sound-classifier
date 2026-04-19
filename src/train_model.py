from pathlib import Path
import os
import numpy as np
import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import ModelCheckpoint

try:
    from src.feature_extraction import extract_features
except ImportError:
    from feature_extraction import extract_features

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH_CANDIDATES = [
    ROOT_DIR / "dataset" / "UrbanSound8K" / "audio",
]
METADATA_CANDIDATES = [
    ROOT_DIR / "dataset" / "UrbanSound8K.csv",
    ROOT_DIR / "dataset" / "UrbanSound8K" / "metadata" / "UrbanSound8K.csv",
]
MODELS_DIR = ROOT_DIR / "models"

MODELS_DIR.mkdir(exist_ok=True)

METADATA = next((path for path in METADATA_CANDIDATES if path.exists()), None)
if METADATA is None:
    expected_locations = "\n - ".join(str(path) for path in METADATA_CANDIDATES)
    raise FileNotFoundError(
        "Missing metadata file. Expected one of:\n"
        f" - {expected_locations}"
    )

DATASET_PATH = next((path for path in DATASET_PATH_CANDIDATES if path.exists()), None)
if DATASET_PATH is None:
    expected_locations = "\n - ".join(str(path) for path in DATASET_PATH_CANDIDATES)
    raise FileNotFoundError(
        "Missing audio dataset folder. Expected one of:\n"
        f" - {expected_locations}"
    )



print("Loading extracted features...")

X = np.load("features.npy")
y = np.load("labels.npy")

print("Features shape:", X.shape)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

with (MODELS_DIR / "label_encoder.pkl").open("wb") as label_encoder_file:
    pickle.dump(le, label_encoder_file)

y_cat = to_categorical(y_encoded)

X_train, X_test, y_train, y_test = train_test_split(
    X, y_cat, test_size=0.2, random_state=42
)

# Build DNN Model
model = Sequential()

model.add(Dense(256, activation='relu', input_shape=(40,)))
model.add(BatchNormalization())
model.add(Dropout(0.3))

model.add(Dense(128, activation='relu'))
model.add(Dropout(0.3))

model.add(Dense(y_cat.shape[1], activation='softmax'))

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

checkpoint = ModelCheckpoint(
    str(MODELS_DIR / "sound_model.h5"),
    monitor='val_accuracy',
    save_best_only=True
)

model.fit(
    X_train,
    y_train,
    epochs=50,
    batch_size=32,
    validation_data=(X_test, y_test),
    callbacks=[checkpoint]
)

print("Training Complete ✅")