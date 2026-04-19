import numpy as np
import librosa
import pickle
from tensorflow.keras.models import load_model

# Load model
model = load_model("models/sound_model.h5")

# Load label encoder
with open("models/label_encoder.pkl", "rb") as f:
    le = pickle.load(f)


def extract_features(file_name):
    audio, sample_rate = librosa.load(file_name, res_type='kaiser_fast')

    mfccs = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    return np.mean(mfccs.T, axis=0)


# Test audio file
file_name = "test.wav"   # put any audio here

features = extract_features(file_name)
features = features.reshape(1, -1)

prediction = model.predict(features)

predicted_label = le.inverse_transform([np.argmax(prediction)])

print("Predicted Sound:", predicted_label[0])