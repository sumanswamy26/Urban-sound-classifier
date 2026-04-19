import gradio as gr
import numpy as np
import librosa
from tensorflow.keras.models import load_model

# Load trained model
model = load_model("models/sound_model.h5")

# Class labels (UrbanSound8K)
classes = [
    "air_conditioner",
    "car_horn",
    "children_playing",
    "dog_bark",
    "drilling",
    "engine_idling",
    "gun_shot",
    "jackhammer",
    "siren",
    "street_music"
]

# Feature extraction (MFCC)
def extract_features(file):
    audio, sample_rate = librosa.load(file, res_type='kaiser_fast')
    mfccs = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=40)
    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled.reshape(1, 40)

# Prediction function
def predict_sound(audio_file):
    features = extract_features(audio_file)
    prediction = model.predict(features)
    predicted_class = classes[np.argmax(prediction)]
    confidence = np.max(prediction)

    return f"Predicted Sound: {predicted_class}\nConfidence: {confidence:.2f}"

# Gradio UI
interface = gr.Interface(
    fn=predict_sound,
    inputs=gr.Audio(type="filepath", label="Upload Audio File"),
    outputs=gr.Textbox(label="Prediction Result"),
    title="Urban Sound Classifier",
    description="Upload an audio file to classify urban sounds."
)

# Launch app
interface.launch()