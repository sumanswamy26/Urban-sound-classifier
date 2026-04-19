import librosa
import numpy as np
import pandas as pd
import os

# ---------- Feature Function ----------
def extract_features(file_name):
    audio, sample_rate = librosa.load(file_name, res_type='kaiser_fast')

    mfccs = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=40
    )

    mfccs_scaled = np.mean(mfccs.T, axis=0)
    return mfccs_scaled


DATASET_PATH = "dataset/UrbanSound8K/audio"
CSV_PATH = "dataset/UrbanSound8K/metadata/UrbanSound8K.csv"


if __name__ == "__main__":

    metadata = pd.read_csv(CSV_PATH)

    features = []
    labels = []

    print("Starting feature extraction...")

    # ✅ LOOP CORRECTLY
    for index, row in metadata.iterrows():

        file_path = os.path.join(
            DATASET_PATH,
            f"fold{row['fold']}",
            row['slice_file_name']
        )

        try:
            data = extract_features(file_path)
            features.append(data)
            labels.append(row['class'])

        except Exception as e:
            print("Error processing:", file_path)

    # ---------- Convert ----------
    X = np.array(features)
    y = np.array(labels)

    # ---------- Save ----------
    np.save("features.npy", X)
    np.save("labels.npy", y)

    print("Feature extraction completed!")
    print("Features shape:", X.shape)