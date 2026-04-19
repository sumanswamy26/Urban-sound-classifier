from sklearn.preprocessing import LabelEncoder
import pickle

def encode_labels(labels):
    encoder = LabelEncoder()
    y = encoder.fit_transform(labels)
    pickle.dump(encoder, open("models/label_encoder.pkl", "wb"))
    return y
