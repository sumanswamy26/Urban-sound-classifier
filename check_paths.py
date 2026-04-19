from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent

audio_path = ROOT_DIR / "dataset" / "UrbanSound8K" / "audio"
csv_path = ROOT_DIR / "dataset" / "UrbanSound8K" / "metadata" / "UrbanSound8K.csv"

print("Audio exists:", audio_path.exists())
print("CSV exists:", csv_path.exists())