import os
import pickle
import numpy as np
from resemblyzer import  preprocess_wav
from embedder import embed
import librosa
from denoise import clean

MIN_SECONDS = 1.5
SR = 16000


database = {}
voices_path = "voices"

if not os.path.exists(voices_path):
    raise SystemExit("'voices' folder not found. Run record.py first.")

for folder in sorted(os.listdir(voices_path)):
    folder_path = os.path.join(voices_path, folder)
    if not os.path.isdir(folder_path):
        continue

    embeddings = []
    for file in sorted(os.listdir(folder_path)):
        if not file.endswith(".wav"):
            continue
        try:
            raw, _ = librosa.load(os.path.join(folder_path, file), sr=16000)
            wav = preprocess_wav(clean(raw))
            if len(wav) < MIN_SECONDS * SR:
                print(f"  Skipped {folder}/{file}: too short")
                continue
            embeddings.append(embed(wav))
        except Exception as e:
            print(f"  Could not process {folder}/{file}: {e}")

    if embeddings:
        centroid = np.mean(embeddings, axis=0)
        centroid /= np.linalg.norm(centroid)
        database[folder] = {                      # key = "Name_ID", unique per student
            "embeddings": np.array(embeddings),
            "centroid": centroid,
        }
        print(f"Enrolled {folder} with {len(embeddings)} samples")

with open("voice_database.pkl", "wb") as f:
    pickle.dump(database, f)

print(f"\nDone. {len(database)} students saved to voice_database.pkl")