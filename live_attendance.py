import collections
import csv
import os
import pickle
import random
import re
import time
import numpy as np
import sounddevice as sd
from datetime import datetime
from faster_whisper import WhisperModel
from resemblyzer import preprocess_wav
from embedder import embed
from denoise import clean
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
# ---------------- Settings ----------------
FS = 16000
MAX_SECONDS = 8
END_SILENCE = 0.8
BLOCK_SEC = 0.1
MIN_SPEECH_SEC = 2.5
THRESHOLD = 0.58
MARGIN = 0.08
TOP_K = 2
COOLDOWN_SEC = 2
CHALLENGE_DIGITS = 6
ATTENDANCE_FILE = "attendance.csv"

asr = WhisperModel("base.en", device="cpu", compute_type="int8")

WORD_TO_DIGIT = {
    "zero": "0", "oh": "0", "o": "0", "one": "1", "two": "2", "to": "2", "too": "2",
    "three": "3", "four": "4", "for": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9",
}


def load_database():
    if not os.path.exists("voice_database.pkl"):
        raise SystemExit("voice_database.pkl not found. Run enroll.py first!")
    with open("voice_database.pkl", "rb") as f:
        return pickle.load(f)


def already_marked(key, date_today):
    if not os.path.exists(ATTENDANCE_FILE):
        return False
    with open(ATTENDANCE_FILE, newline="") as f:
        return any(len(r) >= 3 and r[0] == key and r[2] == date_today
                   for r in csv.reader(f))


def mark_attendance(key, score):
    name, _, student_id = key.rpartition("_")
    display = name.replace("_", " ")
    now = datetime.now()
    date_today, time_now = now.strftime("%Y-%m-%d"), now.strftime("%H:%M:%S")

    if already_marked(key, date_today):
        print(f" {display} is already marked for today.")
        return

    with open(ATTENDANCE_FILE, "a", newline="") as f:
        csv.writer(f).writerow([key, display, date_today, time_now,
                                student_id, round(score, 3)])
    print(f" SUCCESS: Attendance recorded for {display} ({student_id}).")


def score_student(test_emb, entry):
    centroid_sim = float(np.dot(entry["centroid"], test_emb))
    sample_sims = np.sort(entry["embeddings"] @ test_emb)[::-1]
    return 0.5 * centroid_sim + 0.5 * float(sample_sims[:TOP_K].mean())


def spoken_digits(audio):
    segments, _ = asr.transcribe(audio.astype(np.float32), language="en", beam_size=1)
    text = " ".join(s.text for s in segments).lower()
    digits = ""
    for token in re.findall(r"[a-z]+|\d+", text):
        if token.isdigit():
            digits += token
        elif token in WORD_TO_DIGIT:
            digits += WORD_TO_DIGIT[token]
    return digits


def identify(audio, database):
    wav = preprocess_wav(audio)
    speech_sec = len(wav) / FS
    print(f"   Speech used: {speech_sec:.1f}s")
    if speech_sec < MIN_SPEECH_SEC:
        return None, "Too short. Say all the digits clearly."

    emb = embed(wav)
    scores = sorted(((score_student(emb, e), k) for k, e in database.items()),
                    reverse=True)
    best_score, best_key = scores[0]
    runner_up = scores[1][0] if len(scores) > 1 else 0.0

    print(f"   Top: {best_key} ({best_score:.2f}) | runner-up gap: {best_score - runner_up:.2f}")

    if best_score >= THRESHOLD and (best_score - runner_up) >= MARGIN:
        return (best_key, best_score), None
    return None, f"Unknown voice (best score {best_score:.2f})"


def record_utterance():
    block = int(BLOCK_SEC * FS)
    max_blocks = int(MAX_SECONDS / BLOCK_SEC)
    end_blocks = int(END_SILENCE / BLOCK_SEC)

    with sd.InputStream(samplerate=FS, channels=1, dtype="float32",
                        blocksize=block) as stream:
        ambient = [np.sqrt(np.mean(stream.read(block)[0] ** 2)) for _ in range(10)]
        start_rms = max(0.015, 3 * float(np.mean(ambient)))
        stop_rms = start_rms * 0.6

        preroll = collections.deque(maxlen=3)
        chunks, started, quiet = [], False, 0

        while True:
            chunk = stream.read(block)[0][:, 0]
            rms = float(np.sqrt(np.mean(chunk ** 2)))

            if not started:
                preroll.append(chunk)
                if rms > start_rms:
                    started = True
                    chunks.extend(preroll)
                continue

            chunks.append(chunk)
            quiet = quiet + 1 if rms < stop_rms else 0
            if quiet >= end_blocks or len(chunks) >= max_blocks:
                break

    return np.concatenate(chunks)


def main():
    database = load_database()
    print(f"\n Vaani Verify Active - {len(database)} students enrolled. Press Ctrl+C to stop.")

    try:
        while True:
            code = "".join(random.choices("0123456789", k=CHALLENGE_DIGITS))
            print(f"\n=== Stay quiet for 1 second, then say: {' '.join(code)} ===")
            audio = record_utterance()
            audio = clean(audio)
            heard = spoken_digits(audio)
            print(f"   Heard digits: {heard or '(none)'}")
            if heard != code:
                print(" Wrong or unclear digits. Try again.")
                continue

            result, message = identify(audio, database)
            if result:
                key, score = result
                print(f" Recognized: {key} (Score: {score:.2f})")
                mark_attendance(key, score)
                time.sleep(COOLDOWN_SEC)
            else:
                print(f" {message}")

    except KeyboardInterrupt:
        print("\n System Shutdown Safely.")


if __name__ == "__main__":
    main()
