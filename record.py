import os
import re
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write

FS = 16000
SECONDS = 6
NUM_SAMPLES = 5
MIN_PEAK = 0.05      # below this = too quiet
CLIP_PEAK = 0.99     # above this = clipped
MIN_ACTIVE = 0.3     # at least 30% of the clip should contain speech-level energy

PROMPTS = [
    "Say your full name and your student ID slowly.",
    "Count from one to twenty at a normal pace.",
    "Read: The quick brown fox jumps over the lazy dog.",
    "Say today's date and what you had for breakfast.",
    "Describe your way to college in a few sentences.",
]

def clean(text):
    return re.sub(r"[^\w]", "", text.strip().replace(" ", "_"))

name = clean(input("Enter Student Full Name: "))
student_id = clean(input("Enter Student ID: "))
if not name or not student_id:
    raise SystemExit("Name and ID cannot be empty.")

folder = os.path.join("voices", f"{name}_{student_id}")
os.makedirs(folder, exist_ok=True)

def next_index(folder):
    nums = [int(m.group(1)) for f in os.listdir(folder)
            if (m := re.fullmatch(r"sample(\d+)\.wav", f))]
    return max(nums, default=0) + 1

def quality_problem(audio):
    peak = np.max(np.abs(audio))
    if peak < MIN_PEAK:
        return "too quiet - speak louder or move closer to the mic"
    if peak >= CLIP_PEAK:
        return "clipped - too loud, move back a little"
    frame = int(0.025 * FS)
    n = len(audio) // frame
    rms = np.sqrt((audio[:n * frame].reshape(n, frame) ** 2).mean(axis=1))
    if (rms > 0.01).mean() < MIN_ACTIVE:
        return "mostly silence - speak for the whole duration"
    return None

saved = 0
while saved < NUM_SAMPLES:
    print(f"\nSample {saved + 1}/{NUM_SAMPLES}: {PROMPTS[saved % len(PROMPTS)]}")
    input("Press Enter, then speak right away...")
    rec = sd.rec(int(SECONDS * FS), samplerate=FS, channels=1, dtype="float32")
    sd.wait()
    audio = rec[:, 0]

    problem = quality_problem(audio)
    if problem:
        print(f"  Rejected: {problem}. Try again.")
        continue

    path = os.path.join(folder, f"sample{next_index(folder)}.wav")
    write(path, FS, (audio * 32767).astype(np.int16))
    print(f"  Saved: {path}")
    saved += 1

print("\nDone! Run enroll.py to update the database.")