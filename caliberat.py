"""Calibration report for voice_database.pkl.

Run from the project folder:   python caliberat.py
(an optional path to another database file can be given as the first argument)
"""
import os
import pickle
import sys

import numpy as np

DB_FILE = sys.argv[1] if len(sys.argv) > 1 else "voice_database.pkl"
TOP_K = 2          # keep the same as live_attendance.py
THRESHOLD = 0.58   # current value in live_attendance.py


def score(test_emb, centroid, embeddings):
    c = float(np.dot(centroid, test_emb))
    s = np.sort(embeddings @ test_emb)[::-1]
    return 0.5 * c + 0.5 * float(s[:TOP_K].mean())


def student_files(name, n):
    """File names of the student's samples, if they can be matched to the embeddings."""
    folder = os.path.join("voices", name)
    if os.path.isdir(folder):
        files = sorted(f for f in os.listdir(folder) if f.lower().endswith(".wav"))
        if len(files) == n:
            return files
    return None


with open(DB_FILE, "rb") as f:
    db = pickle.load(f)

genuine = []       # (score, student, sample label)
impostor = []      # (score, speaker, profile it was scored against, sample label)
per_student = {}

for name, entry in db.items():
    embs = np.asarray(entry["embeddings"], dtype=np.float32)
    n = len(embs)
    if n < 3:
        print(f"Skipping {name}: only {n} samples (needs at least 3)")
        continue

    files = student_files(name, n)
    own = []
    for i in range(n):
        label = files[i] if files else f"sample #{i + 1}"

        # Same person: this sample against the profile built WITHOUT it
        others = np.delete(embs, i, axis=0)
        cen = others.mean(axis=0)
        cen = cen / np.linalg.norm(cen)
        g = score(embs[i], cen, others)
        genuine.append((g, name, label))
        own.append(g)

        # Different person: this sample against every other student's full profile
        for other_name, other in db.items():
            if other_name != name:
                s = score(embs[i], other["centroid"], np.asarray(other["embeddings"]))
                impostor.append((s, name, other_name, label))

    per_student[name] = (n, min(own), float(np.mean(own)))

if not genuine or not impostor:
    raise SystemExit("Not enough data. Need at least 2 students with 3+ samples each.")

g = np.array([x[0] for x in genuine])
im = np.array([x[0] for x in impostor])

print(f"\nStudents checked: {len(per_student)}")
print(f"Same-person scores:      min {g.min():.3f} | mean {g.mean():.3f}")
print(f"Different-person scores: max {im.max():.3f} | mean {im.mean():.3f}")

print("\nPer student (weakest first):")
print(f"  {'student':34s} {'samples':>7s} {'weakest':>8s} {'average':>8s}")
for name, (n, lo, avg) in sorted(per_student.items(), key=lambda kv: kv[1][1]):
    print(f"  {name:34s} {n:7d} {lo:8.2f} {avg:8.2f}")

print("\n5 weakest same-person samples (listen to these, or re-record them):")
for s, name, label in sorted(genuine)[:5]:
    print(f"  {s:.2f}  {name}  {label}")

print("\n5 most confusable different-person pairs:")
for s, speaker, claimed, label in sorted(impostor, reverse=True)[:5]:
    print(f"  {s:.2f}  {speaker} ({label}) scored against {claimed}")

eer_t, best_gap, safe_t = None, 9.0, None
for t in np.arange(0.30, 0.95, 0.005):
    far = (im >= t).mean()       # wrong person accepted
    frr = (g < t).mean()         # right person rejected
    if safe_t is None and far <= 0.01:
        safe_t = t
    if abs(far - frr) < best_gap:
        best_gap, eer_t = abs(far - frr), t

print(f"\nThreshold at ~equal error rate: {eer_t:.3f}")
if safe_t is not None:
    rejected = (g < safe_t).mean() * 100
    print(f"Lowest THRESHOLD with <=1% false accepts: {safe_t:.3f} "
          f"(would reject {rejected:.0f}% of genuine samples)")
else:
    print("No threshold reaches <=1% false accepts.")

print(f"At the current THRESHOLD {THRESHOLD:.2f}: "
      f"{(g < THRESHOLD).mean() * 100:.0f}% of genuine samples rejected, "
      f"{(im >= THRESHOLD).mean() * 100:.1f}% of impostor tries accepted "
      f"(the margin rule in live_attendance.py blocks some of those).")

if g.min() <= im.max():
    print("\nNote: same-person and different-person scores overlap. Changing the "
          "threshold will not fix that. Re-record the weak samples listed above "
          "(digit-reading, 3-4 seconds each) and check the confusable pairs.")