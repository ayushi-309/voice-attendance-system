"""Noise reduction for the voice attendance system (no extra packages needed).

enroll.py and live_attendance.py both call clean(), so enrolled voices and live
voices go through exactly the same cleaning.

Turn it off for a quick comparison (PowerShell):   $env:DENOISE="0"
"""
import os

import numpy as np
from scipy.ndimage import uniform_filter
from scipy.signal import butter, istft, sosfiltfilt, stft

SR = 16000
ENABLED = os.environ.get("DENOISE", "1") != "0"

HIGHPASS_HZ = 80         # removes fan / AC rumble and mic-handling thumps
STRENGTH = 1.3           # 0 = no spectral cleaning, 1 = gentle, 1.3 = normal, 1.6 = strong (voice may sound "watery")
FLOOR = 0.15             # never cut any frequency by more than about 16 dB
NOISE_PERCENTILE = 15    # the quietest 15% of each frequency's values are treated as noise
N_FFT = 512
HOP = 128

# For Gaussian noise, the p-th percentile of the magnitude is a fixed fraction of the mean.
_p = NOISE_PERCENTILE / 100.0
NOISE_SCALE = 1.0 / (np.sqrt(-2.0 * np.log(1.0 - _p)) / np.sqrt(np.pi / 2.0))

_sos = butter(4, HIGHPASS_HZ, btype="highpass", fs=SR, output="sos")

print(f"Noise reduction: {'ON' if ENABLED else 'OFF'}")


def _spectral_gate(x):
    """Remove steady background noise (fan, AC, hiss, hum) by spectral subtraction."""
    _, _, Z = stft(x, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    mag = np.abs(Z)
    if mag.shape[1] < 20:                       # clip too short to measure the noise
        return x
    noise = np.percentile(mag, NOISE_PERCENTILE, axis=1, keepdims=True) * NOISE_SCALE * STRENGTH
    # Power spectral subtraction: strong voice parts are barely touched, noise-level parts are cut.
    ratio = noise / (mag + 1e-8)
    gain = np.sqrt(np.clip(1.0 - ratio ** 2, FLOOR ** 2, 1.0))
    gain = uniform_filter(gain, size=(3, 3), mode="nearest")   # smooths "musical noise"
    _, y = istft(Z * gain, fs=SR, window="hann", nperseg=N_FFT, noverlap=N_FFT - HOP)
    y = y[:len(x)]
    if len(y) < len(x):
        y = np.pad(y, (0, len(x) - len(y)))
    return y


def clean(wav):
    """16 kHz float audio in, cleaned float32 audio of the same length out."""
    wav = np.asarray(wav, dtype=np.float32)
    if not ENABLED or len(wav) < SR // 2:                    # off, or shorter than 0.5 s
        return wav
    if float(np.sqrt(np.mean(wav ** 2))) < 1e-4:             # silence: nothing to clean
        return wav
    try:
        out = _spectral_gate(sosfiltfilt(_sos, wav))
    except Exception as e:                                    # never let cleaning stop attendance
        print(f"Noise reduction skipped: {e}")
        return wav
    out = np.nan_to_num(out).astype(np.float32)
    peak = float(np.max(np.abs(out)))
    if peak > 1.0:
        out = out / peak
    return out