import numpy as np
import librosa
import matplotlib.pyplot as plt
import librosa.display
from pathlib import Path

# Script ka apna folder (samjhaya hai analyze_audio.py mein)
BASE_DIR = Path(__file__).parent

AUDIO_PATH = BASE_DIR / "data" / "my_voice_clean.wav"

# ---------------------------------------------------------------
# 1. Saaf (preprocessed) awaaz load karo
# ---------------------------------------------------------------
y, sr = librosa.load(AUDIO_PATH, sr=22050)

# ---------------------------------------------------------------
# 2. pYIN algorithm se pitch (F0) nikaalo
# ---------------------------------------------------------------
# pYIN har frame (~23 ms) mein dhoondhta hai ki waveform kitni der baad
# "apne aap ko repeat" karta hai. Ek repeat ka time = 1 period,
# aur F0 = 1 / period. Saath mein ye bhi batata hai ki frame voiced hai ya nahi.
#
# fmin/fmax: pitch kis range mein dhoondhni hai. Insaan ki bolne wali awaaz
# aam taur pe 65-500 Hz ke beech hoti hai. Range chhoti rakhne se algorithm
# fast chalta hai aur galat jawab (jaise harmonic ko F0 samajh lena) kam dete hai.
f0, voiced_flag, voiced_prob = librosa.pyin(
    y,
    sr=sr,
    fmin=librosa.note_to_hz("C2"),  # ~65 Hz
    fmax=librosa.note_to_hz("C5"),  # ~523 Hz
)
# f0 ek array hai: har frame ke liye ek number (Hz).
# Unvoiced frames (s, sh, silence) mein f0 = NaN ("not a number") hota hai.
times = librosa.times_like(f0, sr=sr)

# ---------------------------------------------------------------
# 3. Statistics: sirf voiced frames pe
# ---------------------------------------------------------------
f0_voiced = f0[~np.isnan(f0)]  # NaN hata do

print(f"Total frames : {len(f0)}")
print(f"Voiced       : {len(f0_voiced)} ({100 * len(f0_voiced) / len(f0):.0f}%)")
print(f"Median pitch : {np.median(f0_voiced):.0f} Hz   <- aapki 'aam' pitch")
# Min/max ki jagah 5th aur 95th percentile lete hain, kyunki ekaadh galat
# frame (algorithm ki galti) min/max ko bigaad sakta hai.
p5, p95 = np.percentile(f0_voiced, [5, 95])
print(f"Range (5-95%): {p5:.0f} - {p95:.0f} Hz")
print(f"Note         : {librosa.hz_to_note(np.median(f0_voiced))} (music ke hisaab se)")

# ---------------------------------------------------------------
# 4. Plot: spectrogram ke upar pitch line + pitch histogram
# ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(
    2, 1, figsize=(10, 7), gridspec_kw={"height_ratios": [2, 1]}
)

# Normal (linear) spectrogram, taaki Hz axis seedha padh sakein
S_db = librosa.amplitude_to_db(np.abs(librosa.stft(y)), ref=np.max)
img = librosa.display.specshow(S_db, sr=sr, x_axis="time", y_axis="linear", ax=ax1)
ax1.plot(times, f0, color="cyan", linewidth=2.5, label="F0 (pitch)")
ax1.set_ylim(0, 1000)  # sirf neeche ka hissa, jahan pitch hoti hai
ax1.set_title("Spectrogram + Pitch (F0)")
ax1.legend(loc="upper right")

ax2.hist(f0_voiced, bins=40, color="steelblue")
ax2.axvline(np.median(f0_voiced), color="red", linestyle="--",
            label=f"median = {np.median(f0_voiced):.0f} Hz")
ax2.set_xlabel("Pitch (Hz)")
ax2.set_ylabel("Kitne frames")
ax2.set_title("Pitch distribution")
ax2.legend()

plt.tight_layout()
plt.savefig(BASE_DIR / "pitch_analysis.png")
print("Plot         : pitch_analysis.png")
