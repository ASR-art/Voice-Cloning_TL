import numpy as np
import librosa
import soundfile as sf
import matplotlib.pyplot as plt
import librosa.display
from pathlib import Path

# Script ka apna folder (samjhaya hai analyze_audio.py mein)
BASE_DIR = Path(__file__).parent

INPUT_PATH = BASE_DIR / "data" / "my_voice.wav"
OUTPUT_PATH = BASE_DIR / "data" / "my_voice_clean.wav"

# Kitna quiet hone par "silence" maana jaaye (dB mein, sabse tez awaaz se neeche)
TRIM_TOP_DB = 30
# Trim ke baad dono taraf kitni jagah wapas chhodni hai (seconds). Shabd ki
# awaaz dheere-dheere fade hoti hai ("tail"); padding se wo kat-ti nahi.
PAD_SEC = 0.25
# Normalize ke baad sabse tez point kitna ho (1.0 = maximum). Thoda kam rakhte
# hain taaki aage koi processing ho to awaaz "fat" (clip) na jaaye.
TARGET_PEAK = 0.95

# ---------------------------------------------------------------
# 1. Load: 22050 Hz, mono (jaisa analyze_audio.py mein samjha tha)
# ---------------------------------------------------------------
y, sr = librosa.load(INPUT_PATH, sr=22050, mono=True)
print(f"Original : {len(y) / sr:.2f} sec, peak = {np.max(np.abs(y)):.3f}")

# ---------------------------------------------------------------
# 2. Trim: shuru aur end ki silence kaato
# ---------------------------------------------------------------
# librosa audio ko chhote frames mein todta hai aur har frame ki loudness
# (dB) nikaalta hai. Jo frames sabse tez frame se TRIM_TOP_DB dB se zyada
# quiet hain, unhe silence maanta hai. Sirf SHURU aur END se kaatta hai,
# beech ke pauses (shabdon ke beech ki saans) waise hi rehte hain.
_, (start, end) = librosa.effects.trim(y, top_db=TRIM_TOP_DB)

# Padding: start ko thoda peeche, end ko thoda aage khiskao
# (max/min isliye taaki file ki shuruaat/end se bahar na chale jaayein)
pad = int(PAD_SEC * sr)
start = max(0, start - pad)
end = min(len(y), end + pad)
y_trim = y[start:end]
print(f"Trimmed  : {len(y_trim) / sr:.2f} sec "
      f"(shuru se {start / sr:.2f}s, end se {(len(y) - end) / sr:.2f}s kaata)")

# ---------------------------------------------------------------
# 3. Normalize: volume ko standard level tak le jao
# ---------------------------------------------------------------
# Peak normalization: poori awaaz ko ek hi number se multiply karte hain,
# taaki sabse tez point TARGET_PEAK ban jaaye. Sab kuch ek hi ratio mein
# badhta hai, isliye awaaz ka "character" nahi badalta, sirf volume badhta hai.
peak = np.max(np.abs(y_trim))
gain = TARGET_PEAK / peak
y_clean = y_trim * gain
print(f"Normalize: peak {peak:.3f} -> {np.max(np.abs(y_clean)):.3f} "
      f"(volume x{gain:.1f}, yaani +{20 * np.log10(gain):.1f} dB)")

# ---------------------------------------------------------------
# 4. Save: WAV, 22050 Hz, 16-bit PCM
# ---------------------------------------------------------------
sf.write(OUTPUT_PATH, y_clean, sr, subtype="PCM_16")
print(f"Saved    : {OUTPUT_PATH}")

# ---------------------------------------------------------------
# 5. Pehle vs baad ka comparison plot
# ---------------------------------------------------------------
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharey=True)

librosa.display.waveshow(y, sr=sr, ax=ax1)
ax1.axvspan(0, start / sr, color="red", alpha=0.2, label="kaata gaya")
ax1.axvspan(end / sr, len(y) / sr, color="red", alpha=0.2)
ax1.set_title("Pehle (original)")
ax1.legend(loc="upper right")

librosa.display.waveshow(y_clean, sr=sr, ax=ax2, color="green")
ax2.set_title("Baad mein (trimmed + normalized)")

plt.tight_layout()
plt.savefig(BASE_DIR / "preprocess_compare.png")
print("Plot     : preprocess_compare.png")
