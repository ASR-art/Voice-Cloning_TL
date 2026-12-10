import numpy as np
import librosa
import matplotlib.pyplot as plt
import librosa.display

import soundfile as sf
from pathlib import Path

# Is script ka apna folder. Saare paths isi se banenge, taaki script
# kisi bhi folder se chalao (VS Code Run button, terminal), file mil jaaye.
BASE_DIR = Path(__file__).parent

# 1. Audio load (apni recording)
audio_path = BASE_DIR / "data" / "my_voice.wav"

# Original file kaisi hai? (librosa badalne se pehle)
info = sf.info(audio_path)
print(f"Original    : {info.samplerate} Hz, {info.channels} channel(s)")

# librosa.load by default:
#   - sample rate ko 22050 Hz kar deta hai (sr=22050)
#   - stereo ko mono kar deta hai (mono=True), dono channels ka average le ke
y, sr = librosa.load(audio_path)

# 2. Basic info
duration = librosa.get_duration(y=y, sr=sr)
print(f"Sample rate : {sr} Hz")
print(f"Samples     : {len(y)}")
print(f"Duration    : {duration:.2f} sec")

# 3. Mel spectrogram (voice cloning models yahi "dekhte" hain)
mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=80)
mel_db = librosa.power_to_db(mel, ref=np.max)
print(f"Mel shape   : {mel_db.shape}  (80 mel bands x time frames)")

# 4. Plot: upar waveform, neeche mel spectrogram
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6))

librosa.display.waveshow(y, sr=sr, ax=ax1)
ax1.set_title("Waveform")

img = librosa.display.specshow(mel_db, sr=sr, x_axis="time", y_axis="mel", ax=ax2)
ax2.set_title("Mel Spectrogram")
fig.colorbar(img, ax=ax2, format="%+2.0f dB")

plt.tight_layout()
plt.savefig(BASE_DIR / "audio_analysis.png")
print("Plot save ho gaya: audio_analysis.png")
plt.show()
