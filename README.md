# 🎤 Real-Time Speech Emotion Recognition (SER) Desktop App

A real-time **Speech Emotion Recognition** system built in **Python** that records live microphone audio via a **Tkinter** desktop interface, extracts multi-domain acoustic features using **Librosa**, and predicts human emotional states using a trained **Multi-Layer Perceptron (`MLPClassifier`)** neural network.

---

### ✨ Key Features
* **Live Microphone Recording (`PyAudio` + `Threading`):** Non-blocking, multi-threaded audio capture (`44.1 kHz`, 16-bit mono) with a real-time timer (`HH:MM:SS`) in a lightweight Tkinter GUI.
* **Multi-Feature Acoustic Extraction (`Librosa` & `SoundFile`):** Extracts and stacks **MFCC** (`n_mfcc=40`), **Chroma STFT**, and **Mel Spectrogram** frequency features (plus optional Spectral Contrast and Tonnetz support).
* **MLP Neural Network Classifier (`Scikit-learn`):** Trains an `MLPClassifier` (`hidden_layer_sizes=(300,)`, adaptive learning rate, `500` max iterations) across 6 target emotion categories: **Angry, Bored, Excited, Fear, Happy, and Sad**.
* **Instant Inference:** Saves recorded speech (`Last_voice.wav`), extracts acoustic feature vectors on the fly, and outputs the predicted emotion immediately.

---

### 📂 Project Structure

```text
├── main.py                 # Acoustic feature extraction (MFCC, Chroma, Mel) & dataset loader
├── classifier.py           # MLPClassifier model training, evaluation report & model serialization
├── TK_inter.py             # Multi-threaded Tkinter + PyAudio live voice recorder & predictor
├── app_icon.ico            # Application window icon
└── mic.ico                 # Microphone button icon
```

---

### 🛠️ Tech Stack
* **Language:** Python 3.8+
* **Audio Capture & Signal Processing:** `PyAudio`, `Wave`, `SoundFile`, `Librosa`, `NumPy`
* **Machine Learning:** `Scikit-learn` (`MLPClassifier`, `train_test_split`, `classification_report`), `Pickle`
* **Desktop GUI & Concurrency:** `Tkinter`, `Pillow (PIL)`, `Threading`

---

### 🚀 Getting Started

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd realtime-speech-emotion-recognition
   ```
2. **Install dependencies:**
   ```bash
   pip install numpy librosa soundfile scikit-learn pyaudio pillow
   ```
3. **Train the model (optional if `mlp_classifier.model` is already generated):**
   * Update the RAVDESS dataset path (`Actor_*/*.wav`) inside `main.py`.
   * Run:
     ```bash
     python classifier.py
     ```
     This prints test accuracy and precision/recall metrics and saves `mlp_classifier.model`.
4. **Launch the Real-Time Voice Recorder App:**
   ```bash
   python TK_inter.py
   ```
   * Click the **microphone button** to start speaking (turns red while recording), then click it again to stop and view your predicted emotion.
