# Audio Deepfake Detection

A robust web application built with Flask and TensorFlow to detect AI-generated audio deepfakes. This system analyzes audio files (WAV/MP3) using spectrogram analysis and a trained neural network to determine the likelihood of the audio being authentic or manipulated.

## 🚀 Features

- **Multi-format Support**: Upload and analyze both `.wav` and `.mp3` files.
- **Deep Analysis**: Uses Mel-spectrogram visualization for audio feature extraction.
- **Detailed Reports**: View detection results with confidence percentages and download a PDF report.
- **PWA Support**: Installable as a mobile app on Android/iOS via Chrome/Safari.
- **Secure Authentication**: User registration and login system with password hashing.

## 📱 Mobile Installation (Android/iOS)

This project is a Progressive Web App (PWA). To install:
1. Ensure your phone and PC are on the same Wi-Fi.
2. Open Chrome on your phone and navigate to `http://<your-pc-ip>:5000`.
3. Tap "Add to Home Screen" when prompted, or select it from the menu.

## 🛠️ Setup Instructions

### Prerequisites
- Python 3.10+
- `wkhtmltopdf` (for PDF report generation)

### Installation
1. Clone the repository:
   ```bash
   git clone https://github.com/rushikeshsolanke/deepfake-audio-detection-latest.git
   cd deepfake-audio-detection-latest
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application:
   ```bash
   python app.py
   ```
4. Access the app at `http://localhost:5000`.

## 📦 Tech Stack
- **Backend**: Flask (Python)
- **Deep Learning**: TensorFlow/Keras
- **Audio Processing**: Librosa
- **Database**: SQLite
- **PDF Generation**: pdfkit (wkhtmltopdf)
- **Frontend**: HTML5, CSS3 (Modern Glassmorphism UI)

## 📄 License
This project is for educational/analytical purposes.