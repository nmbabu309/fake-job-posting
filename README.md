# InternGuard — Fake Internship Poster Detector

> AI-powered tool that detects fraudulent internship postings using Machine Learning, NLP, and OCR.

---

## 🚀 Quick Start (Windows)

**One-click launch:**
```
Double-click run.bat
```

Or manually:

### Backend
```bash
cd backend
pip install -r requirements.txt
python model/train_model.py     # train the ML model (once)
python app.py                   # starts on http://127.0.0.1:5000
```

### Frontend
```bash
cd frontend
npm install
npm run dev                     # starts on http://localhost:5173
```

Open → **http://localhost:5173**

---

## 📦 Kaggle Dataset (for full ML accuracy)

1. Download `fake_job_postings.csv` from  
   → https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
2. Place it in `backend/data/fake_job_postings.csv`
3. Run `python model/train_model.py` again

Without the CSV, the system uses 400 synthetic India-specific samples and still works well.

---

## 🖼️ Image OCR (optional)

To analyze poster **images**, install Tesseract OCR:
1. Download from: https://github.com/UB-Mannheim/tesseract/wiki  
2. Install to default path: `C:\Program Files\Tesseract-OCR\`
3. Restart the backend

---

## 🏗️ Project Structure

```
creathon/
├── backend/
│   ├── app.py              Flask REST API
│   ├── requirements.txt    Python deps
│   └── model/
│       ├── train_model.py  Dataset + training
│       ├── analyzer.py     Analysis engine
│       └── image_analyzer.py  OCR
├── frontend/
│   └── src/
│       ├── App.jsx         React UI
│       └── index.css       Styles
├── run.bat                 Windows launcher
└── README.md
```

---

## 🔬 How It Works

| Layer | Weight | Method |
|---|---|---|
| ML Model | 40% | Random Forest on TF-IDF features |
| Rule Engine | 45% | 12 heuristic red-flag rules |
| Text Quality | 15% | Caps ratio, grammar, sentence structure |

**Detection rules include:** fee demands, WhatsApp-only contact, no-experience + high pay, urgency language, guaranteed job claims, personal Gmail contacts, unrealistic salary, suspicious company names, and more.
