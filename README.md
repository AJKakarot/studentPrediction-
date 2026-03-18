# Student Performance Prediction

A full-stack machine learning web app that predicts student pass/fail outcomes from study time, attendance, and previous marks. Built with Flask and scikit-learn, deployable on Render.

---

## Live Demo

🔗 **[View Live on Render](https://student-prediction.onrender.com)** _(replace with your Render URL after deployment)_

---

## Features

| Category | Details |
|----------|---------|
| **ML Models** | Logistic Regression & Random Forest (best model auto-selected) |
| **Preprocessing** | Missing values, categorical encoding, feature selection |
| **Evaluation** | Accuracy, Confusion Matrix, Precision, Recall, F1-score |
| **Web UI** | Responsive form, works on mobile & desktop |
| **Prediction** | Pass/Fail with confidence % |

---

## Quick Start

```bash
# Clone & setup
git clone https://github.com/AJKakarot/studentPrediction-.git
cd studentPrediction-

# Create venv & install
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Train model
python train_model.py

# Run app
python app.py
```

Open **http://localhost:5000** in your browser.

---

## Project Structure

```
studentPrediction-/
├── app.py              # Flask web app & prediction endpoint
├── train_model.py      # ML training, evaluation, model serialization
├── generate_data.py    # Synthetic dataset generator
├── model.pkl           # Saved model (created by train_model.py)
├── requirements.txt    # Python dependencies
├── runtime.txt         # Python version for Render
├── render.yaml         # Render deployment config
├── data/
│   └── student_data.csv
├── templates/
│   └── index.html      # Responsive form UI
└── README.md
```

---

## Input Fields

| Field | Range | Description |
|-------|-------|-------------|
| Study Time | 1–4 | 1 = &lt;2h, 2 = 2–5h, 3 = 5–10h, 4 = &gt;10h per week |
| Attendance | 0–100% | Percentage of classes attended |
| Previous Marks | 0–20 | Average of prior exam scores (out of 20) |

---

## Deploy on Render

### Option A: Blueprint (render.yaml)

1. Push to GitHub
2. [Render Dashboard](https://dashboard.render.com) → **New** → **Blueprint**
3. Connect this repository
4. Deploy (render.yaml is used automatically)

### Option B: Manual Web Service

1. Create a **Web Service** on Render
2. Connect this repository
3. Use these settings:

   | Setting | Value |
   |---------|-------|
   | **Build Command** | `pip install -r requirements.txt && python train_model.py` |
   | **Start Command** | `gunicorn app:app --bind 0.0.0.0:$PORT` |
   | **Instance** | Free |

No environment variables are required.

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/` | Form page |
| `POST` | `/predict` | Submit form, returns prediction |
| `GET` | `/health` | Health check for monitoring |

---

## Tech Stack

- **Backend**: Flask, Python 3.11
- **ML**: scikit-learn, pandas, numpy
- **Server**: Gunicorn
- **Deploy**: Render

---

## License

MIT
