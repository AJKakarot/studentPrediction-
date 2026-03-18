# Student Performance Prediction

A complete end-to-end machine learning web application that predicts whether a student will pass or fail based on study time, attendance, and previous marks. Deployable on [Render](https://render.com).

## Project Structure

```
project/
├── app.py              # Flask web application
├── train_model.py      # ML training script
├── generate_data.py    # Synthetic data generator (optional)
├── model.pkl           # Trained model (created after training)
├── requirements.txt    # Python dependencies
├── runtime.txt         # Python version for Render
├── render.yaml         # Render deployment config
├── data/
│   └── student_data.csv    # Training dataset
├── templates/
│   └── index.html      # Web form UI
└── README.md           # This file
```

## Features

- **ML Models**: Logistic Regression and Random Forest
- **Preprocessing**: Missing value handling, categorical encoding, feature selection
- **Evaluation**: Accuracy, Confusion Matrix, Precision, Recall, F1-score
- **Web Form**: Input study time, attendance %, previous marks
- **Prediction**: Pass/Fail outcome with confidence score

## Running Locally

### 1. Create a virtual environment (recommended)

```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Generate dataset (optional - data/student_data.csv already included)

```bash
python generate_data.py
```

### 4. Train the model

```bash
python train_model.py
```

This will:
- Load data from `data/student_data.csv`
- Preprocess and split data
- Train Logistic Regression and Random Forest
- Evaluate both models and save the best one to `model.pkl`

### 5. Run the web application

```bash
# Development server
python app.py

# Or with gunicorn (production)
gunicorn app:app
```

Open http://localhost:5000 in your browser.

## Deploying on Render

### Option A: Using render.yaml (Blueprint)

1. Push your code to GitHub
2. Go to [Render Dashboard](https://dashboard.render.com)
3. Click **New** → **Blueprint**
4. Connect your repository
5. Render will use `render.yaml` for configuration

### Option B: Manual setup

1. Push your code to GitHub
2. Create a new **Web Service** on Render
3. Connect your repository
4. Configure:
   - **Environment**: Python 3
   - **Build Command**: `pip install -r requirements.txt && python train_model.py`
   - **Start Command**: `gunicorn app:app --bind 0.0.0.0:$PORT`
   - **Instance Type**: Free (or paid for production)

### Render Requirements

- The build command trains the model during deployment
- `model.pkl` is created in the build step
- `data/student_data.csv` must be committed to the repo
- The app uses `PORT` environment variable (set automatically by Render)

## Input Fields

| Field | Range | Description |
|-------|-------|-------------|
| Study Time | 1-4 | 1=&lt;2h, 2=2-5h, 3=5-10h, 4=&gt;10h per week |
| Attendance | 0-100% | Percentage of classes attended |
| Previous Marks | 0-20 | Average of prior exam scores |

## API Endpoints

- `GET /` - Main form page
- `POST /predict` - Submit form, returns prediction
- `GET /health` - Health check (for monitoring)

## License

MIT
# studentPrediction-
# studentPrediction-
