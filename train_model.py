"""
Student Performance Prediction - Model Training Script
======================================================
This script:
1. Loads/generates student performance data
2. Preprocesses data (missing values, encoding, feature selection)
3. Trains Logistic Regression and Random Forest models
4. Evaluates models (accuracy, confusion matrix, precision, recall, F1)
5. Saves the best model using pickle
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, confusion_matrix, precision_score,
    recall_score, f1_score, classification_report
)
from sklearn.feature_selection import SelectKBest, f_classif

# =============================================================================
# 1. DATA LOADING
# =============================================================================

def load_dataset():
    """
    Load student performance dataset.
    Tries to load from data/student_data.csv first.
    If not found, downloads from UCI or generates synthetic data.
    """
    data_path = os.path.join(os.path.dirname(__file__), 'data', 'student_data.csv')
    
    if os.path.exists(data_path):
        print("Loading dataset from local file...")
        df = pd.read_csv(data_path)
        return df
    
    # Try to download from UCI Machine Learning Repository
    try:
        url = "https://raw.githubusercontent.com/rashida048/Datasets/master/student-mat.csv"
        # Alternative URLs to try
        urls = [
            "https://raw.githubusercontent.com/kb22/Student-Performance-Prediction/master/student-mat.csv",
            "https://archive.ics.uci.edu/ml/machine-learning-databases/00320/student-mat.csv"
        ]
        
        for url in urls:
            try:
                df = pd.read_csv(url, sep=';')
                print(f"Downloaded dataset from {url}")
                # Save for future use
                os.makedirs(os.path.dirname(data_path), exist_ok=True)
                df.to_csv(data_path, index=False)
                return df
            except Exception:
                continue
    except Exception as e:
        print(f"Download failed: {e}")
    
    # Fallback: Generate synthetic student performance data
    print("Generating synthetic dataset...")
    np.random.seed(42)
    n_samples = 500
    
    # Features: study_time (1-4), attendance_pct (0-100), prev_marks (0-20)
    study_time = np.random.randint(1, 5, n_samples)
    attendance_pct = np.clip(np.random.normal(85, 15, n_samples), 0, 100)
    prev_marks = np.clip(np.random.normal(12, 4, n_samples), 0, 20)
    
    # Target: pass (1) if weighted score > threshold, else fail (0)
    # Higher study time, attendance, and prev marks -> more likely to pass
    score = (study_time * 5 + attendance_pct * 0.15 + prev_marks * 1.5)
    target = (score > 20).astype(int)
    
    # Add some noise
    target = np.where(np.random.random(n_samples) < 0.1, 1 - target, target)
    
    df = pd.DataFrame({
        'study_time': study_time,
        'attendance_pct': attendance_pct,
        'prev_marks': prev_marks,
        'passed': target
    })
    
    os.makedirs(os.path.dirname(data_path), exist_ok=True)
    df.to_csv(data_path, index=False)
    return df


def prepare_uci_data(df):
    """
    Prepare UCI student dataset format for our model.
    Maps: studytime, absences->attendance, G1+G2->prev_marks, G3->passed
    """
    if 'studytime' in df.columns and 'G3' in df.columns:
        # Create attendance from absences (assume 90 total classes, 0-100 scale)
        if 'absences' in df.columns:
            df['attendance_pct'] = np.clip(100 - (df['absences'] / 90) * 100, 0, 100)
        else:
            df['attendance_pct'] = np.random.uniform(70, 100, len(df))
        
        # Previous marks as average of G1 and G2
        if 'G1' in df.columns and 'G2' in df.columns:
            df['prev_marks'] = (df['G1'] + df['G2']) / 2
        elif 'G1' in df.columns:
            df['prev_marks'] = df['G1']
        else:
            df['prev_marks'] = np.random.uniform(8, 16, len(df))
        
        # Study time
        df['study_time'] = df['studytime'] if 'studytime' in df.columns else np.random.randint(1, 5, len(df))
        
        # Pass/Fail: G3 >= 10 is typically pass in Portuguese grading
        df['passed'] = (df['G3'] >= 10).astype(int)
        
        return df[['study_time', 'attendance_pct', 'prev_marks', 'passed']]
    
    return df


# =============================================================================
# 2. DATA PREPROCESSING
# =============================================================================

def preprocess_data(df):
    """
    Preprocess the dataset:
    - Handle missing values
    - Encode categorical variables (if any)
    - Feature selection
    """
    # Handle missing values - fill with median for numeric columns
    for col in df.select_dtypes(include=[np.number]).columns:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    
    # Encode categorical variables
    label_encoders = {}
    for col in df.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        label_encoders[col] = le
    
    # Ensure we have the right columns for our model
    feature_cols = ['study_time', 'attendance_pct', 'prev_marks']
    target_col = 'passed'
    
    # Filter to available columns
    available_features = [c for c in feature_cols if c in df.columns]
    if not available_features:
        available_features = df.select_dtypes(include=[np.number]).columns.drop(target_col, errors='ignore').tolist()
    
    X = df[available_features].copy()
    y = df[target_col] if target_col in df.columns else df.iloc[:, -1]
    
    # Feature selection using SelectKBest (if we have more than 3 features)
    if len(available_features) > 3:
        selector = SelectKBest(score_func=f_classif, k=min(10, len(available_features)))
        X_selected = selector.fit_transform(X, y)
        selected_mask = selector.get_support()
        selected_features = [f for f, m in zip(available_features, selected_mask) if m]
        X = pd.DataFrame(X_selected, columns=selected_features)
    else:
        selected_features = available_features
    
    return X, y, selected_features, label_encoders


# =============================================================================
# 3. MODEL TRAINING & EVALUATION
# =============================================================================

def train_and_evaluate(X_train, X_test, y_train, y_test):
    """
    Train Logistic Regression and Random Forest, evaluate both, return best model.
    """
    # Scale features for Logistic Regression
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
        'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42)
    }
    
    best_model = None
    best_score = 0
    best_name = ''
    results = {}
    
    for name, model in models.items():
        print(f"\n{'='*60}")
        print(f"Training {name}...")
        print('='*60)
        
        # Use scaled data for Logistic Regression
        if 'Logistic' in name:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
        
        # Evaluation metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        
        print(f"\nAccuracy:  {accuracy:.4f}")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"\nConfusion Matrix:\n{confusion_matrix(y_test, y_pred)}")
        print(f"\nClassification Report:\n{classification_report(y_test, y_pred, target_names=['Fail', 'Pass'], zero_division=0)}")
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'use_scaler': 'Logistic' in name,
            'y_pred': y_pred
        }
        
        if accuracy > best_score:
            best_score = accuracy
            best_model = model
            best_name = name
    
    return best_model, best_name, scaler, results


# =============================================================================
# 4. MAIN EXECUTION
# =============================================================================

def main():
    print("Student Performance Prediction - Model Training")
    print("="*60)
    
    # Load data
    df = load_dataset()
    
    # Prepare data if UCI format
    if 'studytime' in df.columns or 'G3' in df.columns:
        df = prepare_uci_data(df)
    elif 'study_time' not in df.columns and 'studytime' in df.columns:
        df = df.rename(columns={'studytime': 'study_time'})
    
    # Ensure we have required columns
    required = ['study_time', 'attendance_pct', 'prev_marks', 'passed']
    if not all(c in df.columns for c in required):
        # Generate synthetic data if columns don't match
        print("Generating synthetic dataset (columns mismatch)...")
        np.random.seed(42)
        n_samples = 500
        study_time = np.random.randint(1, 5, n_samples)
        attendance_pct = np.clip(np.random.normal(85, 15, n_samples), 0, 100)
        prev_marks = np.clip(np.random.normal(12, 4, n_samples), 0, 20)
        score = (study_time * 5 + attendance_pct * 0.15 + prev_marks * 1.5)
        target = (score > 20).astype(int)
        target = np.where(np.random.random(n_samples) < 0.1, 1 - target, target)
        df = pd.DataFrame({
            'study_time': study_time, 'attendance_pct': attendance_pct,
            'prev_marks': prev_marks, 'passed': target
        })
    
    # Preprocess
    X, y, feature_names, _ = preprocess_data(df)
    print(f"\nFeatures used: {feature_names}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train and evaluate models
    best_model, best_name, scaler, results = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )
    
    print(f"\n{'='*60}")
    print(f"Best Model: {best_name} (Accuracy: {results[best_name]['accuracy']:.4f})")
    print('='*60)
    
    # Save the best model and preprocessing artifacts
    model_dir = os.path.dirname(__file__)
    
    model_data = {
        'model': best_model,
        'scaler': scaler,
        'feature_names': feature_names,
        'use_scaler': results[best_name]['use_scaler']
    }
    
    model_path = os.path.join(model_dir, 'model.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\nModel saved to {model_path}")
    print("Training complete!")


if __name__ == '__main__':
    main()
