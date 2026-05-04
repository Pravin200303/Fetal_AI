import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
import joblib
import os

def train_model():
    print("Loading dataset...")
    url = "https://raw.githubusercontent.com/yadav-deepak/fetal-health-prediction/main/fetal_health.csv"
    try:
        df = pd.read_csv(url)
    except Exception as e:
        print(f"Error loading dataset from URL: {e}")
        print("Generating synthetic dataset for demonstration purposes...")
        # Columns based on Fetal Health Classification dataset
        cols = [
            'baseline value', 'accelerations', 'fetal_movement', 'uterine_contractions', 
            'light_decelerations', 'severe_decelerations', 'prolongued_decelerations', 
            'abnormal_short_term_variability', 'mean_value_of_short_term_variability', 
            'percentage_of_time_with_abnormal_long_term_variability', 'mean_value_of_long_term_variability', 
            'histogram_width', 'histogram_min', 'histogram_max', 'histogram_number_of_peaks', 
            'histogram_number_of_zeroes', 'histogram_mode', 'histogram_mean', 'histogram_median', 
            'histogram_variance', 'histogram_tendency', 'fetal_health'
        ]
        data = np.random.rand(2126, len(cols))
        df = pd.DataFrame(data, columns=cols)
        # Scale some values to realistic ranges
        df['baseline value'] = df['baseline value'] * 40 + 110
        df['fetal_health'] = np.random.choice([1, 2, 3], size=2126, p=[0.7, 0.2, 0.1])

    print("Preprocessing data...")
    X = df.drop('fetal_health', axis=1)
    y = df['fetal_health']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print("Training Random Forest model...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"Accuracy: {accuracy_score(y_test, y_pred)}")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    print("Saving model to model.pkl...")
    joblib.dump(model, '../model.pkl')
    print("Model saved successfully.")

if __name__ == "__main__":
    train_model()
