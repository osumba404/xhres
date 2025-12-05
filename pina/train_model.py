import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'pina.settings')
django.setup()

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import joblib
from ml_engine.models import Dataset, TrainedModel

def train_dashboard_model():
    print("Training model for dashboard...")
    
    # Load data
    df = pd.read_csv('data/sample_dataset.csv')
    X = df[['feature1', 'feature2', 'feature3']]
    y = df['target']
    
    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    print(f"Model R² Score: {r2:.4f}")
    
    # Save model
    model_path = 'models_storage/dashboard_model.joblib'
    joblib.dump(model, model_path)
    
    # Create database records
    dataset, _ = Dataset.objects.get_or_create(
        name='Dashboard Dataset',
        defaults={
            'file_path': 'data/sample_dataset.csv',
            'features': ['feature1', 'feature2', 'feature3'],
            'target_column': 'target'
        }
    )
    
    trained_model, _ = TrainedModel.objects.get_or_create(
        name='Dashboard Model',
        defaults={
            'dataset': dataset,
            'model_path': model_path,
            'algorithm': 'random_forest',
            'accuracy': r2,
            'parameters': {'features': ['feature1', 'feature2', 'feature3']}
        }
    )
    
    print(f"Model saved with ID: {trained_model.id}")
    return trained_model

if __name__ == '__main__':
    train_dashboard_model()