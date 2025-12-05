import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'pina.settings')
django.setup()

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score, mean_absolute_error
import joblib
from ml_engine.models import Dataset, TrainedModel

def train_climate_model():
    print("Training climate model with all features...")
    
    # Load data
    df = pd.read_csv('data/climate_dataset.csv')
    
    # Encode categorical variables
    le_season = LabelEncoder()
    le_location = LabelEncoder()
    
    df['season_encoded'] = le_season.fit_transform(df['season'])
    df['location_encoded'] = le_location.fit_transform(df['location_type'])
    
    # Features (all columns except target)
    feature_cols = ['temperature', 'humidity', 'pressure', 'wind_speed', 
                   'precipitation', 'solar_radiation', 'cloud_cover', 
                   'visibility', 'uv_index', 'season_encoded', 'location_encoded']
    
    X = df[feature_cols]
    y = df['energy_consumption']
    
    # Split and train
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=200, random_state=42, max_depth=15)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    
    print(f"Model R² Score: {r2:.4f}")
    print(f"Mean Absolute Error: {mae:.4f}")
    
    # Save model and encoders
    model_path = 'models_storage/climate_model.joblib'
    joblib.dump({
        'model': model,
        'season_encoder': le_season,
        'location_encoder': le_location,
        'feature_columns': feature_cols
    }, model_path)
    
    # Create database records
    dataset, _ = Dataset.objects.get_or_create(
        name='Climate Dataset',
        defaults={
            'file_path': 'data/climate_dataset.csv',
            'features': list(df.columns),
            'target_column': 'energy_consumption'
        }
    )
    
    trained_model, _ = TrainedModel.objects.get_or_create(
        name='Climate Energy Model',
        defaults={
            'dataset': dataset,
            'model_path': model_path,
            'algorithm': 'random_forest',
            'accuracy': r2,
            'parameters': {
                'features': feature_cols,
                'categorical_features': ['season', 'location_type']
            }
        }
    )
    
    print(f"Climate model saved with ID: {trained_model.id}")
    return trained_model

if __name__ == '__main__':
    train_climate_model()