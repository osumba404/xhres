import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'pina.settings')
django.setup()

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import r2_score
import joblib
from ml_engine.models import Dataset, TrainedModel

def train_nairobi_model():
    df = pd.read_csv('data/nairobi_climate.csv')
    
    # Encode categorical
    le_season = LabelEncoder()
    le_location = LabelEncoder()
    df['season_encoded'] = le_season.fit_transform(df['season'])
    df['location_encoded'] = le_location.fit_transform(df['location_type'])
    
    feature_cols = ['temperature', 'humidity', 'pressure', 'wind_speed', 
                   'precipitation', 'solar_radiation', 'cloud_cover', 
                   'visibility', 'uv_index', 'season_encoded', 'location_encoded']
    
    X = df[feature_cols]
    y = df['energy_consumption']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    r2 = r2_score(y_test, model.predict(X_test))
    print(f"Nairobi Model R² Score: {r2:.4f}")
    
    model_path = 'models_storage/nairobi_model.joblib'
    joblib.dump({
        'model': model,
        'season_encoder': le_season,
        'location_encoder': le_location,
        'feature_columns': feature_cols
    }, model_path)
    
    dataset, _ = Dataset.objects.get_or_create(
        name='Nairobi Climate Dataset',
        defaults={
            'file_path': 'data/nairobi_climate.csv',
            'features': list(df.columns),
            'target_column': 'energy_consumption'
        }
    )
    
    trained_model, _ = TrainedModel.objects.get_or_create(
        name='Nairobi Energy Model',
        defaults={
            'dataset': dataset,
            'model_path': model_path,
            'algorithm': 'random_forest',
            'accuracy': r2,
            'parameters': {'features': feature_cols}
        }
    )
    
    print(f"Nairobi model saved with ID: {trained_model.id}")

if __name__ == '__main__':
    train_nairobi_model()