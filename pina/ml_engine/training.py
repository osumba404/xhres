import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error, r2_score
import joblib
import os
from django.conf import settings
from .models import Dataset, TrainedModel

class MLTrainer:
    def __init__(self):
        self.models = {
            'regression': {
                'linear': LinearRegression(),
                'random_forest': RandomForestRegressor(n_estimators=100, random_state=42)
            },
            'classification': {
                'logistic': LogisticRegression(random_state=42),
                'random_forest': RandomForestClassifier(n_estimators=100, random_state=42)
            }
        }
    
    def load_dataset(self, dataset_id):
        dataset = Dataset.objects.get(id=dataset_id)
        df = pd.read_csv(dataset.file_path)
        return dataset, df
    
    def train_model(self, dataset_id, algorithm, task_type='regression'):
        dataset, df = self.load_dataset(dataset_id)
        
        # Prepare features and target
        X = df.drop(columns=[dataset.target_column])
        y = df[dataset.target_column]
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Select model
        model = self.models[task_type][algorithm]
        
        # Train
        model.fit(X_train, y_train)
        
        # Evaluate
        y_pred = model.predict(X_test)
        if task_type == 'classification':
            score = accuracy_score(y_test, y_pred)
        else:
            score = r2_score(y_test, y_pred)
        
        # Save model
        model_filename = f"{dataset.name}_{algorithm}_{task_type}.joblib"
        model_path = os.path.join('models_storage', model_filename)
        joblib.dump(model, model_path)
        
        # Create TrainedModel record
        trained_model = TrainedModel.objects.create(
            name=f"{dataset.name}_{algorithm}",
            dataset=dataset,
            model_path=model_path,
            algorithm=algorithm,
            accuracy=score,
            parameters={'task_type': task_type, 'features': list(X.columns)}
        )
        
        return trained_model, score