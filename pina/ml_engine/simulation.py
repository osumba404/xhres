import pandas as pd
import numpy as np
import joblib
from .models import TrainedModel, Simulation

class SimulationEngine:
    def __init__(self):
        pass
    
    def load_model(self, model_id):
        trained_model = TrainedModel.objects.get(id=model_id)
        model_data = joblib.load(trained_model.model_path)
        
        # Handle both old and new model formats
        if isinstance(model_data, dict):
            return trained_model, model_data
        else:
            return trained_model, {'model': model_data}
    
    def run_single_prediction(self, model_id, input_data):
        trained_model, model_data = self.load_model(model_id)
        model = model_data['model']
        
        # Handle categorical encoding if present
        processed_data = input_data.copy()
        if 'season_encoder' in model_data and 'season' in processed_data:
            processed_data['season_encoded'] = model_data['season_encoder'].transform([processed_data['season']])[0]
            del processed_data['season']
        
        if 'location_encoder' in model_data and 'location_type' in processed_data:
            processed_data['location_encoded'] = model_data['location_encoder'].transform([processed_data['location_type']])[0]
            del processed_data['location_type']
        
        # Convert to DataFrame with correct column order
        if 'feature_columns' in model_data:
            df = pd.DataFrame([processed_data])[model_data['feature_columns']]
        else:
            df = pd.DataFrame([processed_data])
        
        # Make prediction
        prediction = model.predict(df)
        
        # Convert numpy types to Python native types
        pred_value = prediction[0] if len(prediction) == 1 else prediction.tolist()
        if hasattr(pred_value, 'item'):
            pred_value = pred_value.item()
        
        result = {
            'prediction': float(pred_value),
            'input': input_data,
            'model_info': {
                'name': trained_model.name,
                'algorithm': trained_model.algorithm,
                'accuracy': float(trained_model.accuracy) if trained_model.accuracy else None
            }
        }
        
        return result
    
    def run_batch_simulation(self, model_id, input_data_list, simulation_name):
        trained_model, model_data = self.load_model(model_id)
        model = model_data['model']
        
        results = []
        for input_data in input_data_list:
            # Handle categorical encoding
            processed_data = input_data.copy()
            if 'season_encoder' in model_data and 'season' in processed_data:
                processed_data['season_encoded'] = model_data['season_encoder'].transform([processed_data['season']])[0]
                del processed_data['season']
            
            if 'location_encoder' in model_data and 'location_type' in processed_data:
                processed_data['location_encoded'] = model_data['location_encoder'].transform([processed_data['location_type']])[0]
                del processed_data['location_type']
            
            # Convert to DataFrame
            if 'feature_columns' in model_data:
                df = pd.DataFrame([processed_data])[model_data['feature_columns']]
            else:
                df = pd.DataFrame([processed_data])
            
            prediction = model.predict(df)
            pred_value = prediction[0] if len(prediction) == 1 else prediction.tolist()
            if hasattr(pred_value, 'item'):
                pred_value = pred_value.item()
            
            results.append({
                'input': input_data,
                'prediction': float(pred_value)
            })
        
        # Save simulation
        simulation = Simulation.objects.create(
            name=simulation_name,
            model=trained_model,
            input_data=input_data_list,
            results={'predictions': results, 'summary': self._generate_summary(results)}
        )
        
        return simulation
    
    def _generate_summary(self, results):
        predictions = [r['prediction'] for r in results]
        return {
            'total_predictions': len(predictions),
            'mean_prediction': float(np.mean(predictions)),
            'std_prediction': float(np.std(predictions)),
            'min_prediction': float(np.min(predictions)),
            'max_prediction': float(np.max(predictions))
        }