import pandas as pd
import numpy as np
import joblib
from .models import TrainedModel, Simulation

class SimulationEngine:
    def __init__(self):
        pass
    
    def load_model(self, model_id):
        trained_model = TrainedModel.objects.get(id=model_id)
        model = joblib.load(trained_model.model_path)
        return trained_model, model
    
    def run_single_prediction(self, model_id, input_data):
        trained_model, model = self.load_model(model_id)
        
        # Convert input to DataFrame
        df = pd.DataFrame([input_data])
        
        # Make prediction
        prediction = model.predict(df)
        
        result = {
            'prediction': prediction[0] if len(prediction) == 1 else prediction.tolist(),
            'input': input_data,
            'model_info': {
                'name': trained_model.name,
                'algorithm': trained_model.algorithm,
                'accuracy': trained_model.accuracy
            }
        }
        
        return result
    
    def run_batch_simulation(self, model_id, input_data_list, simulation_name):
        trained_model, model = self.load_model(model_id)
        
        results = []
        for input_data in input_data_list:
            df = pd.DataFrame([input_data])
            prediction = model.predict(df)
            results.append({
                'input': input_data,
                'prediction': prediction[0] if len(prediction) == 1 else prediction.tolist()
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
            'mean_prediction': np.mean(predictions),
            'std_prediction': np.std(predictions),
            'min_prediction': np.min(predictions),
            'max_prediction': np.max(predictions)
        }