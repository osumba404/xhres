import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'pina.settings')
django.setup()

from ml_engine.simulation import SimulationEngine
from ml_engine.models import TrainedModel

def test_model():
    # Get the climate model
    try:
        model = TrainedModel.objects.get(name='Climate Energy Model')
        print(f"Found model: {model.name} (ID: {model.id})")
        
        # Test data
        test_data = {
            'temperature': 25.0,
            'humidity': 60.0,
            'pressure': 1013.0,
            'wind_speed': 5.0,
            'precipitation': 2.0,
            'solar_radiation': 500.0,
            'cloud_cover': 50.0,
            'visibility': 25.0,
            'uv_index': 6.0,
            'season': 'Summer',
            'location_type': 'Urban'
        }
        
        print(f"Test data: {test_data}")
        
        # Run prediction
        simulator = SimulationEngine()
        result = simulator.run_single_prediction(model.id, test_data)
        
        print(f"Prediction result: {result}")
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == '__main__':
    test_model()