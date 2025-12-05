import os
import django
os.environ.setdefault('DJANGO_SETTINGS_MODULE', 'pina.settings')
django.setup()

from ml_engine.simulation import SimulationEngine

def test_nairobi():
    test_data = {
        'temperature': 20.0,
        'humidity': 65.0,
        'pressure': 1020.0,
        'wind_speed': 3.0,
        'precipitation': 3.0,
        'solar_radiation': 600.0,
        'cloud_cover': 50.0,
        'visibility': 25.0,
        'uv_index': 10.0,
        'season': 'Dry',
        'location_type': 'Urban'
    }
    
    simulator = SimulationEngine()
    result = simulator.run_single_prediction(3, test_data)  # Model ID 3
    print(f"Nairobi prediction: {result['prediction']:.2f} kWh")

if __name__ == '__main__':
    test_nairobi()