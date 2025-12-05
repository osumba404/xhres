import requests
import json

BASE_URL = 'http://localhost:8000/api/ml'

def example_workflow():
    print("=== ML Training and Simulation Workflow ===\n")
    
    # 1. Upload dataset
    print("1. Uploading dataset...")
    with open('data/sample_dataset.csv', 'rb') as f:
        files = {'file': f}
        data = {
            'name': 'Sample Dataset',
            'target_column': 'target'
        }
        response = requests.post(f'{BASE_URL}/upload-dataset/', files=files, data=data)
        dataset_info = response.json()
        print(f"Dataset uploaded: {dataset_info}")
    
    dataset_id = dataset_info['id']
    
    # 2. Train model
    print("\n2. Training model...")
    train_data = {
        'dataset_id': dataset_id,
        'algorithm': 'random_forest',
        'task_type': 'regression'
    }
    response = requests.post(f'{BASE_URL}/train-model/', json=train_data)
    model_info = response.json()
    print(f"Model trained: {model_info}")
    
    model_id = model_info['model_id']
    
    # 3. Single prediction
    print("\n3. Running single prediction...")
    prediction_data = {
        'model_id': model_id,
        'input_data': {
            'feature1': 45.0,
            'feature2': 75.0,
            'feature3': 2.5,
            'category': 'A'
        }
    }
    response = requests.post(f'{BASE_URL}/predict/', json=prediction_data)
    prediction_result = response.json()
    print(f"Prediction: {prediction_result}")
    
    # 4. Batch simulation
    print("\n4. Running batch simulation...")
    simulation_data = {
        'model_id': model_id,
        'name': 'Test Simulation',
        'input_data_list': [
            {'feature1': 40, 'feature2': 60, 'feature3': 1.5, 'category': 'A'},
            {'feature1': 55, 'feature2': 80, 'feature3': 3.0, 'category': 'B'},
            {'feature1': 35, 'feature2': 90, 'feature3': 2.0, 'category': 'C'}
        ]
    }
    response = requests.post(f'{BASE_URL}/simulate/', json=simulation_data)
    simulation_result = response.json()
    print(f"Simulation results: {json.dumps(simulation_result, indent=2)}")

if __name__ == '__main__':
    example_workflow()