from rest_framework.decorators import api_view
from rest_framework.response import Response
from rest_framework import status
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import pandas as pd
import os
from .models import Dataset, TrainedModel, Simulation
from .training import MLTrainer
from .simulation import SimulationEngine

@api_view(['POST'])
def upload_dataset(request):
    if 'file' not in request.FILES:
        return Response({'error': 'No file provided'}, status=status.HTTP_400_BAD_REQUEST)
    
    file = request.FILES['file']
    name = request.data.get('name', file.name)
    target_column = request.data.get('target_column', '')
    
    # Save file
    file_path = os.path.join('data', file.name)
    path = default_storage.save(file_path, ContentFile(file.read()))
    
    # Read and analyze dataset
    df = pd.read_csv(path)
    features = df.columns.tolist()
    
    # Create dataset record
    dataset = Dataset.objects.create(
        name=name,
        file_path=path,
        features=features,
        target_column=target_column
    )
    
    return Response({
        'id': dataset.id,
        'name': dataset.name,
        'features': features,
        'shape': df.shape
    })

@api_view(['POST'])
def train_model(request):
    dataset_id = request.data.get('dataset_id')
    algorithm = request.data.get('algorithm', 'random_forest')
    task_type = request.data.get('task_type', 'regression')
    
    trainer = MLTrainer()
    try:
        trained_model, score = trainer.train_model(dataset_id, algorithm, task_type)
        return Response({
            'model_id': trained_model.id,
            'name': trained_model.name,
            'accuracy': score,
            'algorithm': algorithm
        })
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)

@api_view(['POST'])
def run_prediction(request):
    model_id = request.data.get('model_id')
    input_data = request.data.get('input_data')
    
    simulator = SimulationEngine()
    try:
        result = simulator.run_single_prediction(model_id, input_data)
        return Response(result)
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)

@api_view(['POST'])
def run_simulation(request):
    model_id = request.data.get('model_id')
    input_data_list = request.data.get('input_data_list')
    simulation_name = request.data.get('name', 'Simulation')
    
    simulator = SimulationEngine()
    try:
        simulation = simulator.run_batch_simulation(model_id, input_data_list, simulation_name)
        return Response({
            'simulation_id': simulation.id,
            'name': simulation.name,
            'results': simulation.results
        })
    except Exception as e:
        return Response({'error': str(e)}, status=status.HTTP_400_BAD_REQUEST)

@api_view(['GET'])
def list_datasets(request):
    datasets = Dataset.objects.all()
    return Response([{
        'id': d.id,
        'name': d.name,
        'features': d.features,
        'target_column': d.target_column,
        'created_at': d.created_at
    } for d in datasets])

@api_view(['GET'])
def list_models(request):
    models = TrainedModel.objects.all()
    return Response([{
        'id': m.id,
        'name': m.name,
        'algorithm': m.algorithm,
        'accuracy': m.accuracy,
        'dataset': m.dataset.name,
        'created_at': m.created_at
    } for m in models])