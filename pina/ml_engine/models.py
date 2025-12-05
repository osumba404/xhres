from django.db import models
import json

class Dataset(models.Model):
    name = models.CharField(max_length=200)
    file_path = models.CharField(max_length=500)
    created_at = models.DateTimeField(auto_now_add=True)
    features = models.JSONField(default=list)
    target_column = models.CharField(max_length=100, blank=True)
    
    def __str__(self):
        return self.name

class TrainedModel(models.Model):
    name = models.CharField(max_length=200)
    dataset = models.ForeignKey(Dataset, on_delete=models.CASCADE)
    model_path = models.CharField(max_length=500)
    algorithm = models.CharField(max_length=100)
    accuracy = models.FloatField(null=True, blank=True)
    parameters = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return f"{self.name} ({self.algorithm})"

class Simulation(models.Model):
    name = models.CharField(max_length=200)
    model = models.ForeignKey(TrainedModel, on_delete=models.CASCADE)
    input_data = models.JSONField()
    results = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)
    
    def __str__(self):
        return self.name