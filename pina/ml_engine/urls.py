from django.urls import path
from . import views

urlpatterns = [
    path('', views.dashboard, name='dashboard'),
    path('simulation/', views.simulation_interface, name='simulation'),
    path('upload-dataset/', views.upload_dataset, name='upload_dataset'),
    path('train-model/', views.train_model, name='train_model'),
    path('predict/', views.run_prediction, name='run_prediction'),
    path('simulate/', views.run_simulation, name='run_simulation'),
    path('datasets/', views.list_datasets, name='list_datasets'),
    path('models/', views.list_models, name='list_models'),
]