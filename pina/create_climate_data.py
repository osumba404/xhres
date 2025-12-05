import pandas as pd
import numpy as np

# Create comprehensive climate dataset
np.random.seed(42)
n_samples = 1000

# Climate features
data = {
    'temperature': np.random.normal(25, 8, n_samples),  # Celsius
    'humidity': np.random.uniform(30, 90, n_samples),   # Percentage
    'pressure': np.random.normal(1013, 15, n_samples), # hPa
    'wind_speed': np.random.exponential(5, n_samples), # km/h
    'precipitation': np.random.exponential(2, n_samples), # mm
    'solar_radiation': np.random.uniform(0, 1000, n_samples), # W/m²
    'cloud_cover': np.random.uniform(0, 100, n_samples), # Percentage
    'visibility': np.random.uniform(1, 50, n_samples),  # km
    'uv_index': np.random.uniform(0, 12, n_samples),
    'season': np.random.choice(['Spring', 'Summer', 'Autumn', 'Winter'], n_samples),
    'location_type': np.random.choice(['Urban', 'Rural', 'Coastal'], n_samples)
}

# Create target variable (energy consumption based on climate)
data['energy_consumption'] = (
    data['temperature'] * 0.3 +
    data['humidity'] * 0.2 +
    (data['pressure'] - 1013) * 0.1 +
    data['wind_speed'] * 0.15 +
    data['solar_radiation'] * 0.001 +
    data['cloud_cover'] * 0.05 +
    np.random.normal(0, 5, n_samples)
)

df = pd.DataFrame(data)
df.to_csv('data/climate_dataset.csv', index=False)
print("Climate dataset created: data/climate_dataset.csv")
print(f"Dataset shape: {df.shape}")
print(f"Columns: {list(df.columns)}")