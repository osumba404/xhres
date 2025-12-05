import pandas as pd
import numpy as np

# Create Nairobi-specific climate dataset
np.random.seed(42)
n_samples = 1000

# Nairobi climate characteristics
data = {
    'temperature': np.random.normal(20, 4, n_samples),  # 16-24°C typical range
    'humidity': np.random.normal(65, 15, n_samples),    # 50-80% typical
    'pressure': np.random.normal(1020, 8, n_samples),  # Higher altitude
    'wind_speed': np.random.exponential(3, n_samples), # Generally low
    'precipitation': np.random.exponential(3, n_samples), # Seasonal
    'solar_radiation': np.random.uniform(200, 800, n_samples), # Equatorial
    'cloud_cover': np.random.uniform(20, 80, n_samples),
    'visibility': np.random.uniform(10, 40, n_samples),
    'uv_index': np.random.uniform(8, 12, n_samples),   # High UV near equator
    'season': np.random.choice(['Dry', 'Long_Rains', 'Short_Rains'], n_samples),
    'location_type': np.random.choice(['Urban', 'Suburban', 'Industrial'], n_samples)
}

# Nairobi energy consumption model
data['energy_consumption'] = (
    (data['temperature'] - 20) * 1.2 +  # Cooling/heating needs
    data['humidity'] * 0.1 +
    (1020 - data['pressure']) * 0.3 +
    data['solar_radiation'] * 0.002 +
    data['cloud_cover'] * 0.05 +
    np.where(data['season'] == 'Dry', 2, 0) +
    np.where(data['location_type'] == 'Industrial', 5, 0) +
    np.random.normal(15, 3, n_samples)  # Base consumption
)

df = pd.DataFrame(data)
df.to_csv('data/nairobi_climate.csv', index=False)
print("Nairobi climate dataset created")
print(f"Shape: {df.shape}")
print(f"Energy range: {df['energy_consumption'].min():.1f} - {df['energy_consumption'].max():.1f} kWh")