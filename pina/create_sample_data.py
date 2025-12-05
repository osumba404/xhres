import pandas as pd
import numpy as np

# Create sample dataset
np.random.seed(42)
n_samples = 1000

data = {
    'feature1': np.random.normal(50, 15, n_samples),
    'feature2': np.random.uniform(0, 100, n_samples),
    'feature3': np.random.exponential(2, n_samples),
    'category': np.random.choice(['A', 'B', 'C'], n_samples)
}

# Create target variable
data['target'] = (data['feature1'] * 0.5 + 
                 data['feature2'] * 0.3 + 
                 data['feature3'] * 0.2 + 
                 np.random.normal(0, 5, n_samples))

df = pd.DataFrame(data)
df.to_csv('data/sample_dataset.csv', index=False)
print("Sample dataset created: data/sample_dataset.csv")