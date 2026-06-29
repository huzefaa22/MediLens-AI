# train_models.py
import os
import numpy as np
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier

# Create models directory if it doesn't exist
os.makedirs('models', exist_ok=True)

print("⏳ Step 1: Generating and training Tabular Disease Risk Model...")
# Simulate a standard heart disease/diabetes dataset structure
np.random.seed(42)
num_patients = 500
data = {
    'Age': np.random.randint(20, 80, size=num_patients),
    'Blood_Pressure': np.random.randint(90, 180, size=num_patients),
    'Cholesterol': np.random.randint(150, 400, size=num_patients),
    'Blood_Sugar': np.random.uniform(70, 200, size=num_patients),
    'Target': np.random.choice([0, 1], size=num_patients, p=[0.7, 0.3]) # 1 = Risk, 0 = Healthy
}
df = pd.DataFrame(data)

X = df.drop(columns=['Target'])
y = df['Target']

# Split and scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)

# Train Random Forest Classifier
ml_model = RandomForestClassifier(n_estimators=100, random_state=42)
ml_model.fit(X_train_scaled, y_train)

# Save ML model and scaler
joblib.dump(ml_model, 'models/disease_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')
print("✅ Disease Risk Model and Scaler saved successfully!")
print("\n🎉 Setup complete! Ready for deployment.")