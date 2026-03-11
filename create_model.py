import joblib
from sklearn.cluster import KMeans
import numpy as np
import os

os.makedirs("final_model", exist_ok=True)

# 21 features to match your form
X = np.random.rand(200,21)

model = KMeans(n_clusters=3)
model.fit(X)

joblib.dump(model, "final_model/model.pkl")

print("Model created successfully")