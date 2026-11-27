import os
import pickle
import numpy as np
import pandas as pd
from scipy.stats import pearsonr
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.tree import DecisionTreeRegressor
from lightgbm import LGBMRegressor
from xgboost import XGBRegressor

# 1. Load Dataset
df = pd.read_csv('dataset/Data_Tanaman_Padi_Sumatera_version_1.csv')

# 2. Preprocessing
le = LabelEncoder()
df['Provinsi_Encoded'] = le.fit_transform(df['Provinsi'])

features = ['Provinsi_Encoded', 'Tahun', 'Luas Panen', 'Curah hujan', 'Kelembapan', 'Suhu rata-rata']
target = 'Produksi'

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. Inisialisasi 6 Algoritma sesuai Notebook
models = {
    'Decision Tree': DecisionTreeRegressor(random_state=42),
    'KNN': KNeighborsRegressor(n_neighbors=5),
    'MLP': MLPRegressor(hidden_layer_sizes=(100, 50), max_iter=1000, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
    'XGBoost': XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42),
    'LightGBM': LGBMRegressor(n_estimators=100, learning_rate=0.1, random_state=42, verbose=-1)
}

results = []
best_r2 = -np.inf
best_model = None
best_model_name = ""

# 4. Training & Evaluasi
for name, model in models.items():
    # Gunakan data ter-scaling untuk KNN dan MLP
    if name in ['KNN', 'MLP']:
        model.fit(X_train_scaled, y_train)
        y_pred = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    corr, _ = pearsonr(y_test, y_pred)
    
    results.append({
        'Model': name,
        'MAE': round(mae, 2),
        'RMSE': round(rmse, 2),
        'R2': round(r2, 4),
        'Pearson_r': round(corr, 4)
    })
    
    if r2 > best_r2:
        best_r2 = r2
        best_model = model
        best_model_name = name

results_df = pd.DataFrame(results).sort_values(by='R2', ascending=False)
print("=== HASIL EVALUASI MODEL ===")
print(results_df.to_string(index=False))
print(f"\nModel Terbaik: {best_model_name} (R2 = {best_r2:.4f})")

# 5. Simpan Model Terbaik & Artefak Preprocessing
os.makedirs('model', exist_ok=True)
with open('model/best_model.pkl', 'wb') as f:
    pickle.dump({'model': best_model, 'name': best_model_name}, f)

with open('model/label_encoder.pkl', 'wb') as f:
    pickle.dump(le, f)

with open('model/scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)

print("Artefak model berhasil disimpan di folder 'model/'.")