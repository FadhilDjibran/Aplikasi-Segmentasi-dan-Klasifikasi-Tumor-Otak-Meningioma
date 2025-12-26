import os
import time
import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from utils import load_data, CATEGORIES 

# KONFIGURASI
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 
DATASET_PATH = os.path.join(BASE_DIR, "dataset") 
TRAIN_DIR = os.path.join(DATASET_PATH, "Training")
TEST_DIR = os.path.join(DATASET_PATH, "Testing")

# Nama file output
MODEL_FILENAME = "binary_tumor_knn.pkl"
SCALER_FILENAME = "binary_scaler.pkl"
MODEL_PATH = os.path.join(BASE_DIR, MODEL_FILENAME)
SCALER_PATH = os.path.join(BASE_DIR, SCALER_FILENAME)

if __name__ == "__main__":
    start_time = time.time()
    print("   TRAINING MODEL DETEKSI MENINGIOMA   ")

    # 1. Load Training Data
    print("1. Memuat data training.....")
    X_train, y_train = load_data(TRAIN_DIR)
    if len(X_train) == 0:
        print("\n[ERROR] Data training tidak ditemukan")
        exit()
        
    print(f"   -> Total data Latih: {len(X_train)}")
    print(f"   -> Distribusi Label data: {np.bincount(y_train)}") 

    # 2. Feature Scaling
    print("\n2. Scaling")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    print("   -> Data latih berhasil dinormalisasi.")

    # 3. Training Model
    k = 3
    print(f"\n3. Pelatihan model KNN dengan k={k}")
    
    knn_model = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn_model.fit(X_train_scaled, y_train)
    
    print("   -> Model berhasil dilatih.")

    # 4. Simpan Model & Scaler
    print("\n--- 4. MENYIMPAN HASIL ---")
    joblib.dump(knn_model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    
    end_time = time.time()
    duration = end_time - start_time
    
    print(f"   Model disimpan ke: '{MODEL_FILENAME}'")
    print(f"   Scaler disimpan ke: '{SCALER_FILENAME}'")
    print(f"   Total Waktu Training: {duration:.2f} detik")