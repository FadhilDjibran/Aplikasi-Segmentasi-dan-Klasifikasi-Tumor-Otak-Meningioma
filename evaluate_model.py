import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, ConfusionMatrixDisplay
from utils import load_data, CATEGORIES 

# KONFIGURASI
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 
DATASET_PATH = os.path.join(BASE_DIR, "Dataset")      
TEST_DIR = os.path.join(DATASET_PATH, "Testing")
MODEL_PATH = os.path.join(BASE_DIR, "binary_tumor_knn.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "binary_scaler.pkl")

def calculate_specificity(cm):
    specificity_per_class = []
    for i in range(len(cm)):
        tp = cm[i, i]
        fp = cm[:, i].sum() - tp
        fn = cm[i, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
        specificity_per_class.append(specificity)
    return specificity_per_class

if __name__ == "__main__":
    # 1. Cek File Model
    if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
        print(f"Error: File model tidak ditemukan di:\n -> {MODEL_PATH}")
        print("Pastikan Anda sudah menjalankan training model!")
        exit()

    # 2. Load Model
    print(f"Memuat model binary...")
    try:
        knn_model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
    except Exception as e:
        print(f"Error load model: {e}. Harap training ulang.")
        exit()

    # 3. Load Data Testing
    print("\n--- DATA TESTING (Meningioma & Notumor) ---")
    X_test, y_test = load_data(TEST_DIR)
    
    if len(X_test) == 0:
        print("Error: Data testing kosong.")
        exit()

    # 4. Prediksi
    print("Melakukan Prediksi...")
    X_test_scaled = scaler.transform(X_test)
    y_pred = knn_model.predict(X_test_scaled)

    # 5. Evaluasi Utama
    accuracy = accuracy_score(y_test, y_pred)
    print("="*50)
    print(f"AKURASI MODEL (2 KELAS): {accuracy * 100:.2f}%")
    print("="*50)

    # 6. Classification Report
    print("\n[Laporan Klasifikasi Lengkap]")
    report_dict = classification_report(y_test, y_pred, target_names=CATEGORIES, output_dict=True)
    report_df = pd.DataFrame(report_dict).transpose()

    print(report_df[['precision', 'recall', 'f1-score', 'support']].round(3))

    # 7. Analisis Lanjutan
    cm = confusion_matrix(y_test, y_pred)
    specs = calculate_specificity(cm)
    
    print("\n[Analisis Diagnostik Medis]")
    print(f"{'Kategori':<15} | {'Sensitivitas':<15} | {'Spesifisitas':<15} | {'Jumlah Data':<12}")
    print("-" * 70)
    for i, cat in enumerate(CATEGORIES):
        recall = report_dict[cat]['recall']
        support_val = report_dict[cat]['support'] # Mengambil nilai support
        print(f"{cat:<15} | {recall:.3f}{' '*11} | {specs[i]:.3f}{' '*11} | {int(support_val):<12}")

    # 8. Visualisasi Matrix
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    disp_count = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CATEGORIES)
    disp_count.plot(cmap='Blues', values_format='d', ax=ax[0], colorbar=False)
    ax[0].set_title('Confusion Matrix (Jumlah Data)')
    
    cm_norm = confusion_matrix(y_test, y_pred, normalize='true')
    disp_norm = ConfusionMatrixDisplay(confusion_matrix=cm_norm, display_labels=CATEGORIES)
    disp_norm.plot(cmap='Greens', values_format='.2f', ax=ax[1], colorbar=False)
    ax[1].set_title('Confusion Matrix (Persentase %)')

    plt.tight_layout()
    plt.show()