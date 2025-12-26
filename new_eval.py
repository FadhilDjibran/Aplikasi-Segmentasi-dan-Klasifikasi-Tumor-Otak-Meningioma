import os
import cv2
import joblib
import random
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                             ConfusionMatrixDisplay, roc_curve, auc, precision_recall_curve, average_precision_score)

# Import fungsi dari utils Anda
# Pastikan utils.py memiliki fungsi apply_watershed untuk visualisasi topografi
from utils import load_data, CATEGORIES, apply_watershed

# KONFIGURASI
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 
DATASET_PATH = os.path.join(BASE_DIR, "Dataset")      
TEST_DIR = os.path.join(DATASET_PATH, "Testing")
MODEL_PATH = os.path.join(BASE_DIR, "binary_tumor_knn.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "binary_scaler.pkl")

# Nama Fitur (Urutan harus sama dengan ekstraksi)
FEATURE_NAMES = [
    "Area", "Perimeter",            # Shape
    "Contrast", "Dissimilarity",    # GLCM
    "Homogeneity", "Energy",        # GLCM
    "Correlation",                  # GLCM
    "Mean Intensity", "Std Dev",    # Intensity
    "Skewness", "Kurtosis"          # Intensity Stats
]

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

def plot_watershed_topography(test_dir):
    """
    Memvisualisasikan Distance Transform sebagai Peta Topografi
    yang digunakan oleh algoritma Watershed.
    """
    # Ambil 1 gambar acak dari folder Meningioma
    target_folder = os.path.join(test_dir, "meningioma")
    if not os.path.exists(target_folder): return

    files = [f for f in os.listdir(target_folder) if f.endswith('.jpg')]
    if not files: return
    
    img_path = os.path.join(target_folder, random.choice(files))
    img = cv2.imread(img_path)
    img = cv2.resize(img, (256, 256))
    
    # Proses manual watershed step-by-step untuk visualisasi
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Distance Transform (Inilah "Topografi" bagi Watershed)
    dist_transform = cv2.distanceTransform(thresh, cv2.DIST_L2, 5)

    # Plotting
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    # Gambar Asli
    ax[0].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax[0].set_title(f"Citra Asli: {os.path.basename(img_path)}")
    ax[0].axis('off')

    # Contour Map (Topografi)
    # Kita gunakan distance transform karena Watershed bekerja dengan "membanjiri" topografi ini
    contour = ax[1].contourf(dist_transform, cmap='terrain', levels=20)
    fig.colorbar(contour, ax=ax[1], label='Jarak ke Background (Ketinggian)')
    ax[1].set_title("Peta Topografi Watershed (Distance Transform)")
    ax[1].axis('off')

    plt.suptitle("Visualisasi Topografi Watershed", fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # --- 1. LOAD MODEL & DATA ---
    print("1. Memuat Model dan Data...")
    if not os.path.exists(MODEL_PATH):
        print("Model tidak ditemukan.")
        exit()
        
    knn_model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    
    # Load Data Testing
    X_test, y_test = load_data(TEST_DIR)
    
    if len(X_test) == 0:
        print("Data testing kosong.")
        exit()

    # Scaling Data & Prediksi
    X_test_scaled = scaler.transform(X_test)
    y_pred = knn_model.predict(X_test_scaled)
    y_prob = knn_model.predict_proba(X_test_scaled) # Penting untuk ROC Curve

    # --- 2. EVALUASI TEKS ---
    print("\n" + "="*50)
    print(f" AKURASI MODEL: {accuracy_score(y_test, y_pred) * 100:.2f}%")
    print("="*50)
    
    print("\n[Classification Report]")
    print(classification_report(y_test, y_pred, target_names=CATEGORIES))

    cm = confusion_matrix(y_test, y_pred)
    specs = calculate_specificity(cm)
    
    print("\n[Analisis Spesifisitas]")
    for i, cat in enumerate(CATEGORIES):
        print(f" - {cat}: {specs[i]:.3f}")

    # --- 3. VISUALISASI GRAFIK ---
    sns.set_style("whitegrid") # Mengatur style plot agar cantik

    # A. Confusion Matrix (Heatmap)
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    
    # Heatmap Jumlah
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=CATEGORIES, yticklabels=CATEGORIES, ax=ax[0])
    ax[0].set_title('Confusion Matrix (Jumlah)')
    ax[0].set_xlabel('Prediksi')
    ax[0].set_ylabel('Aktual')

    # Heatmap Persentase
    cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    sns.heatmap(cm_norm, annot=True, fmt='.2%', cmap='Greens', xticklabels=CATEGORIES, yticklabels=CATEGORIES, ax=ax[1])
    ax[1].set_title('Confusion Matrix (Persentase)')
    ax[1].set_xlabel('Prediksi')
    ax[1].set_ylabel('Aktual')
    plt.show()

    # B. ROC Curve & Precision-Recall Curve
    # Kita ambil probabilitas kelas positif (1 = Notumor atau Meningioma tergantung urutan CATEGORIES)
    # Asumsi: CATEGORIES = ["meningioma", "notumor"], maka index 0 = Meningioma.
    # Kita plot untuk deteksi Meningioma (Kelas 0 vs Kelas 1)
    
    # ROC Curve butuh y_test biner (0 dan 1). 
    # Karena Meningioma index 0, kita anggap Meningioma sebagai "Positive Class" untuk kurva ini
    # Maka kita balik logikanya: y_test==0 adalah Positif(1), y_test==1 adalah Negatif(0)
    y_test_bin = (y_test == 0).astype(int) 
    y_prob_meningioma = y_prob[:, 0] # Probabilitas Meningioma

    fig, ax = plt.subplots(1, 2, figsize=(14, 6))

    # ROC Curve
    fpr, tpr, _ = roc_curve(y_test_bin, y_prob_meningioma)
    roc_auc = auc(fpr, tpr)
    
    ax[0].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.2f})')
    ax[0].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax[0].set_xlabel('False Positive Rate')
    ax[0].set_ylabel('True Positive Rate')
    ax[0].set_title('ROC Curve (Deteksi Meningioma)')
    ax[0].legend(loc="lower right")

    # Precision-Recall Curve
    precision, recall, _ = precision_recall_curve(y_test_bin, y_prob_meningioma)
    avg_precision = average_precision_score(y_test_bin, y_prob_meningioma)
    
    ax[1].plot(recall, precision, color='blue', lw=2, label=f'AP = {avg_precision:.2f}')
    ax[1].set_xlabel('Recall')
    ax[1].set_ylabel('Precision')
    ax[1].set_title('Precision-Recall Curve')
    ax[1].legend(loc="upper right")
    
    plt.tight_layout()
    plt.show()

    # C. Analisis Distribusi Fitur (Boxplot & Histogram)
    # Kita buat DataFrame dulu agar mudah di-plot dengan Seaborn
    df_features = pd.DataFrame(X_test_scaled, columns=FEATURE_NAMES)
    df_features['Label'] = [CATEGORIES[y] for y in y_test]

    # Boxplot Perbandingan (Z-Score Scaled)
    plt.figure(figsize=(14, 8))
    sns.boxplot(data=pd.melt(df_features, id_vars='Label'), x='value', y='variable', hue='Label', palette="Set2")
    plt.title("Perbandingan Distribusi Fitur (Z-Score Scaled)\nMeningioma vs No Tumor", fontsize=14)
    plt.xlabel("Nilai Z-Score (Standarisasi)")
    plt.ylabel("Fitur")
    plt.axvline(0, color='grey', linestyle='--', alpha=0.5)
    plt.legend(loc='lower right')
    plt.tight_layout()
    plt.show()

    # Histogram / Density Plot (KDE) untuk Intensitas
    # Fokus pada fitur "Mean Intensity" dan "Energy" (Contoh)
    fig, ax = plt.subplots(1, 2, figsize=(14, 5))
    
    sns.kdeplot(data=df_features, x="Mean Intensity", hue="Label", fill=True, ax=ax[0], palette="Set1")
    ax[0].set_title("Density Plot: Mean Intensity")
    
    sns.kdeplot(data=df_features, x="Energy", hue="Label", fill=True, ax=ax[1], palette="Set1")
    ax[1].set_title("Density Plot: Energy (GLCM)")
    
    plt.tight_layout()
    plt.show()

    # D. Visualisasi Topografi Watershed
    print("\nMembuat Visualisasi Topografi Watershed (Sample)...")
    plot_watershed_topography(TEST_DIR)

    print("\n--- Analisis Selesai ---")