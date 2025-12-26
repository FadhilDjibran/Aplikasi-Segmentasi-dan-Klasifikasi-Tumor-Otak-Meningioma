import pandas as pd
import os
import numpy as np
import time

# Import fungsi ekstraksi fitur dari utils.py
from utils import extract_features, CATEGORIES

# --- KONFIGURASI PATH ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Pastikan path ini sesuai dengan struktur folder Anda
TRAIN_DIR = os.path.join(BASE_DIR, "dataset", "Training")

# Nama Fitur (11 Fitur)
COLUMN_NAMES = [
    "Area", "Perimeter",            # Shape
    "Contrast", "Dissimilarity",    # GLCM
    "Homogeneity", "Energy",        # GLCM
    "Correlation",                  # GLCM
    "Mean Intensity", "Std Dev",    # Intensity
    "Skewness", "Kurtosis"          # Intensity Stats
]

def generate_average_tables():
    print("--- MEMULAI PENGHITUNGAN RATA-RATA FITUR DATASET ---")
    print(f"Sumber Data: {TRAIN_DIR}\n")

    all_data = []
    
    # 1. ITERASI DATA (Looping semua gambar)
    start_time = time.time()
    total_images = 0
    
    # Kategori: meningioma & notumor
    # Pastikan nama folder di harddisk sama persis (case-sensitive)
    # Biasanya: "meningioma" dan "notumor" (sesuai CATEGORIES di utils)
    
    for category in CATEGORIES:
        folder_path = os.path.join(TRAIN_DIR, category)
        
        if not os.path.exists(folder_path):
            print(f"[WARNING] Folder tidak ditemukan: {folder_path}")
            continue
            
        print(f" -> Memproses kategori '{category}'...")
        files = os.listdir(folder_path)
        count = 0
        
        for file_name in files:
            # Filter hanya file gambar
            if not (file_name.lower().endswith(('.jpg', '.jpeg', '.png'))):
                continue
                
            img_path = os.path.join(folder_path, file_name)
            
            # Ekstraksi Fitur
            # extract_features mengembalikan np.array 11 elemen
            feats = extract_features(img_path)
            
            # Validasi (jika gambar rusak/hitam semua, extract_features mungkin return None/0)
            if feats is not None and len(feats) == 11 and np.count_nonzero(feats) > 0:
                # Simpan fitur beserta labelnya
                row = list(feats) + [category] # Tambahkan label di kolom terakhir
                all_data.append(row)
                count += 1
            
        print(f"    Selesai. {count} gambar berhasil diproses.")
        total_images += count

    print(f"\nTotal Gambar Diproses: {total_images}")
    print(f"Waktu Proses: {time.time() - start_time:.2f} detik")
    print("-" * 60)

    # 2. MEMBUAT DATAFRAME
    if not all_data:
        print("[ERROR] Tidak ada data yang berhasil diekstrak.")
        return

    # Buat DataFrame Pandas
    df = pd.DataFrame(all_data, columns=COLUMN_NAMES + ["Label"])

    # 3. MENGHITUNG RATA-RATA
    # Agar tampilan rapi, kita set format float
    pd.options.display.float_format = '{:.5f}'.format

    # A. Rata-rata SEMUA DATA
    # Kita drop kolom 'Label' dulu karena string tidak bisa dirata-rata
    mean_all = df.drop(columns=["Label"]).mean()
    df_all = pd.DataFrame(mean_all, columns=["Rata-rata SEMUA DATA"])

    # B. Rata-rata MENINGIOMA
    df_meningioma_only = df[df["Label"] == "meningioma"].drop(columns=["Label"])
    mean_meningioma = df_meningioma_only.mean()
    df_mean_men = pd.DataFrame(mean_meningioma, columns=["Rata-rata MENINGIOMA"])

    # C. Rata-rata NOTUMOR
    df_notumor_only = df[df["Label"] == "notumor"].drop(columns=["Label"])
    mean_notumor = df_notumor_only.mean()
    df_mean_no = pd.DataFrame(mean_notumor, columns=["Rata-rata NOTUMOR"])

    # 4. MENAMPILKAN 3 TABEL
    print("\n" + "="*40)
    print(" TABEL 1: RATA-RATA SELURUH DATASET")
    print("="*40)
    print(df_all)

    print("\n" + "="*40)
    print(" TABEL 2: RATA-RATA KELAS MENINGIOMA")
    print("="*40)
    print(df_mean_men)

    print("\n" + "="*40)
    print(" TABEL 3: RATA-RATA KELAS NOTUMOR")
    print("="*40)
    print(df_mean_no)

    # BONUS: TABEL PERBANDINGAN (Side-by-Side)
    # Ini sangat berguna untuk analisis Skripsi/Jurnal
    print("\n" + "="*60)
    print(" BONUS: TABEL PERBANDINGAN SIDE-BY-SIDE")
    print("="*60)
    comparison_df = pd.concat([df_mean_men, df_mean_no, df_all], axis=1)
    print(comparison_df)

    comparison_df.to_csv("hasil_rata_rata_fitur.csv")
    print("\nData tersimpan ke 'hasil_rata_rata_fitur.csv'")

if __name__ == "__main__":
    generate_average_tables()