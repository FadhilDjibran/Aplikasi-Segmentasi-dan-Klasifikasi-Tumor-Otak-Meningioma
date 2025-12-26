import cv2
import os
import numpy as np
import sys

# Pastikan bisa import utils jika dijalankan dari luar folder
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)

from utils import apply_watershed
IMAGE_FILENAME = "brisc2025_test_00409_me_co_t1.jpg" 
INPUT_IMAGE_PATH = os.path.join(BASE_DIR, "Dataset", "Testing", "meningioma", IMAGE_FILENAME)

# 2. Folder Output (akan dibuat di sebelah script ini)
OUTPUT_DIR = os.path.join(BASE_DIR, "Hasil_Visualisasi")

def generate_visualizations(image_path):
    # 1. Cek File
    if not os.path.exists(image_path):
        print(f"[ERROR] File tidak ditemukan: {image_path}")
        return

    # 2. Buat Folder Output
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"[INFO] Membuat folder output: {OUTPUT_DIR}")

    # 3. Load Citra Asli
    original_img = cv2.imread(image_path)
    if original_img is None:
        print("[ERROR] Gagal membaca gambar.")
        return
    
    # Resize agar konsisten dengan training (256x256)
    original_img = cv2.resize(original_img, (256, 256))
    
    print(f"[INFO] Memproses gambar: {os.path.basename(image_path)}...")

    # ================= PROSES UTAMA =================
    # Memanggil fungsi apply_watershed dari utils.py
    # return values: final_mask (biner), display_image (preprocessed gray)
    tumor_mask, preprocessed_img = apply_watershed(original_img)

    # ================= MEMBUAT OVERLAY =================
    # Kita buat salinan citra asli untuk digambar garis kontur
    overlay_img = original_img.copy()
    
    # Cari kontur dari mask hasil watershed
    contours, _ = cv2.findContours(tumor_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    # Jika ada kontur (tumor ditemukan), gambar garis merah
    if contours:
        # Parameter: image, contours, contourIdx (-1=semua), warna (B,G,R), ketebalan
        cv2.drawContours(overlay_img, contours, -1, (0, 0, 255), 2) 
        status = "Tumor Terdeteksi"
    else:
        status = "Tidak Ada Tumor (Mask Kosong)"

    # ================= SIMPAN HASIL =================
    base_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # 1. Simpan Preprocessing (Grayscale + CLAHE + Gamma)
    path_pre = os.path.join(OUTPUT_DIR, f"{base_name}_1_preprocessed.jpg")
    cv2.imwrite(path_pre, preprocessed_img)
    
    # 2. Simpan Mask (Hitam Putih)
    path_mask = os.path.join(OUTPUT_DIR, f"{base_name}_2_mask.jpg")
    cv2.imwrite(path_mask, tumor_mask)
    
    # 3. Simpan Overlay (Hasil Akhir Visual)
    path_over = os.path.join(OUTPUT_DIR, f"{base_name}_3_overlay.jpg")
    cv2.imwrite(path_over, overlay_img)

    print(f"[SUKSES] {status}")
    print(f" -> Preprocessing disimpan di: {path_pre}")
    print(f" -> Mask disimpan di: {path_mask}")
    print(f" -> Overlay disimpan di: {path_over}")

    # Opsional: Tampilkan jendela (Tekan tombol apa saja untuk tutup)
    cv2.imshow("Original", original_img)
    cv2.imshow("Preprocessed", preprocessed_img)
    cv2.imshow("Segmentation Mask", tumor_mask)
    cv2.imshow("Overlay Result", overlay_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # Jalankan fungsi
    generate_visualizations(INPUT_IMAGE_PATH)