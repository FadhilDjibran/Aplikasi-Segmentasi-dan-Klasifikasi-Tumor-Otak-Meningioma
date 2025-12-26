import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import joblib
import numpy as np
import os
import cv2
import sys
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from utils import extract_features, apply_watershed, CATEGORIES

class TumorDetectionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Sistem Deteksi Meningioma")
        self.root.geometry("800x700") 
        self.root.configure(bg="#f5f5f5")
        BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 
        
        # Protocol Close
        self.root.protocol("WM_DELETE_WINDOW", self.on_closing)

        # Load Model
        self.model_path = os.path.join(BASE_DIR, "binary_tumor_knn.pkl")
        self.scaler_path = os.path.join(BASE_DIR, "binary_scaler.pkl")
        self.model = None
        self.scaler = None
        self.load_model()
        
        # 1. Header 
        header = tk.Label(root, text="Segmentasi dan Klasifikasi Tumor Meningioma", 
                          font=("Arial", 16, "bold"), bg="#f5f5f5", fg="#333")
        header.grid(row=0, column=0, columnspan=2, pady=(10, 5))

        # 2. Area Visualisasi 
        self.frame_img = tk.LabelFrame(root, text="Visualisasi Citra", bg="white", font=("Arial", 9, "bold"))
        self.frame_img.grid(row=1, column=0, padx=10, pady=5, sticky="nsew")
        self.disp_size = (160, 160) 

        # Panel 1: Citra Asli
        tk.Label(self.frame_img, text="1. Asli", bg="white", font=("Arial", 8)).grid(row=0, column=0)
        self.panel_orig = tk.Label(self.frame_img, bg="#eee", width=22, height=10)
        self.panel_orig.grid(row=1, column=0, padx=5, pady=2)

        # Panel 2: Preprocessing
        tk.Label(self.frame_img, text="2. Preprocessing", bg="white", font=("Arial", 8)).grid(row=0, column=1)
        self.panel_pre = tk.Label(self.frame_img, bg="#eee", width=22, height=10)
        self.panel_pre.grid(row=1, column=1, padx=5, pady=2)

        # Panel 3: Mask
        tk.Label(self.frame_img, text="3. Mask", bg="white", font=("Arial", 8)).grid(row=2, column=0, pady=(5,0))
        self.panel_mask = tk.Label(self.frame_img, bg="#eee", width=22, height=10)
        self.panel_mask.grid(row=3, column=0, padx=5, pady=2)

        # Panel 4: Overlay
        tk.Label(self.frame_img, text="4. Overlay", bg="white", fg="red", font=("Arial", 8)).grid(row=2, column=1, pady=(5,0))
        self.panel_over = tk.Label(self.frame_img, bg="#eee", width=22, height=10)
        self.panel_over.grid(row=3, column=1, padx=5, pady=2)

        # Filename
        self.lbl_filename = tk.Label(self.frame_img, text="File: -", bg="white", fg="#555", font=("Arial", 8, "italic"))
        self.lbl_filename.grid(row=4, column=0, columnspan=2, pady=5)

        # 3. Area Grafik 
        self.frame_chart = tk.LabelFrame(root, text="Analisis Fitur (Z-Score)", bg="white", font=("Arial", 9, "bold"))
        self.frame_chart.grid(row=1, column=1, padx=10, pady=5, sticky="nsew")
        self.chart_canvas = None 

        # 4. Kontrol & Hasil
        self.frame_ctrl = tk.Frame(root, bg="#f5f5f5")
        self.frame_ctrl.grid(row=2, column=0, columnspan=2, pady=10)

        self.btn_upload = tk.Button(self.frame_ctrl, text="Buka Citra MRI", command=self.upload_image, 
                                    font=("Arial", 11), bg="#007bff", fg="white", width=15)
        self.btn_upload.pack(side="left", padx=15)

        self.lbl_result = tk.Label(self.frame_ctrl, text="Hasil: ...", 
                                   font=("Arial", 14, "bold"), bg="#f5f5f5", fg="#555")
        self.lbl_result.pack(side="left", padx=15)

    def on_closing(self):
        if messagebox.askokcancel("Keluar", "Keluar aplikasi?"):
            try:
                plt.close('all')
                self.root.quit()
                self.root.destroy()
            except: pass
            finally: sys.exit()

    def load_model(self):
        try:
            if not os.path.exists(self.model_path):
                messagebox.showerror("Error", "Model tidak ditemukan!")
                return
            self.model = joblib.load(self.model_path)
            self.scaler = joblib.load(self.scaler_path)
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def upload_image(self):
        file_path = filedialog.askopenfilename(filetypes=[("Image Files", "*.jpg *.jpeg *.png")])
        if not file_path: return
        self.lbl_filename.configure(text=f"File: {os.path.basename(file_path)}")
        self.process_and_explain(file_path)

    def display_image(self, img_array, panel, is_bgr=True):
        if len(img_array.shape) == 3 and is_bgr:
            img_rgb = cv2.cvtColor(img_array, cv2.COLOR_BGR2RGB)
        elif len(img_array.shape) == 2:
            img_rgb = cv2.cvtColor(img_array, cv2.COLOR_GRAY2RGB)
        else:
            img_rgb = img_array

        img = Image.fromarray(img_rgb)
        img = img.resize(self.disp_size, Image.Resampling.LANCZOS)
        img_tk = ImageTk.PhotoImage(img)

        # Update panel size & image
        panel.configure(image=img_tk, width=self.disp_size[0], height=self.disp_size[1])
        panel.image = img_tk 

    def process_and_explain(self, img_path):
        self.lbl_result.configure(text="Menganalisis...", fg="blue")
        self.root.update()

        try:
            img_raw = cv2.imread(img_path)
            if img_raw is None: return
            img_resized = cv2.resize(img_raw, (256, 256))
            
            # Watershed Process
            tumor_mask, gray_preprocessed = apply_watershed(img_resized)

            # Overlay
            img_overlay = img_resized.copy()
            contours, _ = cv2.findContours(tumor_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                cv2.drawContours(img_overlay, contours, -1, (0, 0, 255), 2)
            
            # Display Images
            self.display_image(img_resized, self.panel_orig, is_bgr=True)
            self.display_image(gray_preprocessed, self.panel_pre, is_bgr=False)
            self.display_image(tumor_mask, self.panel_mask, is_bgr=False)
            self.display_image(img_overlay, self.panel_over, is_bgr=True)

            # Features & Predict
            features = extract_features(img_path) 
            if features is None or np.all(features == 0):
                self.lbl_result.configure(text="Tidak ada objek", fg="orange")
                self.clear_chart()
                return

            features_scaled = self.scaler.transform(features.reshape(1, -1))
            pred_idx = self.model.predict(features_scaled)[0]
            pred_label = CATEGORIES[pred_idx]
            confidence = np.max(self.model.predict_proba(features_scaled)[0]) * 100

            if pred_label == "notumor":
                self.lbl_result.configure(text=f"NORMAL ({confidence:.1f}%)", fg="green")
            else:
                self.lbl_result.configure(text=f"MENINGIOMA ({confidence:.1f}%)", fg="red")

            self.plot_feature_explanation(features_scaled[0])

        except Exception as e:
            print(f"Error: {e}")
            self.lbl_result.configure(text="Error", fg="red")

    def plot_feature_explanation(self, scaled_features):
        names = ['Area', 'Perim', 'Contr', 'Dissim', 'Homog', 'Energy', 'Corr', 'Mean', 'Std', 'Skew', 'Kurt']

        if self.chart_canvas:
            self.chart_canvas.get_tk_widget().destroy()
        fig, ax = plt.subplots(figsize=(3.5, 3.8), dpi=100)
        
        colors = ['#ff6b6b' if x > 0 else '#4ecdc4' for x in scaled_features]
        y_pos = np.arange(len(names))
        
        ax.barh(y_pos, scaled_features, align='center', color=colors)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(names, fontsize=7) 
        ax.invert_yaxis()
        ax.set_xlabel('Z-Score', fontsize=7)
        ax.set_title('Analisis Fitur', fontsize=9, fontweight='bold')
        ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
        
        plt.tight_layout()

        self.chart_canvas = FigureCanvasTkAgg(fig, master=self.frame_chart)
        self.chart_canvas.draw()
        self.chart_canvas.get_tk_widget().pack(fill="both", expand=True)

    def clear_chart(self):
        if self.chart_canvas:
            self.chart_canvas.get_tk_widget().destroy()
            self.chart_canvas = None

if __name__ == "__main__":
    root = tk.Tk()
    app = TumorDetectionApp(root)
    root.mainloop()