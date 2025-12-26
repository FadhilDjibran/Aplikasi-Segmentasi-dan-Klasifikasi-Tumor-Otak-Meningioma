import os
import cv2
import numpy as np
import math
from skimage.feature import graycomatrix, graycoprops
from scipy.stats import skew, kurtosis

# Kategori
CATEGORIES = ["meningioma", "notumor"]

def adjust_gamma(image, gamma=1.0):
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
                      for i in np.arange(0, 256)]).astype("uint8")
    return cv2.LUT(image, table)

def apply_watershed(image):

    # 1. Konversi Grayscale
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # 2. Normalisasi & CLAHE 
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(5,5))
    gray = clahe.apply(gray)
    
    # 3. Gamma Correction 
    gray = adjust_gamma(gray, gamma=0.8)
    display_image = gray.copy()

    # 4. Preprocessing Noise 
    blur = cv2.medianBlur(gray, 5)

    # 5. SKULL STRIPPING 
    _, head_thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    kernel_soft = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    head_mask = cv2.morphologyEx(head_thresh, cv2.MORPH_OPEN, kernel_soft, iterations=1)
    
    contours, _ = cv2.findContours(head_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    brain_mask = np.zeros_like(gray)
    
    h_img, w_img = gray.shape
    brain_center_x, brain_center_y = w_img // 2, h_img // 2
    
    if contours:
        c = max(contours, key=cv2.contourArea)
        cv2.drawContours(brain_mask, [c], -1, 255, -1)
        M = cv2.moments(c)
        if M["m00"] != 0:
            brain_center_x = int(M["m10"] / M["m00"])
            brain_center_y = int(M["m01"] / M["m00"])

        # Erosi 2%
        kernel_size = int(w_img * 0.02) 
        if kernel_size < 3: kernel_size = 3 
        kernel_erode = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        brain_mask = cv2.erode(brain_mask, kernel_erode, iterations=1)
    
    brain_only = cv2.bitwise_and(blur, blur, mask=brain_mask)

    # 6. ADAPTIVE THRESHOLDING
    valid_pixels = brain_only[brain_mask > 0]
    if len(valid_pixels) > 0:
        thresh_val = np.percentile(valid_pixels, 70)
    else:
        thresh_val = 127
        
    _, thresh = cv2.threshold(brain_only, thresh_val, 255, cv2.THRESH_BINARY)

    # 7. WATERSHED CORE
    kernel = np.ones((3,3), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=3) 
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=2)
    
    sure_bg = cv2.dilate(opening, kernel, iterations=3)
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    
    ret, sure_fg = cv2.threshold(dist_transform, 0.2 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    ret, markers = cv2.connectedComponents(sure_fg)
    markers = markers + 1
    markers[unknown == 255] = 0

    watershed_img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    markers = cv2.watershed(watershed_img, markers)

    mask = np.zeros_like(gray, dtype=np.uint8)
    mask[markers > 1] = 255 
    mask = cv2.bitwise_and(mask, mask, mask=brain_mask)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.dilate(mask, kernel, iterations=1)

    # 8. HYBRID SCORING SYSTEM 
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
    final_mask = np.zeros_like(mask)
    
    candidates = [] 
    sigma_x = w_img / 3.0 
    sigma_y = h_img / 3.0

    for i in range(1, num_labels): 
        area = stats[i, cv2.CC_STAT_AREA]
        
        if area < (0.001 * h_img * w_img): continue 
        if area > (0.40 * h_img * w_img): continue

        # A. Skor Posisi (Gaussian)
        cx, cy = centroids[i]
        exponent = -((cx - brain_center_x)**2 / (2 * sigma_x**2) + (cy - brain_center_y)**2 / (2 * sigma_y**2))
        weight_pos = math.exp(exponent)
        
        # B. Skor Bentuk (Solidity)
        component_mask = (labels == i).astype("uint8") * 255
        comp_contours, _ = cv2.findContours(component_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        solidity = 0.5 
        if comp_contours:
            c_comp = max(comp_contours, key=cv2.contourArea)
            hull = cv2.convexHull(c_comp)
            hull_area = cv2.contourArea(hull)
            if hull_area > 0:
                solidity = float(area) / hull_area
        
        # C. Skor Intensitas
        mean_intensity = cv2.mean(brain_only, mask=component_mask)[0]

        score = area * mean_intensity * weight_pos * (solidity ** 3)
        candidates.append((i, score))

    if candidates:
        candidates.sort(key=lambda x: x[1], reverse=True)
        best_label = candidates[0][0]
        final_mask[labels == best_label] = 255

    return final_mask, display_image

def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None: return None
    img = cv2.resize(img, (256, 256))
    roi_mask, _ = apply_watershed(img)
    
    if np.count_nonzero(roi_mask) == 0:
        return np.zeros(11) 

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # 1. SHAPE FEATURES
    contours, _ = cv2.findContours(roi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(cnt)
        perimeter = cv2.arcLength(cnt, True)
    else:
        area = 0
        perimeter = 0
        
    # 2. TEXTURE FEATURES (GLCM)
    x, y, w, h = cv2.boundingRect(roi_mask)
    roi_gray = gray[y:y+h, x:x+w]
    roi_mask_crop = roi_mask[y:y+h, x:x+w]
    roi_fixed = cv2.bitwise_and(roi_gray, roi_gray, mask=roi_mask_crop)
    
    glcm = graycomatrix(roi_fixed, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    dissimilarity = graycoprops(glcm, 'dissimilarity')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    
    # 3. INTENSITY/COLOR FEATURES
    mean_val = cv2.mean(gray, mask=roi_mask)[0]
    
    tumor_pixels = gray[roi_mask > 0]
    if len(tumor_pixels) > 0:
        std_val = np.std(tumor_pixels)
        skew_val = skew(tumor_pixels)
        kurt_val = kurtosis(tumor_pixels)
    else:
        std_val = 0
        skew_val = 0
        kurt_val = 0
        
    features = np.array([
        area, perimeter, 
        contrast, dissimilarity, homogeneity, energy, correlation,
        mean_val, std_val, skew_val, kurt_val
    ])
    
    return features

def load_data(directory):
    X = []
    y = []
    print(f"Memuat data dari folder {directory}...")
    
    for category in CATEGORIES:
        path = os.path.join(directory, category)
        if not os.path.exists(path):
            print(f"Peringatan: Folder {category} tidak ditemukan di {directory}, dilewati.")
            continue
            
        class_num = CATEGORIES.index(category) 
        print(f" -> Memproses Kategori {category} (Label: {class_num})")
        
        for img_name in os.listdir(path):
            try:
                img_path = os.path.join(path, img_name)
                features = extract_features(img_path)
                if features is not None and len(features) == 11: 
                    X.append(features)
                    y.append(class_num)
            except Exception as e: 
                pass 
                
    return np.array(X), np.array(y)