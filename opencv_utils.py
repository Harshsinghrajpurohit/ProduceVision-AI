import cv2
import numpy as np
import os
import uuid
from config import PREPROCESS_VIS_DIR, IMAGE_SIZE

def preprocess_image_pipeline(image_path, save_vis=True):
    """
    Applies an advanced OpenCV computer vision pipeline on an input image:
    1. Color Conversion (BGR -> RGB)
    2. Noise Removal (Gaussian Blur)
    3. Histogram Equalization (YCrCb luminance equalization)
    4. Contrast Limited Adaptive Histogram Equalization (CLAHE in LAB space)
    5. Canny Edge Detection
    6. Contour Extraction
    7. Scaling & Normalization
    
    Saves intermediate visualization stages and returns the normalized tensor.
    """
    # Check if file exists
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image file not found at: {image_path}")
        
    # Read original BGR image
    bgr_orig = cv2.imread(image_path)
    if bgr_orig is None:
        raise ValueError(f"OpenCV could not load image: {image_path}")
        
    original_resolution = f"{bgr_orig.shape[1]}x{bgr_orig.shape[0]}"
    file_size_kb = f"{os.path.getsize(image_path) / 1024:.1f} KB"

    # Create a unique prefix for visualization saving
    vis_prefix = str(uuid.uuid4())
    vis_paths = {}

    # Stage 1: Color Conversion to RGB (for ML prediction compatibility)
    rgb_orig = cv2.cvtColor(bgr_orig, cv2.COLOR_BGR2RGB)
    
    # Stage 2: Noise Removal (Gaussian Blur)
    blurred = cv2.GaussianBlur(bgr_orig, (5, 5), 0)
    
    # Stage 3: Color-preserving Histogram Equalization (YCrCb space)
    # Equalizing only the Y (luminance) channel protects the color values (Cr/Cb)
    ycrcb = cv2.cvtColor(blurred, cv2.COLOR_BGR2YCrCb)
    channels = list(cv2.split(ycrcb))
    channels[0] = cv2.equalizeHist(channels[0])
    ycrcb_eq = cv2.merge(channels)
    bgr_equalized = cv2.cvtColor(ycrcb_eq, cv2.COLOR_YCrCb2BGR)
    
    # Stage 4: Local Contrast Enhancement (CLAHE in LAB space)
    # CLAHE prevents over-amplification of noise while highlighting spot boundaries
    lab = cv2.cvtColor(blurred, cv2.COLOR_BGR2LAB)
    l, a, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    lab_enhanced = cv2.merge((cl, a, b_ch))
    bgr_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
    rgb_enhanced = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2RGB)

    # Stage 5: Edge Detection (Canny Edge)
    # Use grayscale of enhanced image to extract prominent outer boundaries
    gray = cv2.cvtColor(bgr_enhanced, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    
    # Stage 6: Contour Extraction
    # Find outer contours and overlay green lines on the enhanced image
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bgr_contours = bgr_enhanced.copy()
    cv2.drawContours(bgr_contours, contours, -1, (0, 255, 0), 2)

    # Save stages to static folder if requested
    if save_vis:
        stages = {
            'original': bgr_orig,
            'equalized': bgr_equalized,
            'enhanced': bgr_enhanced,
            'edges': edges,
            'contours': bgr_contours
        }
        for name, img in stages.items():
            filename = f"{vis_prefix}_{name}.jpg"
            save_path = os.path.join(PREPROCESS_VIS_DIR, filename)
            cv2.imwrite(save_path, img)
            # Store the relative static path (so Flask can serve it)
            vis_paths[name] = f"preprocess_vis/{filename}"

    # Stage 7: ML Preprocessing (Resize & Normalize to [0,1])
    # Resize the enhanced RGB image to model expected dimension
    resized = cv2.resize(rgb_enhanced, IMAGE_SIZE)
    normalized = resized.astype(np.float32) / 255.0

    max_contour_area = max(cv2.contourArea(c) for c in contours) if len(contours) > 0 else 0
    img_area = bgr_orig.shape[0] * bgr_orig.shape[1]
    contour_area_fraction = max_contour_area / img_area if img_area > 0 else 0

    return {
        'model_input': normalized,
        'original_resolution': original_resolution,
        'file_size_kb': file_size_kb,
        'vis_paths': vis_paths,
        'contours_count': len(contours),
        'max_contour_area': max_contour_area,
        'contour_area_fraction': contour_area_fraction
    }

def clean_preprocess_visualizations(vis_paths_dict):
    """Utility to clean up intermediate visualization files from disk."""
    for name, relative_path in vis_paths_dict.items():
        # Reconstruct absolute path
        abs_path = os.path.join(os.path.dirname(PREPROCESS_VIS_DIR), relative_path)
        if os.path.exists(abs_path):
            try:
                os.remove(abs_path)
            except Exception as e:
                print(f"[-] Could not delete visual stage file: {e}")
