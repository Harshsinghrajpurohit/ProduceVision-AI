import os
import zipfile
import urllib.request
import numpy as np
import cv2
import random
from config import IMAGE_SIZE

def validate_image(file_path):
    """
    Validates if a file is a valid image, has a supported format,
    and can be successfully loaded by OpenCV.
    """
    if not os.path.exists(file_path):
        return False
    
    valid_extensions = ('.png', '.jpg', '.jpeg', '.webp')
    if not file_path.lower().endswith(valid_extensions):
        return False
        
    try:
        img = cv2.imread(file_path)
        if img is None:
            return False
        if len(img.shape) < 3 or img.shape[2] != 3:
            return False
        return True
    except Exception:
        return False

def download_dataset(url, dest_dir):
    """
    Downloads a dataset ZIP file from a URL and extracts it to dest_dir.
    """
    os.makedirs(dest_dir, exist_ok=True)
    zip_path = os.path.join(dest_dir, "dataset.zip")
    
    print(f"[*] Attempting to download dataset from: {url}")
    try:
        opener = urllib.request.build_opener()
        opener.addheaders = [('User-Agent', 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)')]
        urllib.request.install_opener(opener)
        
        urllib.request.urlretrieve(url, zip_path)
        print(f"[+] Download complete. Extracting files...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)
            
        os.remove(zip_path)
        print(f"[+] Dataset extracted successfully to: {dest_dir}")
        return True
    except Exception as e:
        print(f"[-] Download failed: {e}")
        if os.path.exists(zip_path):
            os.remove(zip_path)
        return False

def generate_synthetic_dataset(dest_dir, images_per_class=80):
    """
    Generates a realistic, procedurally-drawn dataset of fruit images
    (fresh & rotten apples, bananas, oranges) using OpenCV to guarantee 
    an offline-compatible, fast training dataset of configurable size.
    """
    print(f"[*] Generating procedural fruit dataset ({images_per_class} images per class)...")
    
    splits = ['train', 'validation', 'test']
    classes = [
        'fresh_apple', 'rotten_apple',
        'fresh_banana', 'rotten_banana',
        'fresh_orange', 'rotten_orange'
    ]
    
    split_counts = {
        'train': int(images_per_class * 0.70),
        'validation': int(images_per_class * 0.15),
        'test': images_per_class - int(images_per_class * 0.70) - int(images_per_class * 0.15)
    }

    for split in splits:
        for cls in classes:
            os.makedirs(os.path.join(dest_dir, split, cls), exist_ok=True)

    width, height = IMAGE_SIZE[0], IMAGE_SIZE[1]

    def get_canvas():
        # Clean background (studio lighting effect: slight radial gradient)
        canvas = np.ones((height, width, 3), dtype=np.uint8) * 230
        for r in range(width // 2, 0, -10):
            # Create soft background shadow
            alpha = (r / (width // 2)) * 20
            color = int(230 - alpha)
            cv2.circle(canvas, (width // 2, height // 2), r, (color, color, color), -1)
        # Add texture noise
        noise = np.random.randint(-4, 4, canvas.shape, dtype=np.int16)
        canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return canvas

    def draw_apple(fresh=True):
        img = get_canvas()
        # Randomize sizes and centers slightly for rotation/shift variance
        r_offset = random.randint(-4, 4)
        c_offset_x = random.randint(-4, 4)
        c_offset_y = random.randint(-4, 4)
        
        center = (width // 2 + c_offset_x, height // 2 + c_offset_y)
        radius = (width // 4) + r_offset
        
        if fresh:
            color = (30, 30, 210 + random.randint(-15, 15))  # Red
            stem_color = (25, 60, 90)
            leaf_color = (40, 190, 40)
        else:
            color = (50 + random.randint(-10, 10), 80, 120)  # Brownish
            stem_color = (15, 30, 55)
            leaf_color = (30, 75, 30)

        # Draw lobes
        cv2.circle(img, (center[0] - 6, center[1]), radius, color, -1)
        cv2.circle(img, (center[0] + 6, center[1]), radius, color, -1)
        
        # Stem
        cv2.line(img, (center[0], center[1] - radius + 8), (center[0] - 8, center[1] - radius - 20), stem_color, 4)
        
        # Leaf
        if fresh:
            cv2.ellipse(img, (center[0] - 10, center[1] - radius - 15), (16, 8), -35, 0, 360, leaf_color, -1)
        else:
            cv2.ellipse(img, (center[0] - 10, center[1] - radius - 15), (14, 6), -25, 0, 360, (20, 60, 60), -1)

        # Rotten spots
        if not fresh:
            for _ in range(random.randint(5, 10)):
                spot_x = random.randint(center[0] - radius + 10, center[0] + radius - 10)
                spot_y = random.randint(center[1] - radius + 10, center[1] + radius - 10)
                spot_r = random.randint(4, 12)
                cv2.circle(img, (spot_x, spot_y), spot_r, (15, 25, 40), -1)
        else:
            # Highlight
            cv2.circle(img, (center[0] - 18, center[1] - 18), 12, (255, 255, 255), -1)
            
        return img

    def draw_banana(fresh=True):
        img = get_canvas()
        scale = width / 150.0  # Scale points to fit canvas size
        
        if fresh:
            color = (random.randint(0, 20), 210 + random.randint(-10, 15), 235)  # Yellow
            ends_color = (25, 90, 35)
        else:
            color = (30, 80 + random.randint(-5, 10), 105)  # Dull brown-yellow
            ends_color = (15, 20, 30)
            
        pts = np.array([
            [30 * scale, 50 * scale], [55 * scale, 45 * scale], [85 * scale, 55 * scale], 
            [110 * scale, 80 * scale], [120 * scale, 110 * scale], [110 * scale, 115 * scale], 
            [95 * scale, 95 * scale], [75 * scale, 75 * scale], [50 * scale, 68 * scale], 
            [30 * scale, 70 * scale]
        ], dtype=np.int32)
        cv2.fillPoly(img, [pts], color)
        
        cv2.circle(img, (int(30 * scale), int(60 * scale)), int(6 * scale), ends_color, -1)
        cv2.circle(img, (int(120 * scale), int(110 * scale)), int(6 * scale), ends_color, -1)

        if not fresh:
            for _ in range(random.randint(10, 18)):
                sx = random.randint(int(40 * scale), int(110 * scale))
                sy = random.randint(int(50 * scale), int(105 * scale))
                sr = random.randint(3, 8)
                cv2.circle(img, (sx, sy), sr, (12, 18, 22), -1)
        else:
            cv2.circle(img, (int(32 * scale), int(58 * scale)), int(4 * scale), (45, 185, 45), -1)
            
        return img

    def draw_orange(fresh=True):
        img = get_canvas()
        r_offset = random.randint(-4, 4)
        c_offset_x = random.randint(-4, 4)
        c_offset_y = random.randint(-4, 4)
        
        center = (width // 2 + c_offset_x, height // 2 + c_offset_y)
        radius = (width // 4) + r_offset
        
        if fresh:
            color = (0, 120 + random.randint(-10, 15), 250)  # Orange
            peel_texture_color = (0, 155, 255)
        else:
            color = (35, 75, 115 + random.randint(-10, 10))  # Brownish orange
            peel_texture_color = (25, 50, 80)

        cv2.circle(img, center, radius, color, -1)
        
        for _ in range(120):
            r = random.randint(2, radius - 3)
            theta = random.uniform(0, 2 * np.pi)
            dot_x = int(center[0] + r * np.cos(theta))
            dot_y = int(center[1] + r * np.sin(theta))
            cv2.circle(img, (dot_x, dot_y), 1, peel_texture_color, -1)
            
        cv2.circle(img, (center[0], center[1] - radius + 2), 5, (25, 90, 35) if fresh else (10, 45, 15), -1)

        if not fresh:
            # Blue-green mold
            cv2.circle(img, (center[0] - 12, center[1] + 12), 15, (95, 115, 75), -1)
            cv2.circle(img, (center[0] - 12, center[1] + 12), 10, (115, 155, 115), -1)
            
            for _ in range(8):
                spot_x = random.randint(center[0] - radius + 10, center[0] + radius - 10)
                spot_y = random.randint(center[1] - radius + 10, center[1] + radius - 10)
                spot_r = random.randint(3, 8)
                cv2.circle(img, (spot_x, spot_y), spot_r, (12, 28, 42), -1)
        else:
            cv2.circle(img, (center[0] - 18, center[1] - 18), 7, (255, 255, 255), -1)

        return img

    draw_funcs = {
        'fresh_apple': lambda: draw_apple(fresh=True),
        'rotten_apple': lambda: draw_apple(fresh=False),
        'fresh_banana': lambda: draw_banana(fresh=True),
        'rotten_banana': lambda: draw_banana(fresh=False),
        'fresh_orange': lambda: draw_orange(fresh=True),
        'rotten_orange': lambda: draw_orange(fresh=False)
    }

    image_idx = 0
    for split, count in split_counts.items():
        for cls, draw_func in draw_funcs.items():
            for _ in range(count):
                img = draw_func()
                filename = f"{cls}_{image_idx}.jpg"
                file_path = os.path.join(dest_dir, split, cls, filename)
                cv2.imwrite(file_path, img)
                image_idx += 1
                
    print(f"[+] Procedural dataset generation complete. Generated {image_idx} images.")
