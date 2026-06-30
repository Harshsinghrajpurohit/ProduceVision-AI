import os
import time
import numpy as np
import tensorflow as tf
from opencv_utils import preprocess_image_pipeline
import config

class FruitPredictor:
    def __init__(self, model_path=None, classes_path=None):
        self.model_path = model_path if model_path else os.path.join(config.SAVED_MODELS_DIR, 'fruit_quality_model.keras')
        self.classes_path = classes_path if classes_path else os.path.join(config.SAVED_MODELS_DIR, 'classes.txt')
        self.model = None
        self.classes = []
        
        self.load_classes()
        self.load_model()

    def load_classes(self):
        """Loads class label mappings from text file, with default fallbacks."""
        if os.path.exists(self.classes_path):
            with open(self.classes_path, 'r') as f:
                self.classes = [line.strip() for line in f if line.strip()]
            print(f"[+] Predictor loaded {len(self.classes)} classes from {self.classes_path}")
        else:
            self.classes = config.DEFAULT_CLASSES
            print(f"[*] Class mappings file not found. Using defaults: {self.classes}")

    def load_model(self):
        """Loads the saved Keras deep learning model file."""
        if os.path.exists(self.model_path):
            try:
                self.model = tf.keras.models.load_model(self.model_path)
                print(f"[+] Predictor loaded trained model successfully from {self.model_path}")
            except Exception as e:
                print(f"[-] Predictor failed to load model: {e}")
                self.model = None
        else:
            print(f"[!] Predictor could not find model file at: {self.model_path}")
            self.model = None

    def predict(self, image_path):
        """
        Executes the entire assessment flow on an input image:
        1. Run OpenCV preprocessing stages
        2. Execute CNN inference
        3. Formulate confidence ratings, recommended consumption alerts, and execution metrics.
        """
        if self.model is None:
            self.load_model()
            if self.model is None:
                return {
                    'success': False,
                    'error': 'Classifier offline. Please train the deep learning model first.'
                }

        start_time = time.time()
        
        try:
            # 1. OpenCV Preprocessing Pipeline (equalization, CLAHE, canny, contours, normalization)
            preprocess_results = preprocess_image_pipeline(image_path, save_vis=True)
            model_input = preprocess_results['model_input']
            vis_paths = preprocess_results['vis_paths']
            original_resolution = preprocess_results['original_resolution']
            file_size_kb = preprocess_results['file_size_kb']
            contours_count = preprocess_results['contours_count']
            
            # 2. Add batch dimension
            img_batch = np.expand_dims(model_input, axis=0)

            # 3. Model Inference
            predictions = self.model.predict(img_batch, verbose=0)[0]
            class_idx = np.argmax(predictions)
            confidence = float(predictions[class_idx])
            predicted_label = self.classes[class_idx]

            # Check if produce is actually present
            max_contour_area = preprocess_results.get('max_contour_area', 0)
            contour_area_fraction = preprocess_results.get('contour_area_fraction', 0)
            
            # If the largest contour is too small (no foreground object)
            # OR the model confidence is low (doesn't match any class well),
            # classify as "No Produce Detected".
            is_produce_present = (contour_area_fraction >= 0.04) and (confidence >= 0.70)

            if not is_produce_present:
                prediction_time = time.time() - start_time
                probabilities = {self.classes[i]: 0.0 for i in range(len(self.classes))}
                return {
                    'success': True,
                    'class_label': 'none',
                    'fruit_name': 'No Produce Detected',
                    'quality': 'N/A',
                    'confidence': 0.0,
                    'confidence_status': 'No Object',
                    'confidence_color': 'secondary',
                    'warning_message': 'Please place a fruit or vegetable in front of the camera.',
                    'recommendation': 'Please place a fruit or vegetable clearly in the scanner view.',
                    'prediction_time': prediction_time,
                    'resolution': original_resolution,
                    'file_size': file_size_kb,
                    'contours_count': contours_count,
                    'vis_paths': vis_paths,
                    'probabilities': probabilities
                }

            # 4. Parse label (format: quality_fruitname)
            parts = predicted_label.split('_')
            if len(parts) >= 2:
                quality = parts[0].capitalize()       # Fresh / Rotten
                fruit_name = parts[1].capitalize()    # Apple / Banana / Orange
            else:
                quality = "Unknown"
                fruit_name = predicted_label.capitalize()

            # 5. Apply confidence thresholds & warnings
            if confidence >= config.THRESHOLD_HIGH:
                confidence_status = "High Confidence"
                confidence_color = "success"
                warning_message = None
            elif confidence >= config.THRESHOLD_MEDIUM:
                confidence_status = "Medium Confidence"
                confidence_color = "warning"
                warning_message = None
            else:
                confidence_status = "Low Confidence"
                confidence_color = "danger"
                warning_message = "This prediction has low confidence. Please upload a clearer image."

            # 6. Formulate consumption recommendations
            if quality == "Fresh":
                recommendation = f"Fresh {fruit_name}. Suitable for consumption. Keep refrigerated to maintain freshness."
            elif quality == "Rotten":
                recommendation = f"Rotten {fruit_name}. Not suitable for consumption. Discard immediately to prevent contamination."
            else:
                recommendation = "Assessment inconclusive. Please review intermediate CV visual contours."

            # 7. Complete prediction duration
            prediction_time = time.time() - start_time

            # 8. Create full probability mapping dictionary
            probabilities = {self.classes[i]: float(predictions[i]) for i in range(len(self.classes))}

            return {
                'success': True,
                'class_label': predicted_label,
                'fruit_name': fruit_name,
                'quality': quality,
                'confidence': confidence,
                'confidence_status': confidence_status,
                'confidence_color': confidence_color,
                'warning_message': warning_message,
                'recommendation': recommendation,
                'prediction_time': prediction_time,
                'resolution': original_resolution,
                'file_size': file_size_kb,
                'contours_count': contours_count,
                'vis_paths': vis_paths,
                'probabilities': probabilities
            }

        except Exception as e:
            return {
                'success': False,
                'error': f"Prediction error: {str(e)}"
            }

if __name__ == '__main__':
    # Direct terminal check
    import sys
    if len(sys.argv) > 1:
        img_check = sys.argv[1]
        pred = FruitPredictor()
        out = pred.predict(img_check)
        print(out)
    else:
        print("Usage: python predict.py <path_to_image>")
