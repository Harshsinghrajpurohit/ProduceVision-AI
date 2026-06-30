import os

# Base Directory of the Project
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Image and ML Specifications
IMAGE_SIZE = (224, 224)  # MobileNetV2 / EfficientNet default size
IMAGE_CHANNELS = 3
BATCH_SIZE = 32
EPOCHS = 10

# Directory Mappings
DATASET_DIR = os.path.join(BASE_DIR, 'dataset')
SAVED_MODELS_DIR = os.path.join(BASE_DIR, 'saved_models')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
STATIC_DIR = os.path.join(BASE_DIR, 'static')
UPLOADS_DIR = os.path.join(STATIC_DIR, 'uploads')
PREPROCESS_VIS_DIR = os.path.join(STATIC_DIR, 'preprocess_vis')

# Ensure directories exist
for directory in [DATASET_DIR, SAVED_MODELS_DIR, REPORTS_DIR, UPLOADS_DIR, PREPROCESS_VIS_DIR]:
    os.makedirs(directory, exist_ok=True)

# Database Paths
DATABASE_DIR = os.path.join(BASE_DIR, 'history')
os.makedirs(DATABASE_DIR, exist_ok=True)
DATABASE_PATH = os.path.join(DATABASE_DIR, 'prediction_history.db')

# Confidence Assessment Thresholds
THRESHOLD_HIGH = 0.90
THRESHOLD_MEDIUM = 0.70

# Default Class Labels
DEFAULT_CLASSES = [
    'fresh_apple', 'fresh_banana', 'fresh_orange',
    'rotten_apple', 'rotten_banana', 'rotten_orange'
]

# PDF Template Styling Colors (ReportLab friendly hex codes)
PDF_PRIMARY_COLOR = '#0f1016'
PDF_ACCENT_COLOR = '#3b82f6'
PDF_SUCCESS_COLOR = '#10b981'
PDF_DANGER_COLOR = '#ef4444'
PDF_WARNING_COLOR = '#f59e0b'
