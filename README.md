# ProduceVision AI Platform v2.0 – Intelligent Produce Quality Platform

ProduceVision AI v2.0 is an end-to-end, production-grade computer vision and deep learning platform for automated produce type classification and freshness evaluation. 

Designed for smart agricultural supply chains, sorting centers, and retail point-of-sale systems, the platform runs an advanced **OpenCV preprocessing pipeline** and a high-performance **TensorFlow/Keras CNN classifier** (using MobileNetV2 Transfer Learning) to detect produce variety (Apples, Bananas, Oranges, and more) and evaluate quality (Fresh vs. Rotten).

---

## 🏗️ System Architecture & Workflow

Below is the visual workflow mapping from image capture to database logging and PDF generation:

```mermaid
graph TD
    A[User Upload / Webcam Capture] --> B[OpenCV Processing Pipeline]
    
    subgraph OpenCV Pipeline
        B --> C[BGR to RGB Conversion]
        C --> D[5x5 Gaussian Noise Reduction]
        D --> E[Luminance Histogram Equalization YCrCb]
        E --> F[CLAHE Contrast Enhancement LAB]
        F --> G[Canny Edge & Contour Extraction]
        G --> H[Foreground Presence Validation]
    end
    
    H -->|Not Present| Z[Yield: No Produce Detected]
    H -->|Present| I[Model Input Resizing 224x224 & Normalized]
    I --> J[MobileNetV2 Inference Engine]
    
    subgraph Prediction Classifier
        J --> K[Estimate Class Probabilities]
        K --> L[Parse Variety & Quality State]
    end
    
    L --> M[Save Prediction record in SQLite]
    M --> N[Display Analytics Dashboard Chart.js]
    M --> O[Compile Quality PDF Certificate ReportLab]
```

---

## 🚀 Key Features

1. **Live Webcam Scanner (`/live-scanner`)**:
   - Accesses your laptop camera directly in-browser using HTML5 `getUserMedia`.
   - Sends frames in the background via AJAX to execute millisecond predictions.
   - Includes **Foreground Presence Filtering** (using OpenCV contours + neural confidence) to ignore backgrounds/faces and only scan when a real fruit or vegetable is shown.
2. **Automated Conveyor sorting Simulator (`/conveyor-sim`)**:
   - A 60fps HTML5 Canvas conveyor belt simulation representing a physical packaging sorting line.
   - Animates pneumatic sorting arms routing rotten items to the reject bin while approving fresh produce.
   - Saves simulated runs to the database to show real-time analytics updates.
3. **Batch Quality assessment Console (`/batch-upload`)**:
   - Allows operations managers to drag and drop multiple images at once.
   - Processes uploads in parallel and displays live progress charts, error validations, and recommendation badges.
   - Exports the batch assessment report as a standardized CSV manifest.
4. **Developer Playground (`/api-docs`)**:
   - Swagger-like API docs displaying request payloads, HTTP methods, headers, and code generators (cURL, Python, JS).
   - Contains an interactive sandbox to test files and review live JSON responses.

---

## 📄 File Map & Explanations

1. **`config.py`**: Holds application-wide configurations, including default image shapes, training constants, directory paths, and confidence threshold mappings.
2. **`database.py`**: Manages the SQLite database helper, prediction insertions, row removals, and analytics aggregate queries for Chart.js.
3. **`opencv_utils.py`**: Implements the computer vision preprocessing steps (Gaussian blur, YCrCb color-preserving equalization, LAB contrast CLAHE, Canny edges, and contour tracing) and calculates foreground presence size fractions.
4. **`model.py`**: Declares deep learning architectures (Custom CNN and MobileNetV2 Transfer Learning).
5. **`train.py`**: Trains models, plots learning histories, and maps test set confusion matrices.
6. **`predict.py`**: Links raw uploads to `opencv_utils.py` preprocessing, executes inference, implements confidence thresholds, and evaluates presence checks.
7. **`pdf_exporter.py`**: Uses ReportLab to generate downloadable PDF assessment certificates displaying metrics, color-coded safety boxes, and probability charts.
8. **`app.py`**: The Flask controller handling page routes, REST API endpoints, search filters, database operations, and PDF downloads.
9. **`templates/`**: HTML views styled with Bootstrap 5 (dark theme, progress bars, tables, forms, and charts).
10. **`static/`**: Holds custom CSS scripts, intermediate preprocessed stages, uploads, and training curve assets.

---

## 💻 Installation & Configuration

### Prerequisites
- Python 3.8 to 3.11
- Virtualenv package

### Setup Guide

```bash
# 1. Clone repository
git clone https://github.com/your-username/ProduceVision-AI.git
cd ProduceVision-AI

# 2. Setup Virtual Environment
python -m venv venv
venv\Scripts\activate      # On Windows (PowerShell)
source venv/bin/activate   # On macOS/Linux
# Note: On Windows PowerShell, run: Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process

# 3. Install Required Libraries
pip install -r requirements.txt

# 4. Start the Application
python app.py
```

---

## 🌐 Flask API Reference

### Web UI Routes
* `/`: Home landing page with model active indicators.
* `/live-scanner`: Stream webcam feed and execute real-time predictions.
* `/batch-upload`: Upload and process multiple produce images concurrently.
* `/conveyor-sim`: Animated conveyor belt scanner simulation dashboard.
* `/dashboard`: Chart.js analytics reports dashboard.
* `/history`: Predictions log table with search.
* `/api-docs`: REST API documentation playground.

### REST API Endpoints
* `[POST] /api/predict`: Runs the CV-ML pipeline on an uploaded file.
  * Form Parameter: `file` (Required, JPG/PNG file).
  * Form Parameter: `save_db` (Optional, defaults to `'true'`). Set to `'false'` to skip logging.
* `[GET] /api/stats`: Returns database and dashboard statistics.
* `[GET] /api/simulate-scan`: Generates a simulated scan entry and registers it in history.

---

## 💼 Developer Resume & LinkedIn Resources

### Resume Bullet Points (ATS-Friendly)
- **Architected and deployed** an end-to-end computer vision platform utilizing **Flask and TensorFlow/Keras** to classify produce variety and quality (Fresh vs. Rotten) with **87.5% test accuracy** using MobileNetV2 Transfer Learning.
- **Engineered an advanced OpenCV preprocessing pipeline** incorporating Gaussian noise reduction, color-preserving YCrCb histogram equalization, and LAB-space **CLAHE local enhancement** to highlight surface rot features and improve model accuracy.
- **Integrated a persistent SQLite audit database** to log prediction metrics, resolution data, and class probability distributions, and developed an interactive dashboard using **Chart.js** to display real-time analytics.
- **Programmed a PDF report generator** using **ReportLab** to build downloadable quality certificates, implementing color-coded safety recommendations based on strict confidence thresholds (High, Medium, Low).
- **Designed client-side real-time scanner modules** utilizing **HTML5 getUserMedia** for live camera feeds, implementing shape boundary contour checks and confidence thresholds to eliminate face/background false-positives.

### LinkedIn Project Post
> 🚀 Excited to share ProduceVision AI v2.0! A production-grade AI web platform for produce quality inspection. Built with Flask, TensorFlow/Keras, and OpenCV. Highlights: real-time webcam scanners with face-filtering, automated 60fps conveyor sorting simulations, parallel batch upload consoles, SQLite audit logs, Chart.js analytics, and ReportLab PDF exports. Check out my GitHub! #AI #ComputerVision #DeepLearning #Python #Flask #MLOps
