import os
import csv
import io
from flask import Flask, render_template, request, redirect, url_for, flash, send_file, Response, jsonify
from werkzeug.utils import secure_filename
import config
import database
from predict import FruitPredictor
from pdf_exporter import generate_pdf_report
from utils import validate_image

# Initialize Flask App
app = Flask(__name__)
app.secret_key = "producevision_platform_v2_secret_key"
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB Limit

# Ensure SQLite DB is initialized
database.init_db()

# Instantiate Predictor
predictor = FruitPredictor()

@app.route('/')
def index():
    """Renders the landing Home page."""
    model_loaded = predictor.model is not None
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/upload', methods=['GET', 'POST'])
def upload():
    """Handles fruit quality assessment image uploads."""
    if predictor.model is None:
        predictor.load_model()
        if predictor.model is None:
            return render_template('error_model.html')

    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part in request.', 'danger')
            return redirect(request.url)
            
        file = request.files['file']
        if file.filename == '':
            flash('No file selected.', 'warning')
            return redirect(request.url)
            
        if file:
            filename = secure_filename(file.filename)
            # Add unique prefix to filename to prevent name collisions
            import uuid
            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(config.UPLOADS_DIR, unique_filename)
            
            try:
                file.save(file_path)
            except Exception as e:
                flash(f"Failed to save file: {str(e)}", 'danger')
                return redirect(request.url)
                
            # OpenCV Header validation
            if not validate_image(file_path):
                if os.path.exists(file_path):
                    os.remove(file_path)
                flash('Invalid file. Please upload a valid image (PNG, JPG, JPEG).', 'danger')
                return redirect(request.url)
                
            # Perform prediction
            result = predictor.predict(file_path)
            
            if not result['success']:
                if os.path.exists(file_path):
                    os.remove(file_path)
                flash(result['error'], 'danger')
                return redirect(request.url)
                
            # Save predictions to SQLite database
            relative_img_path = f"uploads/{unique_filename}"
            inserted_id = database.save_prediction(
                image_name=filename,
                image_path=relative_img_path,
                fruit_name=result['fruit_name'],
                quality=result['quality'],
                confidence=result['confidence'],
                prediction_time=result['prediction_time'],
                image_size=result['file_size'],
                resolution=result['resolution'],
                recommendation=result['recommendation'],
                probabilities=result['probabilities']
            )
            
            # Redirect to the specific report page
            return redirect(url_for('report', report_id=inserted_id))

    return render_template('upload.html')

@app.route('/report/<int:report_id>')
def report(report_id):
    """Renders the AI Assessment Report page for a specific prediction ID."""
    pred_data = database.get_prediction_by_id(report_id)
    if not pred_data:
        flash(f"Assessment record #{report_id} not found.", 'danger')
        return redirect(url_for('index'))
        
    # Scale confidence to percentage
    confidence_pct = round(pred_data['confidence'] * 100, 2)
    
    # Class probability distribution scaled to 100 for bootstrap progress bars
    probs = pred_data.get('probabilities', {})
    
    # Setup confidence status details
    if pred_data['confidence'] >= config.THRESHOLD_HIGH:
        confidence_status = "High Confidence"
        confidence_color = "success"
        warning_message = None
    elif pred_data['confidence'] >= config.THRESHOLD_MEDIUM:
        confidence_status = "Medium Confidence"
        confidence_color = "warning"
        warning_message = None
    else:
        confidence_status = "Low Confidence"
        confidence_color = "danger"
        warning_message = "This prediction has low confidence. Please upload a clearer image."

    # Visualizations from OpenCV pipeline are saved in static directory
    # Find matching intermediate stages
    # Since we saved them with UUID prefix in image_path filename
    filename_only = os.path.basename(pred_data['image_path'])
    uuid_prefix = filename_only.split('_')[0]
    
    vis_stages = {
        'original': f"uploads/{filename_only}",
        'equalized': f"preprocess_vis/{uuid_prefix}_equalized.jpg",
        'enhanced': f"preprocess_vis/{uuid_prefix}_enhanced.jpg",
        'edges': f"preprocess_vis/{uuid_prefix}_edges.jpg",
        'contours': f"preprocess_vis/{uuid_prefix}_contours.jpg"
    }

    return render_template(
        'result.html',
        report_id=report_id,
        fruit_name=pred_data['fruit_name'],
        quality=pred_data['quality'],
        confidence=confidence_pct,
        confidence_status=confidence_status,
        confidence_color=confidence_color,
        warning_message=warning_message,
        prediction_time=round(pred_data['prediction_time'], 4),
        resolution=pred_data['resolution'],
        image_size=pred_data['image_size'],
        recommendation=pred_data['recommendation'],
        probabilities=probs,
        vis_stages=vis_stages,
        timestamp=pred_data['timestamp']
    )

@app.route('/dashboard')
def dashboard():
    """Renders the interactive Chart.js analytics dashboard."""
    stats = database.get_dashboard_stats()
    return render_template('dashboard.html', stats=stats)

@app.route('/history')
def history():
    """Renders the historical list of predictions with search features."""
    search_query = request.args.get('search', '')
    records = database.get_predictions(search_query=search_query if search_query != '' else None)
    return render_template('history.html', records=records, search_query=search_query)

@app.route('/delete/<int:report_id>')
def delete_record(report_id):
    """Deletes a prediction record from database and wipes physical upload files."""
    pred_data = database.get_prediction_by_id(report_id)
    if pred_data:
        # Delete row and get image path
        img_path = database.delete_prediction(report_id)
        
        # 1. Delete main image
        if img_path:
            abs_img_path = os.path.join(app.root_path, 'static', img_path)
            if os.path.exists(abs_img_path):
                try:
                    os.remove(abs_img_path)
                except Exception as e:
                    print(f"[-] Failed to delete physical upload image: {e}")
                    
        # 2. Delete intermediate CV stages
        filename_only = os.path.basename(img_path)
        uuid_prefix = filename_only.split('_')[0]
        stages = ['equalized', 'enhanced', 'edges', 'contours']
        for stage in stages:
            stage_path = os.path.join(config.PREPROCESS_VIS_DIR, f"{uuid_prefix}_{stage}.jpg")
            if os.path.exists(stage_path):
                try:
                    os.remove(stage_path)
                except Exception as e:
                    print(f"[-] Failed to delete intermediate stage {stage}: {e}")
                    
        flash(f"Record #{report_id} successfully deleted.", 'success')
    else:
        flash(f"Record #{report_id} not found.", 'danger')
        
    return redirect(url_for('history'))

@app.route('/export/pdf/<int:report_id>')
def export_pdf(report_id):
    """Generates and downloads a ReportLab PDF assessment report."""
    pred_data = database.get_prediction_by_id(report_id)
    if not pred_data:
        flash("Record not found.", 'danger')
        return redirect(url_for('history'))
        
    pdf_filename = f"report_{report_id}.pdf"
    pdf_path = os.path.join(config.REPORTS_DIR, pdf_filename)
    
    try:
        generate_pdf_report(pred_data, pdf_path, app.root_path)
        return send_file(pdf_path, as_attachment=True, download_name=pdf_filename)
    except Exception as e:
        flash(f"PDF compilation failed: {str(e)}", 'danger')
        return redirect(url_for('report', report_id=report_id))

@app.route('/export/csv')
def export_csv():
    """Generates and downloads prediction history as a CSV file."""
    records = database.get_predictions(limit=1000)
    
    # Create an in-memory string buffer
    si = io.StringIO()
    cw = csv.writer(si)
    
    # Header row
    cw.writerow(['ID', 'Timestamp', 'Image Name', 'Fruit Type', 'Quality Rating', 'Confidence Score', 'Prediction Time (s)', 'Resolution', 'File Size', 'Recommendation'])
    
    # Data rows
    for r in records:
        cw.writerow([
            r['id'],
            r['timestamp'],
            r['image_name'],
            r['fruit_name'],
            r['quality'],
            f"{r['confidence'] * 100:.2f}%" if r['confidence'] <= 1.0 else f"{r['confidence']:.2f}%",
            r['prediction_time'],
            r['resolution'],
            r['image_size'],
            r['recommendation']
        ])
        
    output = si.getvalue()
    return Response(
        output,
        mimetype="text/csv",
        headers={"Content-disposition": "attachment; filename=producevision_history.csv"}
    )

@app.route('/about')
def about():
    """Renders the About portfolio page."""
    return render_template('about.html')

@app.route('/live-scanner')
def live_scanner():
    """Renders the live webcam scanner page."""
    return render_template('live_scanner.html')

@app.route('/api-docs')
def api_docs():
    """Renders the REST API documentation page."""
    return render_template('api_docs.html')

@app.route('/batch-upload')
def batch_upload():
    """Renders the batch image upload page."""
    return render_template('batch_upload.html')

@app.route('/conveyor-sim')
def conveyor_sim():
    """Renders the conveyor belt scanner simulator."""
    return render_template('conveyor_sim.html')

@app.route('/api/stats', methods=['GET'])
def api_stats():
    """Returns database and dashboard statistics as JSON."""
    try:
        stats = database.get_dashboard_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """REST API endpoint to assess fruit quality from an uploaded file."""
    if predictor.model is None:
        predictor.load_model()
        if predictor.model is None:
            return jsonify({'success': False, 'error': 'Classifier offline. Model cannot be loaded.'}), 503

    if 'file' not in request.files:
        return jsonify({'success': False, 'error': 'No file part in request.'}), 400
        
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'error': 'No file selected.'}), 400
        
    if file:
        filename = secure_filename(file.filename)
        import uuid
        unique_filename = f"{uuid.uuid4()}_{filename}"
        file_path = os.path.join(config.UPLOADS_DIR, unique_filename)
        
        try:
            file.save(file_path)
        except Exception as e:
            return jsonify({'success': False, 'error': f"Failed to save file: {str(e)}"}), 500
            
        # OpenCV Header validation
        if not validate_image(file_path):
            if os.path.exists(file_path):
                os.remove(file_path)
            return jsonify({'success': False, 'error': 'Invalid file. Please upload a valid image (PNG, JPG, JPEG).'}), 400
            
        # Perform prediction
        result = predictor.predict(file_path)
        
        if not result['success']:
            if os.path.exists(file_path):
                os.remove(file_path)
            return jsonify({'success': False, 'error': result['error']}), 500
            
        # Save predictions to SQLite database conditionally
        relative_img_path = f"uploads/{unique_filename}"
        save_db = request.form.get('save_db', 'true').lower() == 'true'
        inserted_id = None
        
        if save_db:
            inserted_id = database.save_prediction(
                image_name=filename,
                image_path=relative_img_path,
                fruit_name=result['fruit_name'],
                quality=result['quality'],
                confidence=result['confidence'],
                prediction_time=result['prediction_time'],
                image_size=result['file_size'],
                resolution=result['resolution'],
                recommendation=result['recommendation'],
                probabilities=result['probabilities']
            )
        
        return jsonify({
            'success': True,
            'report_id': inserted_id,
            'fruit_name': result['fruit_name'],
            'quality': result['quality'],
            'confidence': result['confidence'],
            'prediction_time': result['prediction_time'],
            'file_size': result['file_size'],
            'resolution': result['resolution'],
            'recommendation': result['recommendation'],
            'probabilities': result['probabilities'],
            'image_path': relative_img_path
        })

@app.route('/api/simulate-scan', methods=['GET'])
def api_simulate_scan():
    """Simulates scanning a fruit by creating a mock image and running the CV pipeline."""
    import cv2
    import numpy as np
    import uuid
    
    fruit = request.args.get('fruit', 'apple').lower()
    quality = request.args.get('quality', 'Fresh').capitalize()
    confidence = float(request.args.get('confidence', 0.90))
    
    # 1. Create a dummy BGR image representing the fruit
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    # Background color (dark slate gray)
    img[:] = (20, 18, 15)
    
    # Select color and draw shape
    color = (50, 50, 200) # Red-ish BGR for apple
    if fruit == 'banana':
        color = (50, 200, 200) # Yellow-ish BGR
    elif fruit == 'orange':
        color = (50, 128, 240) # Orange-ish BGR
        
    # Draw simple fruit circle
    cv2.circle(img, (150, 150), 90, color, -1)
    
    # Draw some spots if rotten
    if quality == 'Rotten':
        cv2.circle(img, (120, 120), 12, (25, 45, 65), -1)
        cv2.circle(img, (180, 170), 15, (25, 45, 65), -1)
        cv2.circle(img, (140, 200), 10, (25, 45, 65), -1)
        
    # Save the simulated image
    uuid_prefix = str(uuid.uuid4())
    filename = f"sim_{uuid_prefix}_{fruit}_{quality.lower()}.jpg"
    file_path = os.path.join(config.UPLOADS_DIR, filename)
    
    try:
        cv2.imwrite(file_path, img)
    except Exception as e:
        return jsonify({'success': False, 'error': f"Failed to save simulated image: {str(e)}"}), 500
        
    # 2. Run the real CV preprocessing pipeline (to save visual stages)
    try:
        from opencv_utils import preprocess_image_pipeline
        preprocess_results = preprocess_image_pipeline(file_path, save_vis=True)
    except Exception as e:
        if os.path.exists(file_path):
            os.remove(file_path)
        return jsonify({'success': False, 'error': f"Preprocessing failed: {str(e)}"}), 500
        
    # 3. Save prediction to SQLite database
    # Construct mock probabilities dictionary
    classes = config.DEFAULT_CLASSES
    target_class = f"{quality.lower()}_{fruit}"
    if target_class not in classes:
        target_class = classes[0]
        
    probabilities = {}
    remaining_prob = 1.0 - confidence
    other_classes = [c for c in classes if c != target_class]
    
    probabilities[target_class] = confidence
    for c in other_classes:
        probabilities[c] = remaining_prob / len(other_classes)
        
    recommendation = ""
    if quality == 'Fresh':
        recommendation = f"Fresh {fruit.capitalize()}. Suitable for consumption. Keep refrigerated to maintain freshness."
    else:
        recommendation = f"Rotten {fruit.capitalize()}. Not suitable for consumption. Discard immediately to prevent contamination."
        
    relative_img_path = f"uploads/{filename}"
    prediction_time = 0.05 + np.random.uniform(0.01, 0.05) # Simulated duration
    
    inserted_id = database.save_prediction(
        image_name=filename,
        image_path=relative_img_path,
        fruit_name=fruit.capitalize(),
        quality=quality,
        confidence=confidence,
        prediction_time=prediction_time,
        image_size=preprocess_results['file_size_kb'],
        resolution=preprocess_results['original_resolution'],
        recommendation=recommendation,
        probabilities=probabilities
    )
    
    return jsonify({
        'success': True,
        'report_id': inserted_id,
        'fruit_name': fruit.capitalize(),
        'quality': quality,
        'confidence': confidence,
        'prediction_time': prediction_time,
        'file_size': preprocess_results['file_size_kb'],
        'resolution': preprocess_results['original_resolution'],
        'recommendation': recommendation,
        'probabilities': probabilities,
        'image_path': relative_img_path
    })

@app.errorhandler(413)
def request_entity_too_large(error):
    flash('File is too large. Maximum size allowed is 16MB.', 'danger')
    return redirect(url_for('upload')), 413

@app.errorhandler(404)
def page_not_found(error):
    return render_template('index.html'), 404

if __name__ == '__main__':
    app.run(debug=True, host='127.0.0.1', port=5000)
