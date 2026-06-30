import sqlite3
import os
import json
from datetime import datetime
from config import DATABASE_PATH

def get_db_connection():
    """Returns a SQLite database connection with row factory enabled."""
    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database and creates the predictions table if it doesn't exist."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Create predictions table with probabilities column
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            image_name TEXT NOT NULL,
            image_path TEXT NOT NULL,
            fruit_name TEXT NOT NULL,
            quality TEXT NOT NULL,
            confidence REAL NOT NULL,
            prediction_time REAL NOT NULL,
            image_size TEXT NOT NULL,
            resolution TEXT NOT NULL,
            recommendation TEXT NOT NULL,
            probabilities TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    conn.commit()
    conn.close()
    print("[+] Database initialized successfully.")

def save_prediction(image_name, image_path, fruit_name, quality, confidence, 
                    prediction_time, image_size, resolution, recommendation, probabilities):
    """
    Saves a prediction record to the database.
    Returns the ID of the newly inserted row.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # Serialize probabilities dictionary to a JSON string
    probs_json = json.dumps(probabilities)
    
    cursor.execute('''
        INSERT INTO predictions (
            image_name, image_path, fruit_name, quality, confidence, 
            prediction_time, image_size, resolution, recommendation, probabilities
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (image_name, image_path, fruit_name, quality, confidence, 
          prediction_time, image_size, resolution, recommendation, probs_json))
    
    inserted_id = cursor.lastrowid
    conn.commit()
    conn.close()
    return inserted_id

def get_predictions(search_query=None, limit=100):
    """
    Retrieves predictions from the database.
    If search_query is provided, filters by fruit name or quality.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    if search_query:
        query = f"%{search_query}%"
        cursor.execute('''
            SELECT * FROM predictions 
            WHERE fruit_name LIKE ? OR quality LIKE ? 
            ORDER BY timestamp DESC LIMIT ?
        ''', (query, query, limit))
    else:
        cursor.execute('SELECT * FROM predictions ORDER BY timestamp DESC LIMIT ?', (limit,))
        
    rows = cursor.fetchall()
    predictions = []
    for row in rows:
        r_dict = dict(row)
        # Deserialize JSON probabilities
        if r_dict.get('probabilities'):
            r_dict['probabilities'] = json.loads(r_dict['probabilities'])
        else:
            r_dict['probabilities'] = {}
        predictions.append(r_dict)
        
    conn.close()
    return predictions

def get_prediction_by_id(pred_id):
    """Retrieves a single prediction record by ID."""
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('SELECT * FROM predictions WHERE id = ?', (pred_id,))
    row = cursor.fetchone()
    conn.close()
    
    if row:
        r_dict = dict(row)
        if r_dict.get('probabilities'):
            r_dict['probabilities'] = json.loads(r_dict['probabilities'])
        else:
            r_dict['probabilities'] = {}
        return r_dict
    return None

def delete_prediction(pred_id):
    """
    Deletes a prediction record by ID.
    Returns the image_path of the deleted record.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    cursor.execute('SELECT image_path FROM predictions WHERE id = ?', (pred_id,))
    row = cursor.fetchone()
    image_path = row['image_path'] if row else None
    
    if image_path:
        cursor.execute('DELETE FROM predictions WHERE id = ?', (pred_id,))
        conn.commit()
        
    conn.close()
    return image_path

def get_dashboard_stats():
    """
    Aggregates database entries to compile dashboard analytics.
    Returns a dictionary of statistics and timeseries data for Chart.js.
    """
    conn = get_db_connection()
    cursor = conn.cursor()
    
    # 1. Total Processed
    cursor.execute('SELECT COUNT(*) as count FROM predictions')
    total_processed = cursor.fetchone()['count']
    
    if total_processed == 0:
        conn.close()
        return {
            'total_processed': 0,
            'fresh_count': 0,
            'rotten_count': 0,
            'most_frequent_fruit': 'N/A',
            'avg_confidence': 0.0,
            'recent_predictions': [],
            'timeline_labels': [],
            'timeline_data': [],
            'fruit_labels': [],
            'fruit_data': [],
            'quality_data': [0, 0]
        }
        
    # 2. Quality Counts
    cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE quality = 'Fresh'")
    fresh_count = cursor.fetchone()['count']
    
    cursor.execute("SELECT COUNT(*) as count FROM predictions WHERE quality = 'Rotten'")
    rotten_count = cursor.fetchone()['count']
    
    # 3. Average Confidence
    cursor.execute('SELECT AVG(confidence) as avg_conf FROM predictions')
    avg_confidence = cursor.fetchone()['avg_conf']
    # Scale to percentage for display
    avg_confidence = round(avg_confidence * 100, 2) if avg_confidence else 0.0
    
    # 4. Most Frequent Fruit
    cursor.execute('''
        SELECT fruit_name, COUNT(fruit_name) as count 
        FROM predictions 
        GROUP BY fruit_name 
        ORDER BY count DESC LIMIT 1
    ''')
    row = cursor.fetchone()
    most_frequent_fruit = f"{row['fruit_name']} ({row['count']})" if row else 'N/A'
    
    # 5. Recent Predictions (last 5)
    cursor.execute('SELECT * FROM predictions ORDER BY timestamp DESC LIMIT 5')
    recent_predictions = []
    for r in cursor.fetchall():
        r_dict = dict(r)
        if r_dict.get('probabilities'):
            r_dict['probabilities'] = json.loads(r_dict['probabilities'])
        recent_predictions.append(r_dict)
    
    # 6. Fruit Distribution
    cursor.execute('SELECT fruit_name, COUNT(*) as count FROM predictions GROUP BY fruit_name')
    fruit_distribution = cursor.fetchall()
    fruit_labels = [r['fruit_name'] for r in fruit_distribution]
    fruit_data = [r['count'] for r in fruit_distribution]
    
    # 7. Timeline data
    cursor.execute('''
        SELECT DATE(timestamp) as date_val, COUNT(*) as count 
        FROM predictions 
        GROUP BY date_val 
        ORDER BY date_val ASC LIMIT 7
    ''')
    timeline_rows = cursor.fetchall()
    timeline_labels = [datetime.strptime(r['date_val'], '%Y-%m-%d').strftime('%b %d') for r in timeline_rows]
    timeline_data = [r['count'] for r in timeline_rows]
    
    conn.close()
    
    return {
        'total_processed': total_processed,
        'fresh_count': fresh_count,
        'rotten_count': rotten_count,
        'most_frequent_fruit': most_frequent_fruit,
        'avg_confidence': avg_confidence,
        'recent_predictions': recent_predictions,
        'timeline_labels': timeline_labels,
        'timeline_data': timeline_data,
        'fruit_labels': fruit_labels,
        'fruit_data': fruit_data,
        'quality_data': [fresh_count, rotten_count]
    }

if __name__ == '__main__':
    init_db()
