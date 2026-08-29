import os
import pandas as pd
from flask import Flask, render_template, request, redirect, url_for, send_file, session
from werkzeug.utils import secure_filename
import sys

# Add src/ to python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), 'src')))
from predict import DDoSDetector

app = Flask(__name__)
app.secret_key = 'ddos_detection_secure_key_123'
app.config['UPLOAD_FOLDER'] = os.path.join(os.path.dirname(__file__), 'uploads')
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024 # 16MB max upload
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

# Initialize detector
detector = DDoSDetector()

# Helper to check if models are trained
def is_system_ready():
    return detector.models_loaded

@app.route('/')
def index():
    if not is_system_ready():
        # Render a setup wizard page if models are not trained
        return render_template('setup.html', error=getattr(detector, 'error_message', 'No models loaded.'))
    
    # Load comparison results to display on the dashboard
    try:
        models_dir = os.path.join(os.path.dirname(__file__), 'models')
        df_compare = pd.read_csv(os.path.join(models_dir, 'comparison_results.csv'))
        comparison_table = df_compare.to_dict(orient='records')
        
        # Sort by F1 score to get best ones
        best_bin = df_compare[df_compare['Task'] == 'Binary'].sort_values(by='F1 Score', ascending=False).iloc[0].to_dict()
        best_multi = df_compare[df_compare['Task'] == 'Multiclass'].sort_values(by='F1 Score', ascending=False).iloc[0].to_dict()
    except Exception as e:
        comparison_table = []
        best_bin = {'Model Name': 'Unknown', 'Feature Type': 'Unknown', 'F1 Score': 0.0, 'Accuracy': 0.0}
        best_multi = {'Model Name': 'Unknown', 'Feature Type': 'Unknown', 'F1 Score': 0.0, 'Accuracy': 0.0}
        
    return render_template(
        'index.html', 
        comparison_table=comparison_table,
        best_bin=best_bin,
        best_multi=best_multi,
        system_ready=True
    )

@app.route('/predict', methods=['GET', 'POST'])
def predict():
    if not is_system_ready():
        return redirect(url_for('index'))
        
    if request.method == 'POST':
        # Check if manual prediction or CSV upload
        prediction_type = request.form.get('prediction_type')
        
        if prediction_type == 'manual':
            # Extract manual values
            try:
                features = {
                    'Destination Port': int(request.form.get('Destination_Port', 80)),
                    'Flow Duration': int(request.form.get('Flow_Duration', 1000)),
                    'Total Fwd Packets': int(request.form.get('Total_Fwd_Packets', 10)),
                    'Total Backward Packets': int(request.form.get('Total_Backward_Packets', 10)),
                    'Fwd Packet Length Max': float(request.form.get('Fwd_Packet_Length_Max', 64.0)),
                    'Fwd Packet Length Mean': float(request.form.get('Fwd_Packet_Length_Mean', 64.0)),
                    'Bwd Packet Length Max': float(request.form.get('Bwd_Packet_Length_Max', 64.0)),
                    'Bwd Packet Length Mean': float(request.form.get('Bwd_Packet_Length_Mean', 64.0)),
                    'Flow Bytes/s': float(request.form.get('Flow_Bytes_s', 128000.0)),
                    'Flow Packets/s': float(request.form.get('Flow_Packets_s', 20.0)),
                    'SYN Flag Count': int(request.form.get('SYN_Flag_Count', 0)),
                    'ACK Flag Count': int(request.form.get('ACK_Flag_Count', 1))
                }
                
                # Perform prediction
                res = detector.predict_single(features)
                
                # Render result page with single prediction
                return render_template('result.html', prediction_type='manual', result=res, features=features)
            except Exception as e:
                return render_template('predict.html', error=f"Inference error: {e}", features_list=detector.selected_features)
                
        elif prediction_type == 'batch':
            # Handle file upload
            if 'csv_file' not in request.files:
                return render_template('predict.html', error="No file part in the upload.", features_list=detector.selected_features)
                
            file = request.files['csv_file']
            if file.filename == '':
                return render_template('predict.html', error="No file selected.", features_list=detector.selected_features)
                
            if file and file.filename.endswith('.csv'):
                try:
                    filename = secure_filename(file.filename)
                    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                    file.save(filepath)
                    
                    # Predict batch
                    df_res = detector.predict_batch(filepath)
                    
                    # Save results to a CSV for download later
                    out_filename = f"predictions_{filename}"
                    out_filepath = os.path.join(app.config['UPLOAD_FOLDER'], out_filename)
                    df_res.to_csv(out_filepath, index=False)
                    
                    session['batch_results_file'] = out_filepath
                    
                    # Convert to HTML-renderable records
                    records = df_res.to_dict(orient='records')
                    total_records = len(records)
                    attack_count = df_res['Classification'].str.contains('DDoS').sum()
                    benign_count = total_records - attack_count
                    attack_percentage = (attack_count / total_records) * 100 if total_records > 0 else 0
                    
                    batch_summary = {
                        'total': total_records,
                        'attack': attack_count,
                        'benign': benign_count,
                        'attack_percentage': f"{attack_percentage:.1f}%",
                        'filename': filename,
                        'model_bin': f"{detector.best_config['binary']['model_name']}",
                        'model_multi': f"{detector.best_config['multiclass']['model_name']}"
                    }
                    
                    return render_template(
                        'result.html', 
                        prediction_type='batch', 
                        records=records[:100], # limit display to top 100 records for UI performance
                        batch_summary=batch_summary
                    )
                except Exception as e:
                    return render_template('predict.html', error=f"Error processing CSV: {e}", features_list=detector.selected_features)
            else:
                return render_template('predict.html', error="Invalid file format. Please upload a CSV file.", features_list=detector.selected_features)
                
    return render_template('predict.html', features_list=detector.selected_features)

@app.route('/download_predictions')
def download_predictions():
    filepath = session.get('batch_results_file')
    if filepath and os.path.exists(filepath):
        return send_file(filepath, as_attachment=True, download_name="DDoS_Prediction_Results.csv")
    return redirect(url_for('predict'))

@app.route('/about')
def about():
    # If models are loaded, load best configuration metadata to show on the About page
    best_config = getattr(detector, 'best_config', None)
    return render_template('about.html', best_config=best_config, system_ready=is_system_ready())

if __name__ == '__main__':
    # Force reload of models in case they were trained while Flask was running
    @app.before_request
    def check_detector():
        if not detector.models_loaded:
            detector.load_models()
            
    app.run(host='0.0.0.0', port=5000, debug=True)
