import os
import time
import numpy as np
from PIL import Image
from pydub import AudioSegment
from flask import Flask, request, render_template, redirect, url_for, session, flash, send_file, make_response
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from datetime import datetime
import pdfkit
import sqlite3
from database import get_db_connection, init_db

# Use ai_edge_litert for Python 3.12 compatibility
import ai_edge_litert.interpreter as ai_litert

import tempfile

# Initialize database on startup
init_db()

app = Flask(__name__,
            static_folder="static",
            template_folder="templates")
app.secret_key ="deepfake"

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function

class_names = ['Real','Fake']

def create_spectrogram(file):
    try:
        # Load audio using pydub
        ext = os.path.splitext(file.filename)[1].lower()[1:]
        audio = AudioSegment.from_file(file, format=ext)
        
        # Standardize: Mono, 22050Hz
        audio = audio.set_frame_rate(22050).set_channels(1)
        samples = np.array(audio.get_array_of_samples()).astype(np.float32)

        # Basic Spectrogram using FFT
        window_size = 1024
        stride = 512
        spectrogram = []
        for i in range(0, len(samples) - window_size, stride):
            window = samples[i:i+window_size] * np.hanning(window_size)
            fft_res = np.abs(np.fft.rfft(window))
            spectrogram.append(fft_res)
            
        spec_array = np.array(spectrogram).T
        
        # Log scaling
        log_spec = 10 * np.log10(np.maximum(spec_array, 1e-10))
        
        # Normalize to 0-255
        spec_min, spec_max = log_spec.min(), log_spec.max()
        if spec_max > spec_min:
            log_spec_norm = (log_spec - spec_min) / (spec_max - spec_min)
        else:
            log_spec_norm = np.zeros_like(log_spec)
        
        log_spec_norm = (log_spec_norm * 255).astype(np.uint8)
        
        # Create image and resize
        img = Image.fromarray(log_spec_norm).convert('RGB')
        img = img.resize((224, 224))
        
        # Save to /tmp for Vercel compatibility
        spectrogram_path = os.path.join(tempfile.gettempdir(), 'melspectrogram.png')
        img.save(spectrogram_path)
            
        return img
    except Exception as e:
        print(f"Error creating spectrogram: {e}")
        import traceback
        traceback.print_exc()
        raise  

def get_tflite_interpreter():
    model_path = os.path.join(os.path.dirname(__file__), 'saved_model', 'model.tflite')
    interpreter = ai_litert.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

def predictions(image_data, interpreter=None):
    if interpreter is None:
        interpreter = get_tflite_interpreter()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    img_array = np.array(image_data.convert('RGB')).astype('float32') / 255.0
    img_input = np.expand_dims(img_array, axis=0)

    interpreter.set_tensor(input_details[0]['index'], img_input)
    interpreter.invoke()
    
    prediction = interpreter.get_tensor(output_details[0]['index'])
    class_label = np.argmax(prediction)
    return class_label, prediction

@app.route('/get_spectrogram')
def get_spectrogram():
    spectrogram_path = os.path.join(tempfile.gettempdir(), 'melspectrogram.png')
    if os.path.exists(spectrogram_path):
        return send_file(spectrogram_path, mimetype='image/png')
    return "No spectrogram found", 404

@app.route('/favicon.ico')
def favicon():
    return send_file(os.path.join(app.static_folder, 'assets', 'img', 'download.png'), mimetype='image/png')

@app.route("/")
@app.route("/home", methods=["GET", "POST"])
def home():
        return render_template("home.html")

@app.route("/about")
def about():
    return render_template("about.html")

@app.route("/features")
def features():
    return render_template("features.html")

@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form['username']
        password = request.form['password']
        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        if user and check_password_hash(user['password'], password):
            session['username'] = username
            return redirect(url_for("home"))
        flash('Invalid username or password', 'danger')
    return render_template("login.html")

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        full_name = request.form['full_name']
        email = request.form['email']
        username = request.form['username']
        password = request.form['password']
        confirm_password = request.form['confirm_password']

        if password != confirm_password:
            flash('Passwords do not match', 'danger')
            return render_template("registration.html")

        conn = get_db_connection()
        user = conn.execute('SELECT * FROM users WHERE username = ? OR email = ?', (username, email)).fetchone()
        if user:
            flash('Username or email already exists', 'danger')
        else:
            conn.execute('INSERT INTO users (full_name, email, username, password) VALUES (?, ?, ?, ?)',
                         (full_name, email, username, generate_password_hash(password)))
            conn.commit()
            conn.close()
            flash('Registration successful! Please log in.', 'success')
            return redirect(url_for("login"))
        conn.close()
    return render_template("registration.html")

@app.route("/logout")
@login_required
def logout():
    session.pop('username', None)
    flash('You have been logged out.', 'success')
    return redirect(url_for("login"))

@app.route("/download_report", methods=["POST"])
@login_required
def download_report():
    try:
        detection_message = request.form['detection_message']
        percentage = request.form['percentage']
        fake_percentage = request.form.get('fake_percentage', 'N/A')
        execution_time = request.form['execution_time']
        audio_path = request.form['audio_path']
        today_date = datetime.today().strftime('%Y-%m-%d')
        
        rendered = render_template("download_report.html", detection_message=detection_message, percentage=percentage, fake_percentage=fake_percentage, execution_time=execution_time, audio_path=audio_path, today_date=today_date)
        
        # In cloud environments, wkhtmltopdf is often missing. We wrap it in try-except.
        pdf = pdfkit.from_string(rendered, False)
        response = make_response(pdf)
        response.headers['Content-Type'] = 'application/pdf'
        response.headers['Content-Disposition'] = 'attachment; filename=report.pdf'
        return response
    except Exception as e:
        print(f"PDF Error: {e}")
        flash("PDF generation is not available in the cloud. Please take a screenshot of your result.", "info")
        return redirect(url_for('home'))

@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    try:
        interpreter = get_tflite_interpreter()
    except Exception as e:
        print(f"Error initializing TFLite: {e}")
        flash(f'Error initializing engine: {str(e)}', 'danger')
        return render_template("audio_upload.html")

    if request.method == "POST":
        file = request.files.get("audio_file")
        if file and file.filename and (file.filename.lower().endswith(".wav") or file.filename.lower().endswith(".mp3")):
            try:
                print('file uploaded')
                start_time = time.time()
                spec = create_spectrogram(file)
                
                class_label, prediction = predictions(spec, interpreter)
                
                real_prob = prediction[0][0] * 100
                fake_prob = prediction[0][1] * 100
                confidence = prediction[0][class_label] * 100
                
                detection_message = f"Detection Result: {class_names[class_label]}"
                end_time = time.time()
                execution_time = round(end_time - start_time, 2)
                
                percentage = "%.2f" % confidence
                fake_percentage = "%.2f" % fake_prob
                
                return render_template("audio_Result.html", 
                                     detection_message=detection_message, 
                                     percentage=percentage, 
                                     fake_percentage=fake_percentage,
                                     execution_time=execution_time, 
                                     audio_path=file.filename)
            except Exception as e:
                import traceback
                traceback.print_exc()
                flash(f'Error processing audio file: {str(e)}', 'danger')
                return render_template("audio_upload.html")
        
        flash('Please upload a valid .wav or .mp3 audio file.', 'danger')
        return render_template("audio_upload.html")

    return render_template("audio_upload.html")

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)