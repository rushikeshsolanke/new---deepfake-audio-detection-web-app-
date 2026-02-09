import os
import time
import tempfile
import librosa
import librosa.display
import numpy as np
import matplotlib.pyplot as plt
from flask import Flask, request, render_template, redirect, url_for, session, flash, send_file, make_response
# tensorflow and keras imports removed for TFLite/Vercel compatibility
# load_img and img_to_array moved to where they are used or imported from tflite-compatible ways
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from datetime import datetime
import pdfkit
import sqlite3
from database import get_db_connection, init_db

# Initialize database on startup
init_db()



app = Flask(__name__,
            static_folder="static",
            template_folder="templates")
app.secret_key ="deepfake"

path_to_wkhtmltopdf = os.path.join(app.static_folder, 'wkhtmltopdf.exe')
config = pdfkit.configuration(wkhtmltopdf=path_to_wkhtmltopdf)

def login_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            flash('Please log in to access this page.', 'warning')
            return redirect(url_for('login'))
        return f(*args, **kwargs)
    return decorated_function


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

class_names = ['Real','Fake']
def create_spectrogram(file):
    # Save the uploaded file to a temporary location
    try:
        # Get extension from filename
        ext = os.path.splitext(file.filename)[1]
        
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as temp_file:
            file.save(temp_file.name)
            audio_file = temp_file.name

        fig = plt.figure()
        ax = fig.add_subplot(1, 1, 1)

        fig.subplots_adjust(left=0, right=1, bottom=0, top=1)

        y, sr = librosa.load(audio_file)
        ms = librosa.feature.melspectrogram(y=y, sr=sr)
        log_ms = librosa.power_to_db(ms, ref=np.max)
        librosa.display.specshow(log_ms, sr=sr)
        
        # Use absolute path for saving
        spectrogram_path = os.path.join(app.static_folder, 'melspectrogram.png')
        plt.savefig(spectrogram_path)
        plt.close(fig)
        
        from PIL import Image
        img = Image.open(spectrogram_path).convert('RGB')
        img = img.resize((224, 224))
        
        # Clean up temp file
        if os.path.exists(audio_file):
            os.unlink(audio_file)
            
        return img
    except Exception as e:
        print(f"Error creating spectrogram: {e}")
        raise  


try:
    # Try to use tflite_runtime first (lighter for deployment)
    import tflite_runtime.interpreter as tflite
except ImportError:
    # Fallback to full tensorflow (for local development)
    from tensorflow import lite as tflite

import numpy as np

# Load TFLite model at startup if possible (in a real server environment)
# But here we load it in the route for consistency with previous setup
def get_tflite_interpreter():
    model_path = os.path.join(os.path.dirname(__file__), 'saved_model', 'model.tflite')
    interpreter = tflite.Interpreter(model_path=model_path)
    interpreter.allocate_tensors()
    return interpreter

def predictions(image_data, interpreter=None):
    if interpreter is None:
        interpreter = get_tflite_interpreter()

    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    img_array = np.array(image_data).astype('float32') / 255.0
    img_batch = np.expand_dims(img_array, axis=0)

    interpreter.set_tensor(input_details[0]['index'], img_batch)
    interpreter.invoke()
    
    prediction = interpreter.get_tensor(output_details[0]['index'])
    class_label = np.argmax(prediction)
    return class_label, prediction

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



@app.route("/download_report", methods=["POST"])
@login_required
def download_report():
    detection_message = request.form['detection_message']
    percentage = request.form['percentage']
    fake_percentage = request.form.get('fake_percentage', 'N/A')
    execution_time = request.form['execution_time']
    audio_path = request.form['audio_path']
    today_date = datetime.today().strftime('%Y-%m-%d')
    
    rendered = render_template("download_report.html", detection_message=detection_message, percentage=percentage, fake_percentage=fake_percentage, execution_time=execution_time, audio_path=audio_path, today_date=today_date)
    
    # Convert the rendered HTML to a PDF
    pdf = pdfkit.from_string(rendered, False, configuration=config)
    response = make_response(pdf)
    response.headers['Content-Type'] = 'application/pdf'
    response.headers['Content-Disposition'] = 'attachment; filename=report.pdf'
    return response


@app.route("/upload", methods=["GET", "POST"])
@login_required
def upload():
    # TFLite interpreter is created on-demand in predictions() or here
    try:
        interpreter = get_tflite_interpreter()
    except Exception as e:
        print(f"Error initializing TFLite: {e}")
        flash(f'Error initializing engine: {str(e)}', 'danger')
        return render_template("audio_upload.html")

    if request.method == "POST":
        # Handle wav or mp3 file upload
        file = request.files.get("audio_file")
        if file and file.filename and (file.filename.lower().endswith(".wav") or file.filename.lower().endswith(".mp3")):
            try:
                print('file uploaded')
                start_time = time.time()
                spec = create_spectrogram(file)
                print('spec created')
                
                class_label, prediction = predictions(spec, interpreter)
                print(f"Result: {class_names[class_label]}")
                
                # Calculate percentages
                real_prob = prediction[0][0] * 100
                fake_prob = prediction[0][1] * 100
                
                # We want to show the confidence of the detected class
                confidence = prediction[0][class_label] * 100
                
                detection_message = f"Detection Result: {class_names[class_label]}"
                end_time = time.time()
                execution_time = round(end_time - start_time, 2)
                
                percentage = "%.2f" % confidence
                fake_percentage = "%.2f" % fake_prob
                
                return render_template("audio_Result.html", 
                                     detection_message=detection_message, 
                                     percentage=percentage, 
                                     fake_percentage=fake_percentage, # Pass explicit fake %
                                     execution_time=execution_time, 
                                     audio_path=file.filename)
            except Exception as e:
                print(f"Error processing audio: {e}")
                import traceback
                traceback.print_exc()
                flash(f'Error processing audio file: {str(e)}', 'danger')
                return render_template("audio_upload.html")
        
        flash('Please upload a valid .wav or .mp3 audio file.', 'danger')
        return render_template("audio_upload.html")

    return render_template("audio_upload.html")


if __name__ == "__main__":
    app.run(host='0.0.0.0', port=5000, debug=True)