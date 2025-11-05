from flask import Flask, request, jsonify, render_template, url_for, redirect, session
from flask_cors import CORS
from flask_sqlalchemy import SQLAlchemy
import os
import json
import torch
import torch.nn as nn
from PIL import Image
import numpy as np
import re
import io
import exifread
import cv2

app = Flask(__name__)
CORS(app)
app.secret_key = os.environ.get('APP_SECRET_KEY', 'dev-secret-key')

# Configure SQLite database path
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///deepfake_data.db'
db = SQLAlchemy(app)

# SQLite models
class Upload(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    filename = db.Column(db.String(255), nullable=False)
    result = db.Column(db.String(10), nullable=False)

class ChatLog(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_message = db.Column(db.Text, nullable=False)
    bot_response = db.Column(db.Text, nullable=False)

# Create tables at startup (after models are defined)
with app.app_context():
    db.create_all()

# ---------- Simple JSON auth storage ----------
_USERS_PATH = os.path.join(os.path.dirname(__file__), 'users.json')

def _load_users():
    if not os.path.exists(_USERS_PATH):
        return {}
    try:
        with open(_USERS_PATH, 'r', encoding='utf-8') as f:
            return json.load(f) or {}
    except Exception:
        return {}

def _save_users(users):
    with open(_USERS_PATH, 'w', encoding='utf-8') as f:
        json.dump(users, f, indent=2)

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            error = 'Username and password are required.'
        else:
            users = _load_users()
            if username in users:
                error = 'User already exists.'
            else:
                users[username] = {'password': password}
                _save_users(users)
                session['user'] = username
                return redirect(url_for('home'))
    return render_template('signup.html', error=error)

@app.route('/login', methods=['GET', 'POST'])
def login():
    error = None
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        users = _load_users()
        if username in users and users[username].get('password') == password:
            session['user'] = username
            return redirect(url_for('home'))
        error = 'Invalid credentials.'
    return render_template('login.html', error=error)

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('home'))

# Model definition (from deep.py)
class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        self.fc_layers = nn.Sequential(
            nn.Linear(64*8*8, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1)
        x = self.fc_layers(x)
        return x

device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SimpleCNN().to(device)
model_path = os.path.normpath(os.path.join(os.path.dirname(__file__), '..', 'cnn_faceforensics_best.pth'))
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# Lightweight preprocessing (resize -> tensor -> normalize)
_MEAN = np.array([0.5, 0.5, 0.5], dtype=np.float32)
_STD = np.array([0.5, 0.5, 0.5], dtype=np.float32)

def _preprocess(pil_image: Image.Image) -> torch.Tensor:
    img = pil_image.convert('RGB').resize((64, 64))
    arr = np.asarray(img, dtype=np.float32) / 255.0  # H W C in [0,1]
    arr = (arr - _MEAN) / _STD
    # to CHW
    chw = np.transpose(arr, (0, 1, 2))  # still HWC, adjust next line
    chw = np.transpose(arr, (2, 0, 1))  # C H W
    tensor = torch.from_numpy(chw).unsqueeze(0)  # 1 C H W
    return tensor

def predict_image_pil(pil_image):
    with torch.no_grad():
        tensor = _preprocess(pil_image).to(device)
        output = model(tensor)
        _, pred = torch.max(output, 1)
    return 'Real' if pred.item() == 0 else 'Fake'

# Keyword lists for lightweight detectors
_PHISHING_KEYWORDS = {
    'urgent','free','lottery','win','click here','discount','verify','limited','offer','password','account','bank','login'
}
_FAKE_NEWS_KEYWORDS = {
    'breaking','shocking','viral','miracle cure','exposed','you won\'t believe','banned','controversial','hoax','rumor','leaked','urgent'
}
_TOXIC_KEYWORDS = {
    'hate','stupid','idiot','dumb','loser','kill','trash','shut up','moron','ugly','worthless','garbage'
}
_URL_SUSPICIOUS_KEYWORDS = {'verify','login','account','bank','update','secure','confirm','unlock'}


def _count_keyword_hits(text: str, keywords: set) -> int:
    text_norm = text.lower()
    hits = 0
    for kw in keywords:
        pattern = r"\b" + re.escape(kw) + r"\b"
        if re.search(pattern, text_norm):
            hits += 1
    return hits

# ---------- JSON API endpoints ----------
@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({'error': 'No image file found.'}), 400
    file = request.files['file']
    try:
        img = Image.open(file.stream)
        result = predict_image_pil(img)
        upload_entry = Upload(filename=file.filename, result=result)
        db.session.add(upload_entry)
        db.session.commit()
        return jsonify({'result': result})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/detect/video', methods=['POST'])
def detect_video():
    if 'file' not in request.files:
        return jsonify({'error': 'No video file found.'}), 400
    file = request.files['file']
    try:
        # Save to temp file for OpenCV
        tmp_path = os.path.join(os.path.dirname(__file__), 'tmp_upload.mp4')
        file.save(tmp_path)
        cap = cv2.VideoCapture(tmp_path)
        if not cap.isOpened():
            return jsonify({'error': 'Unable to read video.'}), 400
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration = frame_count / float(fps) if fps else 0
        # Limit duration to avoid heavy processing
        max_seconds = 60
        seconds_to_read = min(duration, max_seconds) if duration else max_seconds
        sample_fps = 1  # analyze 1 frame per second
        step = int(max(1, round(fps / sample_fps)))
        real_count = 0
        fake_count = 0
        frames_analyzed = 0
        i = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if i % step == 0:
                sec = (i / fps) if fps else 0
                if sec > seconds_to_read:
                    break
                pred = _predict_ndarray_bgr(frame)
                if pred == 'Real':
                    real_count += 1
                else:
                    fake_count += 1
                frames_analyzed += 1
            i += 1
        cap.release()
        try:
            os.remove(tmp_path)
        except Exception:
            pass
        if frames_analyzed == 0:
            return jsonify({'error': 'No frames analyzed.'}), 400
        result = 'Real' if real_count >= fake_count else 'Fake'
        upload_entry = Upload(filename=file.filename, result=result)
        db.session.add(upload_entry)
        db.session.commit()
        return jsonify({'result': result, 'frames': frames_analyzed, 'real_frames': real_count, 'fake_frames': fake_count})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analyze/phishing', methods=['POST'])
def analyze_phishing():
    data = request.get_json(silent=True) or {}
    content = data.get('text', '')
    if not content:
        return jsonify({'error': 'No text provided.'}), 400
    hits = _count_keyword_hits(content, _PHISHING_KEYWORDS)
    if hits < 2:
        level = 'Safe'
        color = 'green'
    elif 2 < hits <= 5:
        level = 'Intermediate'
        color = 'yellow'
    else:
        level = 'High risk'
        color = 'red'
    return jsonify({'hits': hits, 'level': level, 'color': color})

@app.route('/analyze/url', methods=['POST'])
def analyze_url():
    data = request.get_json(silent=True) or {}
    text = data.get('text', '')
    if not text:
        return jsonify({'error': 'No text provided.'}), 400
    urls = re.findall(r"https?://[^\s]+", text)
    results = []
    for url in urls:
        try:
            domain_match = re.search(r"https?://([^/]+)", url)
            domain = domain_match.group(1).lower() if domain_match else ''
        except Exception:
            domain = ''
        score = 0
        if len(domain) > 25:
            score += 1
        if re.search(r"\d", domain):
            score += 1
        if '-' in domain:
            score += 1
        if any(k in url.lower() for k in _URL_SUSPICIOUS_KEYWORDS):
            score += 1
        if re.search(r"\.(ru|cn|tk|pw|top|xyz)$", domain):
            score += 1
        if re.search(r"https?://(bit\.ly|t\.co|goo\.gl|is\.gd|tinyurl\.com)/", url.lower()):
            score += 1
        if score <= 1:
            verdict = 'Likely Safe'
            icon = '✅'
        elif score <= 3:
            verdict = 'Suspicious URL'
            icon = '⚠️'
        else:
            verdict = 'High-Risk URL'
            icon = '🚫'
        results.append({'url': url, 'score': score, 'verdict': verdict, 'icon': icon})
    return jsonify({'results': results})

@app.route('/analyze/fakenews', methods=['POST'])
def analyze_fake_news():
    data = request.get_json(silent=True) or {}
    content = data.get('text', '')
    if not content:
        return jsonify({'error': 'No text provided.'}), 400
    hits = _count_keyword_hits(content, _FAKE_NEWS_KEYWORDS)
    if hits == 0:
        level = 'Likely Authentic'
    elif hits <= 2:
        level = 'Potentially Sensational'
    else:
        level = 'Suspicious/Clickbait'
    highlights = [kw for kw in _FAKE_NEWS_KEYWORDS if re.search(r"\b" + re.escape(kw) + r"\b", content.lower())]
    return jsonify({'hits': hits, 'level': level, 'highlights': highlights})

@app.route('/analyze/image-metadata', methods=['POST'])
def analyze_image_metadata():
    if 'file' not in request.files:
        return jsonify({'error': 'No image file found.'}), 400
    file = request.files['file']
    try:
        bytes_io = io.BytesIO(file.read())
        bytes_io.seek(0)
        tags = exifread.process_file(bytes_io, details=False)
        result = {
            'has_exif': bool(tags),
            'camera_model': str(tags.get('Image Model', '')),
            'datetime': str(tags.get('EXIF DateTimeOriginal', '')),
            'gps': bool(any(str(k).startswith('GPS ') for k in tags.keys()))
        }
        suspicious_reasons = []
        if not result['has_exif']:
            suspicious_reasons.append('No EXIF metadata present')
        if not result['camera_model']:
            suspicious_reasons.append('Missing camera model')
        if not result['datetime']:
            suspicious_reasons.append('Missing shooting date')
        if not result['gps']:
            suspicious_reasons.append('No GPS info')
        if len(suspicious_reasons) >= 2:
            verdict = 'Suspicious (possibly generated)'
        else:
            verdict = 'Likely Authentic Metadata'
        return jsonify({'metadata': result, 'verdict': verdict, 'notes': suspicious_reasons})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/analyze/toxicity', methods=['POST'])
def analyze_toxicity():
    data = request.get_json(silent=True) or {}
    content = data.get('text', '')
    if not content:
        return jsonify({'error': 'No text provided.'}), 400
    hits = _count_keyword_hits(content, _TOXIC_KEYWORDS)
    if hits == 0:
        level = 'Safe'
        color = 'green'
    elif hits <= 2:
        level = 'Mild Toxicity'
        color = 'yellow'
    else:
        level = 'High Toxicity'
        color = 'red'
    flagged = [kw for kw in _TOXIC_KEYWORDS if re.search(r"\b" + re.escape(kw) + r"\b", content.lower())]
    return jsonify({'hits': hits, 'level': level, 'color': color, 'flagged': flagged})

# ---------- Simple UI pages (Flask templates) ----------
@app.route('/', methods=['GET'])
def home():
    return render_template('index.html')

@app.route('/ui/detect', methods=['GET', 'POST'])
def ui_detect():
    result = None
    error = None
    details = None
    if request.method == 'POST':
        kind = request.form.get('kind', 'image')
        if kind == 'video':
            file = request.files.get('video')
            if not file:
                error = 'Please upload a video.'
            else:
                try:
                    tmp_path = os.path.join(os.path.dirname(__file__), 'tmp_upload.mp4')
                    file.save(tmp_path)
                    cap = cv2.VideoCapture(tmp_path)
                    if not cap.isOpened():
                        error = 'Unable to read video.'
                    else:
                        fps = cap.get(cv2.CAP_PROP_FPS) or 25
                        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                        duration = frame_count / float(fps) if fps else 0
                        max_seconds = 60
                        seconds_to_read = min(duration, max_seconds) if duration else max_seconds
                        sample_fps = 1
                        step = int(max(1, round(fps / sample_fps)))
                        real_count = 0
                        fake_count = 0
                        frames_analyzed = 0
                        i = 0
                        while True:
                            ret, frame = cap.read()
                            if not ret:
                                break
                            if i % step == 0:
                                sec = (i / fps) if fps else 0
                                if sec > seconds_to_read:
                                    break
                                pred = _predict_ndarray_bgr(frame)
                                if pred == 'Real':
                                    real_count += 1
                                else:
                                    fake_count += 1
                                frames_analyzed += 1
                            i += 1
                        cap.release()
                        try:
                            os.remove(tmp_path)
                        except Exception:
                            pass
                        if frames_analyzed == 0:
                            error = 'No frames analyzed.'
                        else:
                            result = 'Real' if real_count >= fake_count else 'Fake'
                            upload_entry = Upload(filename=file.filename, result=result)
                            db.session.add(upload_entry)
                            db.session.commit()
                            details = f"frames: {frames_analyzed}, real: {real_count}, fake: {fake_count}"
                except Exception as e:
                    error = str(e)
        else:
            file = request.files.get('file')
            if not file:
                error = 'Please upload an image.'
            else:
                try:
                    img = Image.open(file.stream)
                    result = predict_image_pil(img)
                    upload_entry = Upload(filename=file.filename, result=result)
                    db.session.add(upload_entry)
                    db.session.commit()
                except Exception as e:
                    error = str(e)
    return render_template('detect.html', result=result, error=error, details=details)

@app.route('/ui/phishing', methods=['GET', 'POST'])
def ui_phishing():
    verdict = None
    color = None
    hits = 0
    text = ''
    if request.method == 'POST':
        text = request.form.get('text', '')
        hits = _count_keyword_hits(text, _PHISHING_KEYWORDS)
        if hits < 2:
            verdict = 'Safe'
            color = 'green'
        elif 2 < hits <= 5:
            verdict = 'Intermediate'
            color = 'yellow'
        else:
            verdict = 'High risk'
            color = 'red'
    return render_template('phishing.html', verdict=verdict, color=color, hits=hits, text=text)

@app.route('/ui/url', methods=['GET', 'POST'])
def ui_url():
    results = []
    text = ''
    if request.method == 'POST':
        text = request.form.get('text', '')
        urls = re.findall(r"https?://[^\s]+", text)
        for url in urls:
            domain_match = re.search(r"https?://([^/]+)", url)
            domain = domain_match.group(1).lower() if domain_match else ''
            score = 0
            if len(domain) > 25:
                score += 1
            if re.search(r"\d", domain):
                score += 1
            if '-' in domain:
                score += 1
            if any(k in url.lower() for k in _URL_SUSPICIOUS_KEYWORDS):
                score += 1
            if re.search(r"\.(ru|cn|tk|pw|top|xyz)$", domain):
                score += 1
            if re.search(r"https?://(bit\.ly|t\.co|goo\.gl|is\.gd|tinyurl\.com)/", url.lower()):
                score += 1
            if score <= 1:
                verdict = 'Likely Safe'
                icon = '✅'
            elif score <= 3:
                verdict = 'Suspicious URL'
                icon = '⚠️'
            else:
                verdict = 'High-Risk URL'
                icon = '🚫'
            results.append({'url': url, 'score': score, 'verdict': verdict, 'icon': icon})
    return render_template('url.html', results=results, text=text)

@app.route('/ui/fakenews', methods=['GET', 'POST'])
def ui_fakenews():
    text = ''
    level = None
    hits = 0
    highlights = []
    if request.method == 'POST':
        text = request.form.get('text', '')
        hits = _count_keyword_hits(text, _FAKE_NEWS_KEYWORDS)
        if hits == 0:
            level = 'Likely Authentic'
        elif hits <= 2:
            level = 'Potentially Sensational'
        else:
            level = 'Suspicious/Clickbait'
        highlights = [kw for kw in _FAKE_NEWS_KEYWORDS if re.search(r"\b" + re.escape(kw) + r"\b", text.lower())]
    return render_template('fakenews.html', text=text, level=level, hits=hits, highlights=highlights)

@app.route('/ui/metadata', methods=['GET', 'POST'])
def ui_metadata():
    verdict = None
    notes = []
    meta = None
    if request.method == 'POST':
        file = request.files.get('file')
        if file:
            try:
                bytes_io = io.BytesIO(file.read())
                bytes_io.seek(0)
                tags = exifread.process_file(bytes_io, details=False)
                meta = {
                    'has_exif': bool(tags),
                    'camera_model': str(tags.get('Image Model', '')),
                    'datetime': str(tags.get('EXIF DateTimeOriginal', '')),
                    'gps': bool(any(str(k).startswith('GPS ') for k in tags.keys()))
                }
                if not meta['has_exif']:
                    notes.append('No EXIF metadata present')
                if not meta['camera_model']:
                    notes.append('Missing camera model')
                if not meta['datetime']:
                    notes.append('Missing shooting date')
                if not meta['gps']:
                    notes.append('No GPS info')
                verdict = 'Suspicious (possibly generated)' if len(notes) >= 2 else 'Likely Authentic Metadata'
            except Exception as e:
                notes = [str(e)]
    return render_template('metadata.html', verdict=verdict, notes=notes, meta=meta)

@app.route('/ui/toxicity', methods=['GET', 'POST'])
def ui_toxicity():
    text = ''
    level = None
    color = None
    hits = 0
    flagged = []
    if request.method == 'POST':
        text = request.form.get('text', '')
        hits = _count_keyword_hits(text, _TOXIC_KEYWORDS)
        if hits == 0:
            level = 'Safe'
            color = 'green'
        elif hits <= 2:
            level = 'Mild Toxicity'
            color = 'yellow'
        else:
            level = 'High Toxicity'
            color = 'red'
        flagged = [kw for kw in _TOXIC_KEYWORDS if re.search(r"\b" + re.escape(kw) + r"\b", text.lower())]
    return render_template('toxicity.html', text=text, level=level, color=color, hits=hits, flagged=flagged)

@app.route('/guide')
def guide():
    return render_template('guide.html')

@app.route('/learn')
def learn():
    return render_template('learn.html')

def _predict_ndarray_bgr(frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    return predict_image_pil(pil)

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)
