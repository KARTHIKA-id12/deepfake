# DeepGuard (Local Fake/Phishing Safety Toolkit)

Local Flask app with:
- Deepfake image/video detector (your `cnn_faceforensics_best.pth` model)
- Phishing text risk
- Spam URL identifier
- Fake news keyword flags
- Image EXIF metadata check
- Toxicity detection

All features run locally. No external APIs.

## Video deepfake detection
- Upload a video (≤ ~60 seconds). We sample 1 frame/second, run your CNN model on each frame, and aggregate to a final Real/Fake verdict.
- This uses OpenCV for decoding only; predictions are from your model.

## Project Structure
```
deepfake/
  backend/
    app.py
    requirements.txt
    templates/
    static/
  cnn_faceforensics_best.pth
  deep.py
  requirements.txt (includes backend/requirements.txt)
```

## Prerequisites
- Windows 10/11
- Python 3.9
- PowerShell

## Backend Setup
```powershell
python -m venv backend/venv
backend/venv/Scripts/activate
pip install --upgrade pip
pip install -r backend/requirements.txt
python backend/app.py
```

If you see "ModuleNotFoundError: cv2"
```powershell
backend/venv/Scripts/activate
pip install --upgrade pip
pip install opencv-python==4.10.0.84
# or on minimal systems
# pip install opencv-python-headless==4.10.0.84
```

Open `http://localhost:5000`.

## Routes
- Home: `/`
- Guide: `/guide`
- Learn: `/learn`
- Deepfake UI: `/ui/detect` (Image or Video)
- APIs: `POST /detect` (image), `POST /detect/video` (video)

## Notes
- Torch + PIL+NumPy preprocessing (no torchvision).
- SQLite db auto-creates. If corrupted, delete `deepfake_data.db` and restart.
