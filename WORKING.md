# DeepGuard – How It Works

## Deepfake Detector (Image)
- Input: face image (JPG/PNG)
- Preprocess: PIL+NumPy → resize 64×64, normalize (mean 0.5/std 0.5), CHW tensor
- Model: SimpleCNN (3 conv blocks + FC), weights from `cnn_faceforensics_best.pth`
- Output: Real or Fake (argmax over 2 logits)
- Notes: Runs on CPU/GPU automatically (torch `cuda` if available)

## Deepfake Detector (Video)
- Input: video ≤ ~60s
- Decode: OpenCV
- Sampling: 1 frame/second up to first 60 seconds (configurable in `app.py`)
- Per‑frame Inference: same image pipeline + CNN model
- Aggregation: majority vote (frames classified Real vs Fake)
- Output: Real or Fake + counts (frames analyzed, real, fake)

## Phishing Text
- Input: pasted text
- Method: keyword matches (`urgent`, `free`, `lottery`, `win`, `click here`, `verify`, etc.)
- Score: count of keyword hits
- Risk: Safe (<2), Intermediate (3–5), High (>5)

## Spam URL Identifier
- Input: text containing `http/https` links
- Method: heuristic checks on each domain
  - long domain, numerals, hyphens, suspicious keywords (`verify`, `login`, `bank`), TLD patterns (e.g., `.ru`, `.tk`), shorteners (bit.ly, t.co)
- Output: Likely Safe / Suspicious URL / High‑Risk URL per link

## Fake News / Manipulation Flags
- Input: text
- Method: keyword detection for clickbait/emotional triggers (`breaking`, `shocking`, `viral`, `miracle cure`, etc.)
- Output: Likely Authentic / Potentially Sensational / Suspicious + highlighted terms

## Image Metadata Check
- Input: image file
- Library: `exifread`
- Extracted: Model, DateTimeOriginal, GPS presence
- Verdict: Suspicious if multiple fields are missing; otherwise Likely Authentic Metadata

## Toxicity Detection
- Input: text
- Method: keyword matches of toxic terms (`idiot`, `stupid`, `hate`, etc.)
- Output: Safe / Mild / High + flagged words

## Storage & App
- Backend: Flask
- Database: SQLite (auto‑created `deepfake_data.db`) for upload logs
- Auth: JSON file `backend/users.json` for demo (username/password stored locally)
- Frontend: Flask templates + CSS, image preview for uploads

## Running
- Create and activate venv: `python -m venv backend/venv` and `backend/venv/Scripts/activate`
- Install: `pip install -r backend/requirements.txt` (and `pip install opencv-python==4.10.0.84` if missing)
- Start: `python backend/app.py`
- Open: `http://localhost:5000`

## Change knobs (in `backend/app.py`)
- Video max seconds: `max_seconds` in `/detect/video` and UI handler
- Frame sampling rate: `sample_fps`
- Keyword lists: `_PHISHING_KEYWORDS`, `_FAKE_NEWS_KEYWORDS`, `_TOXIC_KEYWORDS`
