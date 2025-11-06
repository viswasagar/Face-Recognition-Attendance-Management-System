#!/usr/bin/env python3
"""
FaceAttendanceLBPH_Enhanced (PART 1 of 3)
Imports, configuration, helpers, LBPH recognizer compatibility and model save/load.
"""

import os
import io
import sys
import time
import base64
import pickle
import zipfile
import threading
import traceback
import logging
import json
from datetime import datetime, date
from functools import wraps
from collections import defaultdict

# Third-party imports (required)
import cv2
try:
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    print("LBPH recognizer created successfully.")
except AttributeError:
    print("Failed to create LBPH recognizer. cv2.face may not be supported properly.")
try:
    import numpy as np
except Exception:
    np = None
try:
    import pandas as pd
except Exception:
    pd = None
try:
    from flask import Flask, request, render_template_string, redirect, url_for, jsonify, Response
except Exception:
    Flask = None

# Optional
try:
    from pymongo import MongoClient, ASCENDING
except Exception:
    MongoClient = None

try:
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas
    REPORTLAB_AVAILABLE = True
except Exception:
    REPORTLAB_AVAILABLE = False

# quick sanity check - exit with clear message if missing
if cv2 is None or np is None or pd is None or Flask is None:
    print("Missing required packages. Install: opencv-contrib-python, numpy, pandas, flask")
    print("Example: pip install opencv-contrib-python numpy pandas flask")
    sys.exit(1)

# ------------------------- CONFIG (USER EDITABLE) -------------------------
BASE_DIR = os.environ.get("BASE_DIR", os.path.expanduser("~/face_attendance8"))
APP_NAME = "FaceAttendanceLBPH_Enhanced"
APP_SECRET = os.environ.get("APP_SECRET", "change_this_local_secret")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")

DATA_DIR = os.path.join(BASE_DIR, "dataset")
ENC_DIR = os.path.join(BASE_DIR, "encodings")
STATIC_DIR = os.path.join(BASE_DIR, "static_lbph")
MODEL_FILE = os.path.join(ENC_DIR, "lbph_model.xml")
LABELMAP_FILE = os.path.join(ENC_DIR, "label_map.pickle")
LOG_FILE = os.path.join(BASE_DIR, "face_attendance_lbph_enhanced.log")
MODEL_BACKUP_DIR = os.path.join(ENC_DIR, "backups")

CAM_CONFIG = {
    "preferred_name_substr": "Logitech",
    "index": int(os.environ.get("CAMERA_INDEX", "0")),
    "width": int(os.environ.get("CAM_WIDTH", "640")),
    "height": int(os.environ.get("CAM_HEIGHT", "480"))
}

LBPH_RADIUS = 1
LBPH_NEIGHBORS = 8
LBPH_GRID_X = 8
LBPH_GRID_Y = 8
DEFAULT_CONFIDENCE_THRESHOLD = float(os.environ.get("DEFAULT_CONFIDENCE_THRESHOLD", "80.0"))

MAX_SAMPLES_CAPTURE = 200
TRAIN_POLL_INTERVAL = 1.0
ATTENDANCE_RATE_LIMIT_SEC = 10  # seconds

MONGO_URI = os.environ.get("MONGO_URI", "mongodb://localhost:27017")
MONGO_DBNAME = os.environ.get("MONGO_DBNAME", "face_attendance_db")

# Ensure directories
os.makedirs(BASE_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(ENC_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(MODEL_BACKUP_DIR, exist_ok=True)

# Logging
logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(APP_NAME)

# ------------------------- MongoDB init (optional) -------------------------
_mongo_client = None
_db = None

def get_mongo_client():
    global _mongo_client
    if _mongo_client is None:
        if MongoClient is None:
            logger.warning("pymongo not installed; running without MongoDB persistence")
            return None
        try:
            _mongo_client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
        except Exception as e:
            logger.warning("Failed to connect to MongoDB: %s", e)
            _mongo_client = None
    return _mongo_client

def init_mongo():
    global _db
    client = get_mongo_client()
    if client is None:
        _db = None
        return None
    db = client[MONGO_DBNAME]
    try:
        db.attendance.create_index([("user_id", ASCENDING), ("date", ASCENDING)], unique=False)
        db.users.create_index([("user_id", ASCENDING)], unique=True)
        db.liveness_log.create_index([("timestamp", ASCENDING)])
        db.user_thresholds.create_index([("user_id", ASCENDING)], unique=True)
    except Exception:
        pass
    _db = db
    return db

_db = init_mongo()

# ------------------------- Haar Cascade + Recognizer helpers -------------------------
HAAR_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
if not os.path.exists(HAAR_PATH):
    logger.error("Haar cascade not found at expected path: %s", HAAR_PATH)
    raise FileNotFoundError("Haar cascade not found. Ensure opencv is installed correctly.")

face_cascade = cv2.CascadeClassifier(HAAR_PATH)

def create_recognizer():
    """
    Create LBPH recognizer trying multiple factories for compatibility across OpenCV builds.
    """
    # prefer cv2.face.*
    if hasattr(cv2, "face"):
        face_mod = cv2.face
        try:
            if hasattr(face_mod, "LBPHFaceRecognizer_create"):
                try:
                    return face_mod.LBPHFaceRecognizer_create(radius=LBPH_RADIUS,
                                                              neighbors=LBPH_NEIGHBORS,
                                                              grid_x=LBPH_GRID_X,
                                                              grid_y=LBPH_GRID_Y)
                except TypeError:
                    return face_mod.LBPHFaceRecognizer_create()
        except Exception as e:
            logger.debug("cv2.face.LBPHFaceRecognizer_create present but failed: %s", e)
        try:
            if hasattr(face_mod, "createLBPHFaceRecognizer"):
                try:
                    return face_mod.createLBPHFaceRecognizer(LBPH_RADIUS, LBPH_NEIGHBORS, LBPH_GRID_X, LBPH_GRID_Y)
                except TypeError:
                    return face_mod.createLBPHFaceRecognizer()
        except Exception as e:
            logger.debug("cv2.face.createLBPHFaceRecognizer failed: %s", e)

    # older top-level API
    try:
        if hasattr(cv2, "createLBPHFaceRecognizer"):
            try:
                return cv2.createLBPHFaceRecognizer(LBPH_RADIUS, LBPH_NEIGHBORS, LBPH_GRID_X, LBPH_GRID_Y)
            except TypeError:
                return cv2.createLBPHFaceRecognizer()
    except Exception as e:
        logger.debug("cv2.createLBPHFaceRecognizer failed: %s", e)

    raise RuntimeError("Could not create LBPH recognizer. Install opencv-contrib-python or use a build with cv2.face support.")

def atomic_save_model(recognizer, meta):
    """
    Save LBPH model and label map atomically. Keep backups of last few versions.
    """
    try:
        tmp_model = MODEL_FILE + ".tmp"
        try:
            recognizer.write(tmp_model)
        except Exception:
            if hasattr(recognizer, "save"):
                recognizer.save(tmp_model)
            else:
                raise
        if os.path.exists(MODEL_FILE):
            ts = datetime.now().strftime("%Y%m%dT%H%M%S")
            bk_model = os.path.join(MODEL_BACKUP_DIR, f"lbph_model_{ts}.xml")
            try:
                os.replace(MODEL_FILE, bk_model)
            except Exception:
                try:
                    os.rename(MODEL_FILE, bk_model)
                except Exception:
                    logger.warning("Could not rotate old model")
        os.replace(tmp_model, MODEL_FILE)
    except Exception as e:
        logger.exception("Failed to write LBPH model: %s", e)
        raise
    tmp_meta = LABELMAP_FILE + ".tmp"
    try:
        with open(tmp_meta, "wb") as fh:
            pickle.dump(meta, fh)
        os.replace(tmp_meta, LABELMAP_FILE)
    except Exception as e:
        logger.exception("Failed to save label map: %s", e)
        raise
    logger.info("Saved LBPH model and label map: %s, %s", MODEL_FILE, LABELMAP_FILE)

def load_model_and_map():
    """
    Load model and metadata. Returns (recognizer, meta_dict) or (None, None).
    Meta structure: {"label_map": {int: user_id}, "name_map": {user_id: name}, "version": ISO}
    """
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABELMAP_FILE):
        return None, None
    recognizer = create_recognizer()
    try:
        if hasattr(recognizer, "read"):
            recognizer.read(MODEL_FILE)
        elif hasattr(recognizer, "load"):
            recognizer.load(MODEL_FILE)
        else:
            raise RuntimeError("Recognizer has no read/load method")
    except Exception as e:
        logger.exception("Failed to read LBPH model file: %s", e)
        return None, None
    try:
        with open(LABELMAP_FILE, "rb") as fh:
            meta = pickle.load(fh)
    except Exception as e:
        logger.exception("Failed to read label map: %s", e)
        meta = {}
    return recognizer, meta

"""
FaceAttendanceLBPH_Enhanced (PART 2 of 3)
Utilities, image utilities, training worker, camera probing, Flask app init, HTML templates.
"""

# ------------------------- Utilities & DB helpers -------------------------
def today_str():
    return date.today().isoformat()

def upsert_user(user_id, name, role="student", meta=None):
    out = {"user_id": str(user_id), "name": name, "role": role, "meta": meta}
    if _db is not None:
        try:
            _db.users.update_one({"user_id": str(user_id)}, {"$set": out}, upsert=True)
        except Exception as e:
            logger.warning("Failed to upsert user to DB: %s", e)
    os.makedirs(os.path.join(DATA_DIR, str(user_id)), exist_ok=True)

def delete_user_data(user_id):
    p = os.path.join(DATA_DIR, user_id)
    if os.path.isdir(p):
        for fn in os.listdir(p):
            try:
                os.remove(os.path.join(p, fn))
            except Exception:
                pass
        try:
            os.rmdir(p)
        except Exception:
            pass
    if _db is not None:
        try:
            _db.users.delete_one({"user_id": str(user_id)})
            _db.attendance.delete_many({"user_id": str(user_id)})
            _db.user_thresholds.delete_many({"user_id": str(user_id)})
        except Exception:
            pass

# Attendance rate limiter
_attendance_recent = defaultdict(lambda: datetime.fromtimestamp(0))

def mark_attendance(uid, name, status="present"):
    d = today_str()
    now = datetime.now()
    last = _attendance_recent.get(uid, datetime.fromtimestamp(0))
    if (now - last).total_seconds() < ATTENDANCE_RATE_LIMIT_SEC:
        logger.debug("Skipping attendance for %s due to rate limit", uid)
        return False
    if _db is not None:
        try:
            doc = {"user_id": str(uid), "name": name, "date": d, "time": now.strftime("%H:%M:%S"), "status": status, "timestamp": now}
            _db.attendance.insert_one(doc)
            logger.info("Marked attendance: %s - %s", uid, name)
            _attendance_recent[uid] = now
            return True
        except Exception as e:
            logger.warning("DB insert failed for attendance: %s", e)
    try:
        csv_path = os.path.join(BASE_DIR, f"attendance_{d}.csv")
        header = not os.path.exists(csv_path)
        with open(csv_path, "a", encoding="utf8") as f:
            if header:
                f.write("user_id,name,date,time,status\n")
            f.write(f"{uid},{name},{d},{now.strftime('%H:%M:%S')},{status}\n")
        _attendance_recent[uid] = now
        return True
    except Exception as e:
        logger.exception("Failed to record attendance fallback: %s", e)
        return False

def get_attendance_for_date(d=None):
    d = d or today_str()
    if _db is not None:
        try:
            docs = list(_db.attendance.find({"date": d}, {"_id": 0, "user_id": 1, "name": 1, "time": 1, "status": 1}).sort("time", 1))
            if not docs:
                return pd.DataFrame()
            return pd.DataFrame(docs)
        except Exception as e:
            logger.warning("Failed to fetch attendance from DB: %s", e)
    csv_path = os.path.join(BASE_DIR, f"attendance_{d}.csv")
    if os.path.exists(csv_path):
        try:
            return pd.read_csv(csv_path)
        except Exception as e:
            logger.warning("Failed to read fallback CSV: %s", e)
    return pd.DataFrame()

def list_registered_users():
    users = []
    for uid in sorted(os.listdir(DATA_DIR)):
        p = os.path.join(DATA_DIR, uid)
        if not os.path.isdir(p):
            continue
        samples = len([f for f in os.listdir(p) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        name = uid
        if _db is not None:
            try:
                doc = _db.users.find_one({"user_id": str(uid)}, {"_id": 0, "name": 1})
                name = doc["name"] if doc and "name" in doc else name
            except Exception:
                pass
        else:
            try:
                files = os.listdir(p)
                if files:
                    name = files[0].split('_')[0]
            except Exception:
                pass
        users.append({"user_id": uid, "name": name, "samples": samples})
    return users

# ------------------------- Image utilities and augmentation -------------------------
def _prepare_face_for_training(img_bgr, target_size=(200,200)):
    try:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    except Exception:
        return None
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(60,60))
    if len(faces) == 0:
        return None
    faces = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)
    x,y,w,h = faces[0]
    face = gray[y:y+h, x:x+w]
    try:
        face_resized = cv2.resize(face, target_size)
    except Exception:
        return None
    return face_resized

def augment_image(image_bgr):
    out = []
    out.append(image_bgr)
    out.append(cv2.flip(image_bgr, 1))
    for alpha in (0.8, 1.2):
        tmp = cv2.convertScaleAbs(image_bgr, alpha=alpha, beta=0)
        out.append(tmp)
    h, w = image_bgr.shape[:2]
    for dx in (-0.02, 0.02):
        M = np.float32([[1, 0, int(w * dx)], [0, 1, 0]])
        tmp = cv2.warpAffine(image_bgr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        out.append(tmp)
    return out

def is_face_quality_ok(face_gray):
    if face_gray is None:
        return False
    mean = np.mean(face_gray)
    std = np.std(face_gray)
    if mean < 30 or mean > 220:
        return False
    if std < 20:
        return False
    return True

# ------------------------- Training worker (LBPH) -------------------------
TRAIN_LOCK = threading.Lock()
TRAIN_STATE = {"status":"idle", "progress":0, "msg":"idle", "last_run":None, "trained_faces":0, "labels":0}

def build_training_set(target_size=(200,200), augment=True, quality_check=True):
    users = list_registered_users()
    X = []
    y = []
    label_map = {}
    name_map = {}
    current_label = 0
    for u in users:
        path = os.path.join(DATA_DIR, u["user_id"])
        files = [f for f in os.listdir(path) if f.lower().endswith((".jpg", ".png", ".jpeg"))]
        if not files:
            continue
        label_map[current_label] = u["user_id"]
        name_map[u["user_id"]] = u["name"]
        for fn in files:
            p = os.path.join(path, fn)
            try:
                img_bgr = cv2.imread(p)
                if img_bgr is None:
                    continue
                imgs = [img_bgr]
                if augment:
                    imgs = augment_image(img_bgr)
                for im in imgs:
                    face_gray = _prepare_face_for_training(im, target_size=target_size)
                    if face_gray is None:
                        continue
                    if quality_check and not is_face_quality_ok(face_gray):
                        continue
                    X.append(face_gray)
                    y.append(current_label)
            except Exception as e:
                logger.warning("Skipping file %s: %s", p, e)
        current_label += 1
    return X, y, label_map, name_map

def train_worker(auto_save_meta=True):
    with TRAIN_LOCK:
        TRAIN_STATE.update(status="running", progress=0, msg="starting", last_run=datetime.now().isoformat(), trained_faces=0, labels=0)
        try:
            X, y, label_map, name_map = build_training_set()
            if not X:
                TRAIN_STATE.update(status="idle", msg="No training faces found. Capture images first.", progress=0)
                return
            X_prepped = []
            for f in X:
                arr = np.asarray(f)
                if arr.ndim != 2:
                    arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
                arr = arr.astype(np.uint8)
                X_prepped.append(arr)
            y_arr = np.asarray(y, dtype=np.int32)
            recognizer = create_recognizer()
            recognizer.train(X_prepped, y_arr)
            meta = {"label_map": label_map, "name_map": name_map, "version": datetime.now().isoformat()}
            if auto_save_meta:
                atomic_save_model(recognizer, meta)
            TRAIN_STATE.update(status="idle", msg=f"Trained on {len(X_prepped)} faces, labels {len(label_map)}", progress=100, trained_faces=len(X_prepped), labels=len(label_map))
        except Exception as e:
            TRAIN_STATE.update(status="error", msg=str(e), progress=0)
            logger.exception("Training error: %s", e)

def start_training_thread_if_idle():
    if TRAIN_STATE.get("status") == "running":
        return False
    t = threading.Thread(target=train_worker, daemon=True)
    t.start()
    return True

# ------------------------- Camera probe -------------------------
def probe_cameras(max_index=8, timeout=0.8, prefer_name_substr=None):
    good = []
    preferred_index = None
    for i in range(0, max_index+1):
        cap = cv2.VideoCapture(i, cv2.CAP_DSHOW if hasattr(cv2, 'CAP_DSHOW') else 0)
        ok = False
        if cap.isOpened():
            t0 = time.time()
            while time.time() - t0 < timeout:
                ret, _ = cap.read()
                if ret:
                    ok = True
                    break
                time.sleep(0.05)
        if ok:
            good.append(i)
        try:
            cap.release()
        except Exception:
            pass
    cfg_idx = CAM_CONFIG.get("index", 0)
    if cfg_idx in good:
        preferred_index = cfg_idx
    else:
        preferred_index = good[0] if good else None
    return good, preferred_index

# ------------------------- Flask app & templates -------------------------
app = Flask(__name__)
app.secret_key = APP_SECRET

def admin_required(f):
    @wraps(f)
    def wrapped(*args, **kwargs):
        pw = request.args.get("admin_pw") or request.form.get("admin_pw") or request.headers.get("X-ADMIN-PW")
        if pw != ADMIN_PASSWORD:
            return "Unauthorized: provide correct admin_pw", 403
        return f(*args, **kwargs)
    return wrapped

# --- UI templates (full index template included) ---
T_INDEX = """<!doctype html><html><head><meta charset="utf-8"><title>Face Attendance LBPH Enhanced</title>
<style>body{font-family:Arial;margin:12px} .card{border:1px solid #ddd;padding:10px;margin-bottom:10px;border-radius:6px} input,button,select{padding:6px;margin:4px}</style>
</head><body>
<h1>Face Attendance — LBPH Enhanced</h1>
<div class="card"><b>Model version:</b> {{ version }} | <b>Known:</b> {{ known_count }} | <b>Train:</b> {{ train_status }}</div>

<div class="card">
<h3>Server Camera</h3>
<p>Detected indices: <span id="cam_list">{{ cams }}</span></p>
<form method="post" action="/admin/set_camera">
Use camera index: <input name="index" value="{{ cam_index }}" style="width:60px">
<input type="hidden" name="admin_pw" value="{{ admin_pw }}">
<button type="submit">Set Camera Index</button>
</form>
<p>Preferred camera name substring: <b>{{ prefer_name }}</b></p>
</div>

<div class="card">
<h3>Register (client)</h3>
User ID: <input id="user_id"> Name: <input id="name"> Samples: <input id="samples" value="20" type="number" min="5" max="{{max_samples}}"><br>
<button onclick="startCapture()">Start Capture (browser camera)</button>
<button onclick="startEnrollServer()">Server Enroll (webcam)</button>
<div id="videoWrap"></div>
<div id="capStatus"></div>
</div>

<div class="card">
<h3>Train & Model</h3>
<button onclick="startTrain()">Start Train</button>
<button onclick="startAutoTrain()">Auto-Train on New Samples</button>
<pre id="trainInfo">{{ train_info }}</pre>
</div>

<div class="card">
<h3>Recognition</h3>
Open recognition in new tab: <a href="/recognize" target="_blank">Recognition</a>
</div>

<div class="card">
<h3>Attendance</h3>
<a href="/attendance" target="_blank">Today's Attendance</a>
<button onclick="exportCSV()">Export CSV</button>
<button onclick="clearAttendance()">Reset Today's Attendance</button>
</div>

<script>
async function startCapture(){
  const uid = document.getElementById('user_id').value.trim();
  const name = document.getElementById('name').value.trim();
  const samples = parseInt(document.getElementById('samples').value) || 20;
  if(!uid||!name){ alert('enter user id and name'); return;}
  const wrap = document.getElementById('videoWrap');
  wrap.innerHTML = `<video id="cam" width="320" height="240" autoplay muted></video>`;
  const video = document.getElementById('cam');
  try {
    const stream = await navigator.mediaDevices.getUserMedia({video:true,audio:false});
    video.srcObject = stream;
  } catch(e){ alert('camera error: '+e); return; }
  const canvas = document.createElement('canvas'); canvas.width=320; canvas.height=240;
  const ctx = canvas.getContext('2d');
  let captured = 0;
  document.getElementById('capStatus').innerText = `Captured ${captured}/${samples}`;
  const interval = setInterval(async ()=>{
    if(captured>=samples){ clearInterval(interval); try{ video.srcObject.getTracks().forEach(t=>t.stop()); }catch(e){} document.getElementById('capStatus').innerText='Done'; return; }
    ctx.drawImage(video,0,0,canvas.width, canvas.height);
    const dataUrl = canvas.toDataURL('image/jpeg',0.9);
    const res = await fetch('/upload_sample',{method:'POST',headers:{'Content-Type':'application/json'},body: JSON.stringify({user_id:uid,name:name,img:dataUrl})});
    const j = await res.json();
    if(j.ok){ captured++; document.getElementById('capStatus').innerText=`Captured ${captured}/${samples}`;}
  },700);
}

async function startEnrollServer(){
  const uid = document.getElementById('user_id').value.trim();
  const name = document.getElementById('name').value.trim();
  const samples = parseInt(document.getElementById('samples').value) || 20;
  if(!uid||!name){ alert('enter user id and name'); return;}
  const res = await fetch('/admin/enroll_server',{method:'POST',headers:{'Content-Type':'application/json'},body: JSON.stringify({admin_pw:'{{admin_pw}}', user_id:uid, name:name, samples:samples})});
  const j = await res.json();
  alert(j.msg || JSON.stringify(j));
}

async function startTrain(){
  const res = await fetch('/train_start',{method:'POST', headers:{'Content-Type':'application/x-www-form-urlencoded'}, body:'admin_pw={{admin_pw}}'});
  const j = await res.json();
  alert(j.msg);
  updateTrainInfo();
}

function exportCSV(){ window.location='/attendance_export'; }
function clearAttendance(){
  if(!confirm('Clear today\\'s attendance?')) return;
  fetch('/api/reset_attendance', {method:'POST', headers:{'Content-Type':'application/x-www-form-urlencoded'}, body:'admin_pw={{admin_pw}}'}).then(r=>r.json()).then(j=>alert(JSON.stringify(j)));
}

async function startAutoTrain(){
  const res = await fetch('/admin/enable_auto_train', {method:'POST', headers:{'Content-Type':'application/x-www-form-urlencoded'}, body:'admin_pw={{admin_pw}}'} );
  const j = await res.json();
  alert(j.msg || JSON.stringify(j));
}

async function updateCameras(){ const res = await fetch('/api/cameras'); const j = await res.json(); document.getElementById('cam_list').innerText = j.cameras.join(', '); }
setInterval(updateCameras,7000); updateCameras();

async function updateTrainInfo(){ const res = await fetch('/train_status'); const j = await res.json(); document.getElementById('trainInfo').innerText = JSON.stringify(j, null, 2); }
setInterval(updateTrainInfo,2000); updateTrainInfo();
</script>
</body></html>"""

T_REGISTER_PAGE = """<!doctype html><html><head><meta charset="utf-8"><title>Register</title></head><body>
<h2>Manual Register</h2>
<form method="post" enctype="multipart/form-data" action="/register_manual">
User ID: <input name="user_id" required> Name: <input name="name" required><br>
Upload image: <input type="file" name="img" accept="image/*" required><button type="submit">Upload</button>
</form><p><a href='/'>Back</a></p></body></html>"""

T_RECOGNIZE = """<!doctype html><html><head><meta charset="utf-8"><title>Recognition</title></head><body>
<h2>Recognition Live</h2>
<p>Stream below — recognized people will be auto-marked.</p>
<img src="/video_feed" style="max-width:100%;"><p><a href="/">Back</a></p>
</body></html>"""

T_ATTENDANCE = """<!doctype html><html><head><meta charset="utf-8"><title>Attendance</title></head><body>
<h2>Attendance for {{date}}</h2>
{% if df_html %}
  {{ df_html|safe }}
{% else %}
  <p>No attendance recorded today.</p>
{% endif %}
<p><a href="/">Back</a></p>
</body></html>"""

"""
FaceAttendanceLBPH_Enhanced (PART 3 of 3)
Remaining routes, admin endpoints, auto-train worker, CLI and program entry.
"""

# ------------------------- Routes continued -------------------------
@app.route("/")
def index():
    recognizer, meta = None, None
    version = "Not trained"
    known = 0
    try:
        recognizer, meta = load_model_and_map()
        if meta and isinstance(meta, dict):
            label_map = meta.get("label_map", {}) if isinstance(meta, dict) else {}
            known = len(label_map) if label_map else 0
            version = meta.get("version") if isinstance(meta, dict) else version
    except Exception:
        pass
    cams, preferred = probe_cameras(max_index=8, prefer_name_substr=CAM_CONFIG.get("preferred_name_substr"))
    return render_template_string(T_INDEX,
                                  version=version,
                                  known_count=known,
                                  train_status=TRAIN_STATE.get("status"),
                                  train_info=TRAIN_STATE.get("msg"),
                                  max_samples=MAX_SAMPLES_CAPTURE,
                                  admin_pw=ADMIN_PASSWORD,
                                  cams=cams,
                                  cam_index=CAM_CONFIG["index"],
                                  prefer_name=CAM_CONFIG.get("preferred_name_substr",""))

@app.route("/register_manual", methods=["GET","POST"])
def register_manual():
    if request.method == "GET":
        return render_template_string(T_REGISTER_PAGE)
    user_id = request.form.get("user_id")
    name = request.form.get("name")
    f = request.files.get("img")
    if not f:
        return redirect(url_for("register_manual"))
    person_dir = os.path.join(DATA_DIR, user_id)
    os.makedirs(person_dir, exist_ok=True)
    filename = os.path.basename(f.filename)
    fname = os.path.join(person_dir, filename)
    f.save(fname)
    upsert_user(user_id, name)
    return redirect(url_for("index"))

@app.route("/upload_sample", methods=["POST"])
def upload_sample():
    j = request.get_json()
    user_id = str(j.get("user_id"))
    name = str(j.get("name"))
    dataurl = j.get("img")
    if not user_id or not dataurl:
        return jsonify({"ok": False, "err": "missing fields"})
    try:
        header, b64 = dataurl.split(",", 1)
    except Exception:
        return jsonify({"ok": False, "err": "invalid image data"})
    try:
        data = base64.b64decode(b64)
    except Exception:
        return jsonify({"ok": False, "err": "invalid base64"})
    path = os.path.join(DATA_DIR, user_id)
    os.makedirs(path, exist_ok=True)
    idx = len([n for n in os.listdir(path) if n.lower().endswith((".jpg",".png"))])
    safe_name = "".join(c for c in name if c.isalnum() or c in (" ", "_", "-")).rstrip()
    fname = os.path.join(path, f"{safe_name}_{idx}.jpg")
    try:
        with open(fname, "wb") as fh:
            fh.write(data)
    except Exception as e:
        return jsonify({"ok": False, "err": f"failed to save: {e}"})
    upsert_user(user_id, name)
    return jsonify({"ok": True, "file": fname})

@app.route("/train_start", methods=["POST"])
@admin_required
def train_start():
    started = start_training_thread_if_idle()
    if not started:
        return jsonify({"ok": False, "msg": "Training already running"})
    return jsonify({"ok": True, "msg": "Training started"})

@app.route("/train_status")
def train_status():
    return jsonify(TRAIN_STATE)

# Recognition generator
def gen_video_lbph(cam_index=None, conf_threshold=DEFAULT_CONFIDENCE_THRESHOLD, show_bbox=True):
    try:
        recognizer, meta = load_model_and_map()
    except Exception:
        recognizer, meta = None, None
    label_map = {}
    name_map = {}
    if meta and isinstance(meta, dict):
        label_map = meta.get("label_map", {}) or {}
        name_map = meta.get("name_map", {}) or {}
    if recognizer is None or not label_map:
        blank = np.zeros((CAM_CONFIG["height"], CAM_CONFIG["width"], 3), dtype=np.uint8)
        cv2.putText(blank, "Model not trained. Train first.", (10,120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        ret, jpg = cv2.imencode('.jpg', blank)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n')
        return
    known_label_ids = {}
    for k, v in label_map.items():
        try:
            known_label_ids[int(k)] = v
        except Exception:
            pass
    cam_index = cam_index if cam_index is not None else CAM_CONFIG["index"]
    cap = cv2.VideoCapture(cam_index, cv2.CAP_DSHOW if hasattr(cv2, 'CAP_DSHOW') else 0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_CONFIG["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_CONFIG["height"])
    if not cap.isOpened():
        blank = np.zeros((240, 480, 3), dtype=np.uint8)
        cv2.putText(blank, f"Cannot open camera {cam_index}", (10,120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,0,255), 2)
        ret, jpg = cv2.imencode('.jpg', blank)
        yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n')
        return
    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.05)
                continue
            display = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
            for (x,y,w,h) in faces:
                face = gray[y:y+h, x:x+w]
                try:
                    face_resized = cv2.resize(face, (200,200))
                except Exception:
                    continue
                name = "Unknown"
                matched = False
                confidence = None
                try:
                    label_pred, confidence = recognizer.predict(face_resized)
                    label_pred = int(label_pred)
                except Exception:
                    label_pred = None
                    confidence = None
                if label_pred is not None and label_pred in known_label_ids and confidence is not None:
                    uid = known_label_ids[label_pred]
                    thr = get_user_threshold(uid) or conf_threshold
                    try:
                        conf_val = float(confidence)
                    except Exception:
                        conf_val = None
                    if conf_val is not None and conf_val <= thr:
                        name = name_map.get(uid, uid) if name_map else uid
                        matched = True
                        mark_attendance(uid, name)
                        log_liveness(uid, True, conf_val)
                    else:
                        name = "Unknown"
                        log_liveness(uid, False, conf_val)
                color = (0, 200, 0) if matched else (0, 0, 255)
                if show_bbox:
                    cv2.rectangle(display, (x,y), (x+w, y+h), color, 2)
                txt = f"{name}" + (f" ({confidence:.1f})" if confidence is not None else "")
                cv2.putText(display, txt, (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
            ret2, jpg = cv2.imencode('.jpg', display)
            if not ret2:
                continue
            yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg.tobytes() + b'\r\n')
    finally:
        cap.release()

@app.route("/video_feed")
def video_feed():
    cam = request.args.get("cam")
    thr = float(request.args.get("threshold", DEFAULT_CONFIDENCE_THRESHOLD))
    cam_i = int(cam) if cam is not None else None
    return Response(gen_video_lbph(cam_index=cam_i, conf_threshold=thr), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route("/recognize")
def recognize():
    return render_template_string(T_RECOGNIZE)

@app.route("/attendance")
def attendance():
    df = get_attendance_for_date()
    if df.empty:
        return render_template_string(T_ATTENDANCE, date=today_str(), df_html=None)
    html = df.to_html(index=False)
    return render_template_string(T_ATTENDANCE, date=today_str(), df_html=html)

@app.route("/attendance_export")
def attendance_export():
    df = get_attendance_for_date()
    if df.empty:
        return "No attendance recorded today", 404
    bio = io.StringIO()
    df.to_csv(bio, index=False)
    bio.seek(0)
    return Response(bio.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename=attendance_{today_str()}.csv"})

@app.route("/attendance_export_pdf")
@admin_required
def attendance_export_pdf():
    if not REPORTLAB_AVAILABLE:
        return jsonify({"ok": False, "msg": "reportlab not available"}), 400
    df = get_attendance_for_date()
    if df.empty:
        return "No attendance recorded today", 404
    bio = io.BytesIO()
    c = canvas.Canvas(bio, pagesize=letter)
    width, height = letter
    text_y = height - 40
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, text_y, f"Attendance for {today_str()}")
    text_y -= 30
    c.setFont("Helvetica", 10)
    headers = ["user_id", "name", "time", "status"]
    col_x = [40, 140, 340, 420]
    for i, h in enumerate(headers):
        c.drawString(col_x[i], text_y, h)
    text_y -= 18
    for idx, row in df.iterrows():
        if text_y < 60:
            c.showPage()
            text_y = height - 40
        c.drawString(col_x[0], text_y, str(row.get("user_id", "")))
        c.drawString(col_x[1], text_y, str(row.get("name", "")))
        c.drawString(col_x[2], text_y, str(row.get("time", "")))
        c.drawString(col_x[3], text_y, str(row.get("status", "")))
        text_y -= 16
    c.save()
    bio.seek(0)
    return Response(bio.getvalue(), mimetype="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=attendance_{today_str()}.pdf"})

# ------------------------- User thresholds & liveness -------------------------
def get_user_threshold(user_id):
    if _db is not None:
        try:
            rec = _db.user_thresholds.find_one({"user_id": str(user_id)}, {"_id":0, "threshold":1})
            if rec and "threshold" in rec:
                return float(rec["threshold"])
        except Exception:
            pass
    return None

@app.route("/admin/set_threshold", methods=["POST"])
@admin_required
def admin_set_threshold():
    user_id = request.form.get("user_id")
    thr = request.form.get("threshold")
    if not user_id or thr is None:
        return jsonify({"ok": False, "msg": "user_id and threshold required"}), 400
    try:
        thr_f = float(thr)
    except Exception:
        return jsonify({"ok": False, "msg": "invalid threshold"}), 400
    if _db is not None:
        try:
            _db.user_thresholds.update_one({"user_id": str(user_id)}, {"$set": {"threshold": thr_f}}, upsert=True)
        except Exception as e:
            logger.warning("Failed to save threshold: %s", e)
            return jsonify({"ok": False, "msg": "db error"}), 500
    return jsonify({"ok": True, "msg": f"threshold for {user_id} set to {thr_f}"})

def log_liveness(user_id, passed, confidence=None):
    rec = {"user_id": str(user_id), "passed": bool(passed), "confidence": float(confidence) if confidence is not None else None, "timestamp": datetime.now()}
    if _db is not None:
        try:
            _db.liveness_log.insert_one(rec)
            return True
        except Exception as e:
            logger.warning("Failed to log liveness to DB: %s", e)
    try:
        path = os.path.join(BASE_DIR, "liveness_log.jsonl")
        with open(path, "a", encoding="utf8") as fh:
            fh.write(json.dumps({"user_id": rec["user_id"], "passed": rec["passed"], "confidence": rec["confidence"], "timestamp": rec["timestamp"].isoformat()}) + "\n")
        return True
    except Exception:
        return False

# ------------------------- Admin & utility endpoints (only one /api/cameras) -------------------------
@app.route("/api/encodings")
def api_encodings():
    recognizer, meta = None, None
    known_count = 0
    version = None
    try:
        recognizer, meta = load_model_and_map()
        if meta and isinstance(meta, dict):
            lm = meta.get("label_map", {}) or {}
            known_count = len(lm)
            version = meta.get("version")
    except Exception:
        pass
    return jsonify({"known_count": known_count, "version": version})

# NOTE: only one definition of /api/cameras in entire codebase (this fixed part)
@app.route("/api/cameras")
def api_cameras():
    cams, preferred = probe_cameras(max_index=8, timeout=0.6, prefer_name_substr=CAM_CONFIG.get("preferred_name_substr"))
    return jsonify({"cameras": cams, "preferred_index": preferred})

@app.route("/api/reset_attendance", methods=["POST"])
@admin_required
def api_reset_attendance():
    d = today_str()
    deleted = 0
    if _db is not None:
        res = _db.attendance.delete_many({"date": d})
        deleted = res.deleted_count
    else:
        csv_path = os.path.join(BASE_DIR, f"attendance_{d}.csv")
        if os.path.exists(csv_path):
            try:
                os.remove(csv_path)
                deleted = 1
            except Exception:
                deleted = 0
    return jsonify({"status":"ok", "deleted_for_date": d, "deleted_count": deleted})

@app.route("/admin/delete_user", methods=["POST"])
@admin_required
def admin_delete_user():
    user_id = request.form.get("user_id")
    if not user_id:
        return jsonify({"ok": False, "msg": "provide user_id"}), 400
    delete_user_data(user_id)
    return jsonify({"ok": True, "msg": f"deleted {user_id} dataset and user record"})

@app.route("/admin/set_camera", methods=["POST"])
@admin_required
def admin_set_camera():
    try:
        idx = int(request.form.get("index", CAM_CONFIG["index"]))
        CAM_CONFIG["index"] = idx
        CAM_CONFIG["width"] = 640
        CAM_CONFIG["height"] = 480
        return redirect(url_for("index"))
    except Exception as e:
        return jsonify({"ok": False, "err": str(e)}), 400

@app.route("/admin/enroll_server", methods=["POST"])
@admin_required
def admin_enroll_server():
    j = request.get_json(force=True)
    user_id = j.get("user_id")
    name = j.get("name")
    samples = int(j.get("samples", 20))
    if not user_id or not name:
        return jsonify({"ok": False, "msg": "user_id and name required"}), 400
    cap = cv2.VideoCapture(CAM_CONFIG["index"], cv2.CAP_DSHOW if hasattr(cv2, 'CAP_DSHOW') else 0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAM_CONFIG["width"])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_CONFIG["height"])
    if not cap.isOpened():
        return jsonify({"ok": False, "msg": f"Cannot open server camera {CAM_CONFIG['index']}"}), 500
    saved = 0
    outdir = os.path.join(DATA_DIR, user_id)
    os.makedirs(outdir, exist_ok=True)
    timeout = time.time() + 30  # 30s max
    idx_start = len([n for n in os.listdir(outdir) if n.lower().endswith((".jpg",".png"))])
    try:
        while saved < samples and time.time() < timeout:
            ret, frame = cap.read()
            if not ret:
                time.sleep(0.1)
                continue
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60,60))
            if not len(faces):
                time.sleep(0.12)
                continue
            faces = sorted(faces, key=lambda b: b[2]*b[3], reverse=True)
            x,y,w,h = faces[0]
            face_crop = frame[y:y+h, x:x+w]
            if face_crop.size == 0:
                time.sleep(0.1)
                continue
            fname = os.path.join(outdir, f"{name}_{idx_start+saved}.jpg")
            cv2.imwrite(fname, face_crop)
            saved += 1
            time.sleep(0.25)
    finally:
        cap.release()
    upsert_user(user_id, name)
    return jsonify({"ok": True, "msg": f"Saved {saved}/{samples} samples for {user_id}"})

@app.route("/admin/import_zip", methods=["POST"])
@admin_required
def admin_import_zip():
    f = request.files.get("zipfile")
    if not f:
        return jsonify({"ok": False, "msg": "No file"}), 400
    try:
        z = zipfile.ZipFile(io.BytesIO(f.read()))
    except Exception as e:
        return jsonify({"ok": False, "msg": f"invalid zip: {e}"}), 400
    count = 0
    for name in z.namelist():
        if not name.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue
        parts = name.split('/')
        if len(parts) >= 2:
            uid = parts[-2]
            userdir = os.path.join(DATA_DIR, uid)
            os.makedirs(userdir, exist_ok=True)
            target = os.path.join(userdir, os.path.basename(name))
            with open(target, "wb") as fh:
                fh.write(z.read(name))
            count += 1
    return jsonify({"ok": True, "imported": count})

@app.route("/admin/liveness")
@admin_required
def admin_liveness():
    if _db is not None:
        try:
            docs = list(_db.liveness_log.find({}, {"_id": 0}).sort("timestamp", -1).limit(500))
            if not docs:
                return "<p>No liveness logs</p>"
            return pd.DataFrame(docs).to_html(index=False)
        except Exception:
            pass
    path = os.path.join(BASE_DIR, "liveness_log.jsonl")
    if not os.path.exists(path):
        return "<p>No liveness logs</p>"
    rows = []
    with open(path, "r", encoding="utf8") as fh:
        for line in fh:
            try:
                rows.append(json.loads(line.strip()))
            except Exception:
                continue
    if not rows:
        return "<p>No liveness logs</p>"
    return pd.DataFrame(rows).to_html(index=False)

# Auto train scheduler
_auto_train_enabled = False
_last_dataset_mtime = None

def dataset_mtime():
    mt = 0
    for root, _, files in os.walk(DATA_DIR):
        for fn in files:
            p = os.path.join(root, fn)
            try:
                t = os.path.getmtime(p)
                if t > mt:
                    mt = t
            except Exception:
                pass
    return mt

def auto_train_worker(poll_sec=10):
    global _last_dataset_mtime, _auto_train_enabled
    while True:
        if not _auto_train_enabled:
            time.sleep(2)
            continue
        try:
            mt = dataset_mtime()
            if _last_dataset_mtime is None:
                _last_dataset_mtime = mt
            if mt > _last_dataset_mtime:
                logger.info("Dataset changed, starting auto-train")
                start_training_thread_if_idle()
                _last_dataset_mtime = mt
        except Exception as e:
            logger.exception("auto_train_worker error: %s", e)
        time.sleep(poll_sec)

_auto_train_thread = threading.Thread(target=auto_train_worker, daemon=True)
_auto_train_thread.start()

@app.route("/admin/enable_auto_train", methods=["POST"])
@admin_required
def enable_auto_train():
    global _auto_train_enabled, _last_dataset_mtime
    _auto_train_enabled = True
    _last_dataset_mtime = dataset_mtime()
    return jsonify({"ok": True, "msg": "auto-train enabled"})

# ------------------------- Main program and CLI -------------------------
def cli_train_and_exit():
    print("Building training set...")
    X, y, label_map, name_map = build_training_set()
    if not X:
        print("No faces found. Capture images first.")
        return 2
    print(f"Training on {len(X)} faces across {len(label_map)} labels...")
    recognizer = create_recognizer()
    X_prepped = []
    for f in X:
        arr = np.asarray(f)
        if arr.ndim != 2:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY) if arr.ndim == 3 else arr
        arr = arr.astype(np.uint8)
        X_prepped.append(arr)
    y_arr = np.asarray(y, dtype=np.int32)
    recognizer.train(X_prepped, y_arr)
    meta = {"label_map": label_map, "name_map": name_map, "version": datetime.now().isoformat()}
    atomic_save_model(recognizer, meta)
    print("Saved model.")
    return 0

# Entry point
if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        sys.exit(cli_train_and_exit())
    try:
        client = get_mongo_client()
        if client:
            client.server_info()
            logger.info("Connected to MongoDB at %s", MONGO_URI)
    except Exception as e:
        logger.warning("Failed to connect to MongoDB at %s: %s", MONGO_URI, e)
    print("Using BASE_DIR =", BASE_DIR)
    print("Model path:", MODEL_FILE)
    print("Open http://localhost:5000 in your browser")
    try:
        print("DEBUG: Flask URL map ->", app.url_map)
    except Exception as e:
        print("DEBUG: failed to print url_map:", e)

    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=True, threaded=True)