
### Fichier: `requirements.txt`





import os
import time
import json
import sqlite3
import hashlib
import threading
import queue
from datetime import datetime, timezone

import yaml
import cv2
import numpy as np
import paho.mqtt.client as mqtt
import requests
import pytesseract
from PIL import Image
import onnxruntime as ort

from fastapi import FastAPI
import uvicorn

# ----------------------- Utils -----------------------

def now_iso():
    return datetime.now(timezone.utc).isoformat()


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


# ----------------------- Configuration -----------------------
CONFIG_PATH = os.environ.get('PI_AGENT_CONFIG', 'config_example.yaml')
with open(CONFIG_PATH, 'r') as f:
    cfg = yaml.safe_load(f)

DEVICE_ID = cfg.get('device_id', 'pi-000')
CAM_IDX = cfg.get('camera_index', 0)
WIDTH = cfg.get('frame_width', 1280)
HEIGHT = cfg.get('frame_height', 720)
FRAME_SKIP = cfg.get('frame_skip', 2)

MQTT_CFG = cfg.get('mqtt', {})
MINIO_CFG = cfg.get('minio', {})
BACKEND_INGEST = cfg.get('backend', {}).get('ingest_api')

BUFFER_DB = cfg.get('buffer_db', './detections_queue.db')
UPLOAD_ATTEMPTS = cfg.get('upload_attempts', 5)
UPLOAD_RETRY = cfg.get('upload_retry_seconds', 10)
DEDUP_WINDOW = cfg.get('dedup_window_seconds', 60)

OCR_CFG = cfg.get('ocr', {})
if OCR_CFG.get('use_tesseract'):
    pytesseract.pytesseract.tesseract_cmd = OCR_CFG.get('tesseract_cmd','/usr/bin/tesseract')

# ----------------------- DB (buffer) -----------------------
conn = sqlite3.connect(BUFFER_DB, check_same_thread=False)
with open('db_schema.sql','r') as f:
    conn.executescript(f.read())
conn.commit()

DB_LOCK = threading.Lock()


def enqueue_detection(dedup_key, payload_json, image_path):
    with DB_LOCK:
        cur = conn.cursor()
        try:
            cur.execute("INSERT INTO pending_uploads (dedup_key,payload_json,image_path) VALUES (?,?,?)",
                        (dedup_key, json.dumps(payload_json), image_path))
            conn.commit()
            print('Enqueued detection', dedup_key)
            return True
        except sqlite3.IntegrityError:
            # duplicate dedup_key
            print('Duplicate detection skipped', dedup_key)
            return False


def pop_next_pending():
    with DB_LOCK:
        cur = conn.cursor()
        cur.execute("SELECT id,dedup_key,payload_json,image_path,tries FROM pending_uploads ORDER BY id LIMIT 1")
        row = cur.fetchone()
        if not row:
            return None
        cur.execute("UPDATE pending_uploads SET tries = tries + 1, last_try = CURRENT_TIMESTAMP WHERE id = ?", (row[0],))
        conn.commit()
        return {'id': row[0], 'dedup_key': row[1], 'payload': json.loads(row[2]), 'image_path': row[3], 'tries': row[4]}


def delete_pending(id_):
    with DB_LOCK:
        cur = conn.cursor()
        cur.execute('DELETE FROM pending_uploads WHERE id = ?', (id_,))
        conn.commit()


# ----------------------- MQTT -----------------------
mqtt_client = mqtt.Client()
if MQTT_CFG.get('username'):
    mqtt_client.username_pw_set(MQTT_CFG.get('username'), MQTT_CFG.get('password'))

MQTT_HOST = MQTT_CFG.get('host')
MQTT_PORT = MQTT_CFG.get('port', 1883)
TOPIC_PREFIX = MQTT_CFG.get('topic_prefix', 'detections')


def mqtt_connect():
    mqtt_client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    mqtt_client.loop_start()


def publish_detection(topic_suffix, payload):
    topic = f"{TOPIC_PREFIX}/{topic_suffix}"
    mqtt_client.publish(topic, json.dumps(payload), qos=1)
    print('Published to MQTT', topic)

# ----------------------- ONNX Detector (optional) -----------------------
# The code below expects an ONNX detection model that outputs bounding boxes.
# If you don't have a model, the script will attempt a simple heuristic (background subtract / contours)

DETECTOR_SESSION = None
DETECTOR_INPUT_NAME = None

MODEL_PATH = os.environ.get('DETECTION_MODEL','')
if MODEL_PATH and os.path.exists(MODEL_PATH):
    try:
        DETECTOR_SESSION = ort.InferenceSession(MODEL_PATH, providers=['CPUExecutionProvider'])
        DETECTOR_INPUT_NAME = DETECTOR_SESSION.get_inputs()[0].name
        print('Loaded ONNX model', MODEL_PATH)
    except Exception as e:
        print('Failed to load ONNX model:', e)
        DETECTOR_SESSION = None


def run_detector_onnx(frame):
    # expects BGR input
    h, w = frame.shape[:2]
    img = cv2.resize(frame, (320, 320))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = img.astype(np.float32) / 255.0
    img = np.transpose(img, (2,0,1))[None, ...]
    out = DETECTOR_SESSION.run(None, {DETECTOR_INPUT_NAME: img})
    # NOTE: this is model-specific. You must adapt parsing.
    # For the example, assume boxes in out[0] as (N,6) = [x1,y1,x2,y2,score,class]
    boxes = []
    try:
        preds = out[0]
        for p in preds:
            x1,y1,x2,y2,score,cls = p
            if score > 0.4:
                # de-normalize from 320 back to frame size
                scale_x = w/320.0
                scale_y = h/320.0
                boxes.append({'bbox':[int(x1*scale_x), int(y1*scale_y), int((x2-x1)*scale_x), int((y2-y1)*scale_y)], 'score': float(score)})
    except Exception as e:
        print('Detector parse failed', e)
    return boxes


# Fallback naive detector: background subtraction + contours
bg_sub = cv2.createBackgroundSubtractorMOG2(history=100, varThreshold=50)


def run_fallback_detector(frame):
    fg = bg_sub.apply(frame)
    _,thr = cv2.threshold(fg,200,255,cv2.THRESH_BINARY)
    # morphological
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(5,5))
    thr = cv2.morphologyEx(thr, cv2.MORPH_OPEN, kernel)
    cnts, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    h,w = frame.shape[:2]
    for c in cnts:
        x,y,ww,hh = cv2.boundingRect(c)
        if ww*hh < 500: continue
        # heuristic: wide shapes likely vehicle
        if ww > 0.3*w or hh > 0.1*h:
            boxes.append({'bbox':[x,y,ww,hh], 'score':0.5})
    return boxes


# ----------------------- OCR -----------------------

def do_ocr_on_image(img):
    # img is BGR numpy
    try:
        pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        txt = pytesseract.image_to_string(pil, config='--psm 7')
        txt = ''.join(ch for ch in txt if ch.isalnum() or ch in ['-'])
        txt = txt.strip()
        return txt
    except Exception as e:
        print('OCR failed', e)
        return ''


# ----------------------- Upload helper -----------------------

def request_presigned_url(filename):
    # ask backend for presigned URL (POST with metadata)
    # backend should return JSON {url:..., fields:...} or {url: 'https://...'}
    endpoint = MINIO_CFG.get('presign_endpoint')
    if not endpoint:
        return None
    data = {'device_id': DEVICE_ID, 'bucket': MINIO_CFG.get('bucket','detections'), 'filename': filename}
    try:
        r = requests.post(endpoint, json=data, timeout=10)
        if r.status_code == 200:
            return r.json()
    except Exception as e:
        print('Presign request failed', e)
    return None


def upload_file_presigned(presign, local_path):
    # presign may be {url, fields} for form upload, or {url} for PUT
    try:
        if 'fields' in presign:
            files = {'file': open(local_path,'rb')}
            data = presign.get('fields', {})
            r = requests.post(presign['url'], data=data, files=files, timeout=30)
        else:
            with open(local_path,'rb') as f:
                r = requests.put(presign['url'], data=f, timeout=30)
        return r.status_code in (200,204)
    except Exception as e:
        print('Upload failed', e)
        return False


# ----------------------- Worker: upload loop -----------------------

def upload_worker():
    while True:
        item = pop_next_pending()
        if not item:
            time.sleep(1)
            continue
        id_ = item['id']
        payload = item['payload']
        path = item['image_path']
        # try upload
        success = False
        for attempt in range(UPLOAD_ATTEMPTS):
            presign = request_presigned_url(os.path.basename(path))
            if presign is None:
                time.sleep(UPLOAD_RETRY)
                continue
            ok = upload_file_presigned(presign, path)
            if ok:
                success = True
                break
            time.sleep(UPLOAD_RETRY)
        if success:
            # if backend ingest API is provided, call it with payload including final image URL
            if BACKEND_INGEST:
                try:
                    # The presign response may include the final object URL in presign['object_url']
                    final_url = presign.get('object_url') if presign else None
                    payload['image_url'] = final_url
                    rr = requests.post(BACKEND_INGEST, json=payload, timeout=10)
                    if rr.status_code not in (200,201):
                        print('Backend ingest failed', rr.status_code, rr.text)
                except Exception as e:
                    print('Backend ingest exception', e)
            # publish via MQTT
            try:
                publish_detection(DEVICE_ID, payload)
            except Exception as e:
                print('MQTT publish failed', e)
            # remove from local DB
            delete_pending(id_)
            # optionally remove local file
            try:
                os.remove(path)
            except Exception:
                pass
        else:
            # leave item in DB (tries incremented). If too many tries, could move to dead-letter or drop.
            print('Failed uploading after attempts, will retry later', id_)
            time.sleep(UPLOAD_RETRY)


# ----------------------- Capture loop -----------------------

def capture_loop():
    cap = cv2.VideoCapture(CAM_IDX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print('Camera read failed, retrying..')
            time.sleep(1)
            continue
        frame_idx += 1
        if FRAME_SKIP and (frame_idx % (FRAME_SKIP+1) != 0):
            continue
        # detect vehicles
        boxes = []
        if DETECTOR_SESSION:
            try:
                boxes = run_detector_onnx(frame)
            except Exception as e:
                print('ONNX detector error', e)
                boxes = run_fallback_detector(frame)
        else:
            boxes = run_fallback_detector(frame)

        for b in boxes:
            x,y,w,h = b['bbox']
            veh_roi = frame[y:y+h, x:x+w]
            # plate detection inside vehicle bbox: simple heuristic - search for small wide contours near lower half
            gray = cv2.cvtColor(veh_roi, cv2.COLOR_BGR2GRAY)
            _,th = cv2.threshold(gray, 120,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
            cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            plate_region = None
            for c in cnts:
                px,py,pw,ph = cv2.boundingRect(c)
                # heuristics: narrow rectangle
                aspect = pw/(ph+1)
                if pw*ph < 100: continue
                if 2 < aspect < 8 and py > h*0.1:
                    plate_region = (px,py,pw,ph)
                    break
            if not plate_region:
                # fallback: take lower third of veh_roi
                ph = max(20, int(h*0.2))
                plate_region = (0, int(h*0.6), w, ph)
            px,py,pw,ph = plate_region
            plate_crop = veh_roi[py:py+ph, px:px+pw]
            plate_text = do_ocr_on_image(plate_crop)
            if not plate_text:
                continue
            ts = now_iso()
            dedup_key = sha256_str(DEVICE_ID + '|' + plate_text + '|' + str(int(time.time()/DEDUP_WINDOW)))
            filename = f"{DEVICE_ID}_{int(time.time())}_{dedup_key[:8]}.jpg"
            local_path = os.path.join('/tmp', filename)
            cv2.imwrite(local_path, plate_crop)
            payload = {
                'device_id': DEVICE_ID,
                'camera_id': CAM_IDX,
                'detected_at': ts,
                'plate_text': plate_text,
                'plate_confidence': 0.8,
                'vehicle_bbox': {'x':int(x),'y':int(y),'w':int(w),'h':int(h)},
                'plate_bbox': {'x':int(px),'y':int(py),'w':int(pw),'h':int(ph)},
                'local_path': local_path
            }
            enqueued = enqueue_detection(dedup_key, payload, local_path)
            if not enqueued:
                try:
                    os.remove(local_path)
                except Exception:
                    pass


# ----------------------- HTTP /health -----------------------
app = FastAPI()

@app.get('/health')
def health():
    return {'status':'ok','device_id':DEVICE_ID, 'time': now_iso()}

@app.get('/metrics')
def metrics():
    # simple metrics listing
    with DB_LOCK:
        cur = conn.cursor()
        cur.execute('SELECT COUNT(*) FROM pending_uploads')
        pending = cur.fetchone()[0]
    return {'pending_uploads': pending}


# ----------------------- Main -----------------------
if __name__ == '__main__':
    # start MQTT
    try:
        mqtt_connect()
    except Exception as e:
        print('MQTT connect failed', e)
    # start upload worker
    t = threading.Thread(target=upload_worker, daemon=True)
    t.start()
    # start capture loop in separate thread
    t2 = threading.Thread(target=capture_loop, daemon=True)
    t2.start()
    # start HTTP server (uvicorn)
    uvicorn.run(app, host='0.0.0.0', port=8000)
