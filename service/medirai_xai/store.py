"""Audit record, consented images, clinician feedback and biopsy outcomes (SQLite + an image folder).

Always stored per prediction: request id, time, versions, operating point, the response, and a SHA-256 of the
uploaded bytes (not the image). The image is kept only when capture.consent_storage is true, with EXIF stripped
(re-encoded from pixels). Patient and lesion references are stored only as HMAC-SHA256 with MEDIRAI_XAI_REF_SALT, so
the store can group cases by patient without holding the reference. Point `store.path` at a persistent disk or a
GCS FUSE mount; the export tool (export.py) turns the store into a training split.
"""
import hashlib
import hmac
import json
import os
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
  request_id TEXT PRIMARY KEY, created_at TEXT NOT NULL, image_sha256 TEXT NOT NULL, image_path TEXT,
  consent_storage INTEGER NOT NULL, consent_training INTEGER NOT NULL, patient_key TEXT, lesion_key TEXT,
  fitzpatrick INTEGER, device TEXT, body_site TEXT, photo_type TEXT, captured_at TEXT,
  bundle_id TEXT NOT NULL, mode TEXT NOT NULL, label TEXT NOT NULL, review INTEGER NOT NULL, response TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS feedback (
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT NOT NULL, created_at TEXT NOT NULL, body TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS outcomes (
  id INTEGER PRIMARY KEY AUTOINCREMENT, request_id TEXT, lesion_key TEXT, created_at TEXT NOT NULL,
  malignant INTEGER NOT NULL, category TEXT NOT NULL, source TEXT NOT NULL, body TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS predictions_lesion ON predictions(lesion_key);
"""


def now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Store:
    def __init__(self, path, keep_images=True):
        self.root = Path(path)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        self.keep_images = keep_images
        self.lock = threading.Lock()
        self.db = sqlite3.connect(self.root / "medirai_xai.sqlite3", check_same_thread=False)
        self.db.executescript(SCHEMA)
        self.salt = os.environ.get("MEDIRAI_XAI_REF_SALT", "").encode()

    def ref_key(self, ref):
        if not ref:
            return None
        if not self.salt:
            raise ValueError("patient_ref/lesion_ref given but MEDIRAI_XAI_REF_SALT is not set")
        return hmac.new(self.salt, ref.encode(), hashlib.sha256).hexdigest()

    def save_prediction(self, response: dict, capture: dict, raw: bytes, image):
        """image: the preprocessed PIL image (768 px, pixels only), saved only with consent."""
        rid = response["request_id"]
        consent_s = bool(capture.get("consent_storage"))
        consent_t = consent_s and bool(capture.get("consent_training"))
        img_path = None
        if consent_s and self.keep_images:
            img_path = f"images/{rid}.jpg"
            image.save(self.root / img_path, format="JPEG", quality=95)   # new file from pixels: no EXIF
        cap_at = capture.get("captured_at")
        row = (rid, response["created_at"], hashlib.sha256(raw).hexdigest(), img_path, int(consent_s), int(consent_t),
               self.ref_key(capture.get("patient_ref")), self.ref_key(capture.get("lesion_ref")),
               capture.get("fitzpatrick"), capture.get("device"), capture.get("body_site"), capture.get("photo_type"),
               cap_at.isoformat() if hasattr(cap_at, "isoformat") else cap_at,
               response["versions"]["bundle_id"], response["prediction"]["mode"], response["prediction"]["label"],
               int(response["review"]["recommended"]), json.dumps(response, default=str))
        with self.lock, self.db:
            self.db.execute(f"INSERT INTO predictions VALUES ({','.join('?' * len(row))})", row)
        return {"image_stored": img_path is not None, "eligible_for_training": consent_t and img_path is not None}

    def exists(self, request_id):
        with self.lock:
            return self.db.execute("SELECT 1 FROM predictions WHERE request_id=?", (request_id,)).fetchone() is not None

    def save_feedback(self, body: dict):
        if not self.exists(body["request_id"]):
            raise KeyError(body["request_id"])
        with self.lock, self.db:
            self.db.execute("INSERT INTO feedback(request_id, created_at, body) VALUES (?,?,?)",
                            (body["request_id"], now(), json.dumps(body, default=str)))
        return 1

    def save_outcome(self, body: dict):
        lesion_key = self.ref_key(body.get("lesion_ref"))
        if body.get("request_id"):
            if not self.exists(body["request_id"]):
                raise KeyError(body["request_id"])
            n = 1
        elif lesion_key:
            with self.lock:
                n = self.db.execute("SELECT COUNT(*) FROM predictions WHERE lesion_key=?",
                                    (lesion_key,)).fetchone()[0]
            if not n:
                raise KeyError("lesion_ref")
        else:
            raise ValueError("give request_id or lesion_ref")
        stored = {k: v for k, v in body.items() if k != "lesion_ref"}
        with self.lock, self.db:
            self.db.execute("INSERT INTO outcomes(request_id, lesion_key, created_at, malignant, category, source, body)"
                            " VALUES (?,?,?,?,?,?,?)", (body.get("request_id"), lesion_key, now(),
                                                        int(body["malignant"]), body["category"], body["source"],
                                                        json.dumps(stored, default=str)))
        return n
