"""
main.py -- FastAPI backend
----------------------------
รับภาพจาก client (base64) -> ประมวลผลด้วย MediaPipe -> ทำนายผล -> คืนข้อความ

ทำไมประมวลผลฝั่ง server แทนที่จะทำในเบราว์เซอร์/มือถือ:
- แก้ปัญหา "เปิดเครื่องนี้ได้เครื่องนั้นไม่ได้" เพราะโมเดลรันบนเครื่องเดียว (server)
  ผลลัพธ์เหมือนกันทุกอุปกรณ์ที่เข้าถึง ไม่ขึ้นกับสเปกมือถือของผู้ใช้
- Frontend (Streamlit) มีหน้าที่แค่ "ส่งภาพ" กับ "แสดงผล" เท่านั้น ไม่มี logic ปนอยู่
  ทำให้โค้ดแยกชั้นชัดเจน แก้ปัญหาโครงสร้างยุ่งเหยิงของโปรเจกต์เดิม

รันด้วยคำสั่ง (จาก root โปรเจกต์):
    uvicorn backend.main:app --reload --port 8000
"""

import base64
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from data_collection.labels import to_display_name

from backend.inference.feature_extraction import (
    HolisticExtractor,
    normalize_frame_landmarks,
)
from backend.inference.model import (
    static_model,
    dynamic_model,
    ModelNotTrainedError,
)

app = FastAPI(title="Thai Sign Language Translator API")

# อนุญาตให้ frontend (คนละ origin เช่น Streamlit) เรียก API ได้
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ตอน deploy จริงควรจำกัด origin ให้แคบลง
    allow_methods=["*"],
    allow_headers=["*"],
)

# extractor ตัวเดียวใช้ร่วมกันทั้ง process เพื่อไม่ต้อง init ใหม่ทุก request (เร็วขึ้นมาก)
_extractor = HolisticExtractor()

# buffer สำหรับสะสมเฟรมของคำศัพท์ที่กำลังทำ (แยกตาม session id ถ้ามีหลายผู้ใช้พร้อมกัน)
_sequence_buffers: dict[str, deque] = {}


class FramePayload(BaseModel):
    image_base64: str  # ภาพเดียว, ใช้สำหรับทำนายตัวอักษร
    session_id: str = "default"


class SequenceResetPayload(BaseModel):
    session_id: str = "default"


def _decode_base64_image(image_base64: str) -> np.ndarray:
    try:
        img_bytes = base64.b64decode(image_base64.split(",")[-1])
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        img_bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise ValueError("decode คืนค่า None")
        return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"ภาพไม่ถูกต้อง: {e}")


@app.get("/health")
def health():
    return {
        "status": "ok",
        "static_model_ready": static_model.is_ready,
        "dynamic_model_ready": dynamic_model.is_ready,
    }


@app.post("/predict/letter")
def predict_letter(payload: FramePayload):
    """ทำนายตัวอักษรภาษามือไทยจากภาพนิ่งเฟรมเดียว"""
    image_rgb = _decode_base64_image(payload.image_base64)
    raw_landmarks = _extractor.process(image_rgb)
    feature_vector = normalize_frame_landmarks(raw_landmarks)

    try:
        result = static_model.predict(feature_vector)
    except ModelNotTrainedError as e:
        raise HTTPException(status_code=503, detail=str(e))

    return result


@app.post("/predict/word/frame")
def add_frame_to_sequence(payload: FramePayload):
    """
    เพิ่มเฟรมเข้า buffer ของคำศัพท์ที่กำลังทำท่าอยู่ (เรียกทุกเฟรมขณะอัดวิดีโอสั้นๆ)
    เมื่อ buffer ครบความยาวที่กำหนด จะทำนายคำศัพท์และคืนผลลัพธ์ พร้อมล้าง buffer
    """
    image_rgb = _decode_base64_image(payload.image_base64)
    raw_landmarks = _extractor.process(image_rgb)
    feature_vector = normalize_frame_landmarks(raw_landmarks)

    buf = _sequence_buffers.setdefault(
        payload.session_id, deque(maxlen=dynamic_model.SEQUENCE_LENGTH)
    )
    buf.append(feature_vector)

    if len(buf) < dynamic_model.SEQUENCE_LENGTH:
        return {"status": "collecting", "frames_collected": len(buf),
                "frames_needed": dynamic_model.SEQUENCE_LENGTH}

    sequence = np.array(buf)
    try:
        result = dynamic_model.predict(sequence)
    except ModelNotTrainedError as e:
        raise HTTPException(status_code=503, detail=str(e))

    buf.clear()
    result["label"] = to_display_name(result["label"])   # <-- เพิ่มบรรทัดนี้
    result["status"] = "predicted"
    return result


@app.post("/predict/word/reset")
def reset_sequence(payload: SequenceResetPayload):
    """ล้าง buffer ของ session (เช่น เมื่อผู้ใช้กดเริ่มคำใหม่ก่อนครบเฟรม)"""
    _sequence_buffers.pop(payload.session_id, None)
    return {"status": "reset"}


@app.on_event("shutdown")
def shutdown_event():
    _extractor.close()


# เสิร์ฟหน้า PWA จาก backend เดียวกัน — เปิดที่ http://<ip>:8000/app/
# วิธีนี้ทำให้ไม่ต้องรัน server แยกสำหรับ frontend และมือถือเข้าผ่าน IP เดียวกับ backend ได้เลย
_pwa_dir = Path(__file__).resolve().parent.parent / "frontend"
if _pwa_dir.exists():
    app.mount("/app", StaticFiles(directory=str(_pwa_dir), html=True), name="pwa")
