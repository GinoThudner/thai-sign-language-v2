"""
model.py
---------
Interface กลางสำหรับโมเดลสองประเภท:

1. StaticSignModel   -> จำแนกตัวอักษรภาษามือไทย (ก-ฮ) ซึ่งเป็นท่าทาง "นิ่ง" ต่อ 1 เฟรม
2. DynamicSignModel  -> จำแนกคำศัพท์ที่มีการเคลื่อนไหว (sequence ของหลายเฟรม)

ตอนนี้ยังไม่มีข้อมูล/โมเดลเทรนแล้ว ทุกคลาสจึงมี flag `is_ready`
และจะ raise ModelNotTrainedError ถ้าถูกเรียก predict ก่อนโหลดโมเดลจริง
วิธีนี้ทำให้ backend รันได้ทันที (เทส endpoint ได้) แม้ยังไม่มีโมเดล
"""

from __future__ import annotations
import pickle
from pathlib import Path
from typing import List

import numpy as np

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


class ModelNotTrainedError(Exception):
    """เกิดขึ้นเมื่อพยายาม predict ก่อนที่จะมีไฟล์โมเดลเทรนแล้ววางไว้ใน backend/models/"""
    pass


class StaticSignModel:
    """โมเดลจำแนกตัวอักษร จาก feature vector 1 เฟรม (เช่น RandomForest / SVM)"""

    MODEL_PATH = MODELS_DIR / "static_sign_model.pkl"
    LABELS_PATH = MODELS_DIR / "static_labels.pkl"

    def __init__(self):
        self.model = None
        self.labels: List[str] = []
        self.is_ready = False
        self._try_load()

    def _try_load(self):
        if self.MODEL_PATH.exists() and self.LABELS_PATH.exists():
            with open(self.MODEL_PATH, "rb") as f:
                self.model = pickle.load(f)
            with open(self.LABELS_PATH, "rb") as f:
                self.labels = pickle.load(f)
            self.is_ready = True

    def predict(self, feature_vector: np.ndarray) -> dict:
        if not self.is_ready:
            raise ModelNotTrainedError(
                "ยังไม่มีโมเดลตัวอักษร กรุณาเทรนและวางไฟล์ที่ backend/models/static_sign_model.pkl"
            )
        proba = self.model.predict_proba([feature_vector])[0]
        best_idx = int(np.argmax(proba))
        return {"label": self.labels[best_idx], "confidence": float(proba[best_idx])}


class DynamicSignModel:
    """โมเดลจำแนกคำศัพท์ จาก sequence ของ feature vector หลายเฟรม (เช่น LSTM/GRU)"""

    MODEL_PATH = MODELS_DIR / "dynamic_sign_model.h5"
    LABELS_PATH = MODELS_DIR / "dynamic_labels.pkl"
    SEQUENCE_LENGTH = 30  # จำนวนเฟรมต่อ 1 คำ (ปรับได้ตอนเทรนจริง)

    def __init__(self):
        self.model = None
        self.labels: List[str] = []
        self.is_ready = False
        self._try_load()

    def _try_load(self):
        if self.MODEL_PATH.exists() and self.LABELS_PATH.exists():
            # import แบบ lazy เพื่อไม่บังคับให้ลง tensorflow ถ้ายังไม่ถึงขั้นตอนนี้
            from tensorflow.keras.models import load_model

            self.model = load_model(self.MODEL_PATH)
            with open(self.LABELS_PATH, "rb") as f:
                self.labels = pickle.load(f)
            self.is_ready = True

    def predict(self, sequence: np.ndarray) -> dict:
        if not self.is_ready:
            raise ModelNotTrainedError(
                "ยังไม่มีโมเดลคำศัพท์ กรุณาเทรนและวางไฟล์ที่ backend/models/dynamic_sign_model.h5"
            )
        if sequence.shape[0] != self.SEQUENCE_LENGTH:
            raise ValueError(
                f"ต้องการ sequence ยาว {self.SEQUENCE_LENGTH} เฟรม แต่ได้รับ {sequence.shape[0]}"
            )
        proba = self.model.predict(np.expand_dims(sequence, axis=0), verbose=0)[0]
        best_idx = int(np.argmax(proba))
        return {"label": self.labels[best_idx], "confidence": float(proba[best_idx])}


# Singleton instances ให้ backend/main.py import ไปใช้ตรงๆ โดยโหลดโมเดลแค่ครั้งเดียวตอน start server
static_model = StaticSignModel()
dynamic_model = DynamicSignModel()
