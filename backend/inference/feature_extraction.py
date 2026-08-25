"""
feature_extraction.py
----------------------
แปลงภาพ (frame) เป็น landmark ด้วย MediaPipe Holistic แล้ว normalize
ให้เป็นค่าที่ไม่ขึ้นกับตำแหน่ง/ระยะห่างจากกล้อง/ขนาดร่างกายของผู้ใช้แต่ละคน

ทำไมต้อง normalize:
โปรเจกต์เดิมแม่นยำต่ำส่วนหนึ่งเพราะโมเดลเรียนรู้ตำแหน่ง pixel ตรงๆ
ซึ่งเปลี่ยนไปตามระยะห่างจากกล้อง/ความละเอียดของมือถือแต่ละเครื่อง
การ normalize เทียบกับจุดอ้างอิงบนร่างกาย (ไหล่) ทำให้ feature
คงที่ไม่ว่าจะถ่ายจากมือถือรุ่นไหน ระยะไหน -> แก้ปัญหาไม่เสถียนข้ามเครื่องด้วย
"""

import numpy as np
import mediapipe as mp

mp_holistic = mp.solutions.holistic

# จำนวนจุด landmark ตามที่ MediaPipe กำหนดไว้ตายตัว
N_POSE = 33
N_HAND = 21

# ใช้เฉพาะ landmark ส่วนบนของร่างกายที่เกี่ยวกับภาษามือ (ไหล่ขึ้นไป)
# เพื่อลด noise จากขาที่ไม่เกี่ยวกับการสื่อสาร
POSE_UPPER_BODY_INDICES = list(range(11, 25))  # ไหล่, แขน, สะโพก (ใช้เป็นจุดอ้างอิงสเกล)


class HolisticExtractor:
    """Wrapper รอบ MediaPipe Holistic สำหรับดึง landmark จากภาพเดียว"""

    def __init__(self, static_image_mode: bool = False, model_complexity: int = 1):
        self._holistic = mp_holistic.Holistic(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

    def close(self):
        self._holistic.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def process(self, image_rgb: np.ndarray) -> dict:
        """
        รับภาพ RGB (H, W, 3) คืนค่า dict ของ landmark ดิบ (ยังไม่ normalize)
        ค่าที่คืน: pose, left_hand, right_hand เป็น numpy array หรือ None ถ้าตรวจไม่เจอ
        """
        results = self._holistic.process(image_rgb)

        pose = self._landmarks_to_array(results.pose_landmarks, N_POSE, with_visibility=True)
        left_hand = self._landmarks_to_array(results.left_hand_landmarks, N_HAND)
        right_hand = self._landmarks_to_array(results.right_hand_landmarks, N_HAND)

        return {"pose": pose, "left_hand": left_hand, "right_hand": right_hand}

    @staticmethod
    def _landmarks_to_array(landmark_list, n_points, with_visibility=False):
        if landmark_list is None:
            n_cols = 4 if with_visibility else 3
            return np.zeros((n_points, n_cols), dtype=np.float32)

        pts = []
        for lm in landmark_list.landmark:
            if with_visibility:
                pts.append([lm.x, lm.y, lm.z, lm.visibility])
            else:
                pts.append([lm.x, lm.y, lm.z])
        return np.array(pts, dtype=np.float32)


def normalize_frame_landmarks(raw: dict) -> np.ndarray:
    """
    รับ dict landmark ดิบจาก HolisticExtractor.process()
    คืนค่า 1 มิติ (flat vector) ที่ normalize แล้ว พร้อมป้อนเข้าโมเดล

    ขั้นตอน normalize:
    1. หาจุดกึ่งกลางไหล่ (landmark 11, 12 ของ pose) เป็นจุดอ้างอิง (origin)
    2. หาระยะห่างระหว่างไหล่เป็นหน่วยสเกล (แก้ปัญหาระยะใกล้/ไกลกล้อง)
    3. ลบ origin และหารด้วยสเกลทุกจุด (ทั้ง pose, มือซ้าย, มือขวา)
    """
    pose = raw["pose"]
    left_hand = raw["left_hand"]
    right_hand = raw["right_hand"]

    left_shoulder = pose[11, :3]
    right_shoulder = pose[12, :3]
    origin = (left_shoulder + right_shoulder) / 2.0
    scale = np.linalg.norm(left_shoulder - right_shoulder)
    scale = scale if scale > 1e-6 else 1.0  # กันหารด้วยศูนย์เมื่อตรวจไม่เจอไหล่

    def _norm(points_3d_or_4d):
        xyz = points_3d_or_4d[:, :3]
        normed = (xyz - origin) / scale
        if points_3d_or_4d.shape[1] == 4:  # pose มี visibility เพิ่มมา
            return np.concatenate([normed, points_3d_or_4d[:, 3:4]], axis=1)
        return normed

    pose_n = _norm(pose)[POSE_UPPER_BODY_INDICES]
    left_n = _norm(left_hand)
    right_n = _norm(right_hand)

    return np.concatenate([pose_n.flatten(), left_n.flatten(), right_n.flatten()])


def feature_vector_length() -> int:
    """ความยาวของ feature vector ต่อ 1 เฟรม ใช้กำหนด input shape ของโมเดล"""
    n_pose = len(POSE_UPPER_BODY_INDICES) * 4
    n_hand = N_HAND * 3 * 2
    return n_pose + n_hand
