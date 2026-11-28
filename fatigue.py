# fatigue.py
import math

import numpy as np

def calculate_distance(p1, p2):
    return np.sqrt((p1.x - p2.x)**2 + (p1.y - p2.y)**2)

def eye_ear(landmarks):
    """Eye aspect ratio. When the head is turned, the far eye is partly hidden by the nose,
    so only the nearer eye (the one that looks wider) is used. Otherwise both eyes are averaged."""
    lv = calculate_distance(landmarks[159], landmarks[145])
    lh = calculate_distance(landmarks[33], landmarks[133])
    rv = calculate_distance(landmarks[386], landmarks[374])
    rh = calculate_distance(landmarks[362], landmarks[263])
    left = lv / lh if lh > 0 else 0.0
    right = rv / rh if rh > 0 else 0.0
    if lh > 0 and rh > 0:
        if lh > 1.15 * rh:
            return left
        if rh > 1.15 * lh:
            return right
    return (left + right) / 2.0


def analyze_landmarks(landmarks, closed_frames, mouth_open_frames, head_down_frames, step=1.0, ear_thresh=0.18,
                      yaw_deg=0.0, pitch_deg=0.0, head_down_flag=None, ear_value=None, limit_scale=1.0):
    """
    Analyzes facial landmarks for blinks, yawns, head tilt, and gaze direction.
    Distinguishes normal eye blinks from continuous drowsy eye closures.
    """
    # 1. Eye Aspect Ratio (EAR) - nearer eye when the head is turned
    ear = eye_ear(landmarks)

    # camera mounted at an angle: undo the foreshortening caused by head yaw / pitch
    corr = max(0.55, math.cos(math.radians(abs(yaw_deg)))) / max(0.55, math.cos(math.radians(abs(pitch_deg))))
    ear *= corr
    if ear_value is not None:          # already corrected and smoothed by the caller
        ear = ear_value

    # 2. Mouth Aspect Ratio (MAR)
    top_lip = landmarks[13]
    bottom_lip = landmarks[14]
    left_corner = landmarks[61]
    right_corner = landmarks[291]

    mouth_height = calculate_distance(top_lip, bottom_lip)
    mouth_width = calculate_distance(left_corner, right_corner)
    mar = (mouth_height / mouth_width if mouth_width > 0 else 0) * corr

    # 3. Eye Closed Tracking (EAR < 0.18 means eyes closed)
    eye_closed = ear < ear_thresh
    if eye_closed:
        closed_frames += step
    else:
        closed_frames = 0

    # 4. Yawn Tracking
    yawning = mar > 0.38
    if yawning:
        mouth_open_frames += step
    else:
        mouth_open_frames = 0

    # 5. Head Pitch & Down Tilt Logic
    nose_tip = landmarks[1]
    chin = landmarks[152]
    forehead = landmarks[10]

    face_vertical = chin.y - forehead.y
    head_ratio = (chin.y - nose_tip.y) / face_vertical if face_vertical > 0 else 0.5

    if head_down_flag is None:
        is_head_down = head_ratio < 0.30 or nose_tip.y > 0.68      # camera straight in front
    else:
        is_head_down = bool(head_down_flag)                       # from 3D head pose (any camera angle)

    if is_head_down:
        head_down_frames += step
    else:
        head_down_frames = 0

    # 6. Gaze Tracking
    eye_x = landmarks[468].x if len(landmarks) > 468 else landmarks[1].x
    if is_head_down:
        gaze = "Down"
    elif eye_x < 0.40:
        gaze = "Right"
    elif eye_x > 0.60:
        gaze = "Left"
    else:
        gaze = "Center"

    # 7. Fatigue score and status. Limits are in "frames at 30 fps", i.e. real time:
    #    eyes closed   : 0.5 s = Warning, 1.0 s = Danger   (a normal blink is 0.1 - 0.4 s)
    #    yawning       : 1.0 s = Warning, 2.0 s = Danger   (a real yawn lasts several seconds)
    #    head nodded   : 1.0 s = Warning, 2.0 s = Danger   (a quick glance down is fine)
    eye_n = closed_frames / (30.0 * limit_scale)           # limit_scale: Low 1.35 / Medium 1.0 / High 0.7
    mouth_n = mouth_open_frames / (60.0 * limit_scale)
    head_n = head_down_frames / (60.0 * limit_scale)
    fatigue_score = min(1.0, max(eye_n, mouth_n, head_n))

    if fatigue_score >= 1.0:
        status = "Danger"
    elif fatigue_score >= 0.5:
        status = "Warning"
    else:
        status = "Normal"

    return status, fatigue_score, gaze, closed_frames, mouth_open_frames, head_down_frames, eye_closed, yawning
