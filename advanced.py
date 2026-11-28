# advanced.py
# Advanced driver-monitoring logic (no Streamlit needed, so it can be tested alone):
#   1. Personal calibration  (learns YOUR open-eye size and straight-ahead head position)
#   2. PERCLOS               (% of time the eyes are closed in the last 60 s)
#   3. Distraction detection (looking away from the road)
#   4. Trip log + safety score + HTML/CSV report
import csv
import html as _html
import io
import math
import time
from collections import Counter, deque

import cv2
import numpy as np

from fatigue import analyze_landmarks, eye_ear

RANK = {"Normal": 0, "Warning": 1, "Danger": 2}
LEVELS = ["Normal", "Warning", "Danger"]

YAW_LIMIT_DEG = 25        # head turned this many degrees away from the calibrated "road ahead" = looking away
PITCH_DOWN_DEG = 18       # head nodded down this many degrees below the calibrated pose = head down
GAZE_DEG = 15             # used only for the Left / Right / Center gaze label
AWAY_WARN = 60            # "frames at 30 fps" -> 2 seconds looking away
AWAY_DANGER = 120         # 4 seconds looking away
PERCLOS_WARN = 0.20       # 20 % of the last minute with eyes closed
PERCLOS_DANGER = 0.35     # 35 %

HAND_AT_MOUTH = 0.38      # hand this close to the mouth (in face heights) = eating / drinking
HAND_AT_EAR = 0.38        # hand this close to the ear / cheek = phone call
PHONE_WARN, PHONE_DANGER = 45, 90        # texting: 1.5 s / 3 s
CALL_WARN, CALL_DANGER = 60, 150         # phone call: 2 s / 5 s
EAT_WARN, EAT_DANGER = 60, 180           # eating or drinking: 2 s / 6 s

COACH_DRIVE_SECONDS = 2 * 3600   # suggest a break after 2 hours of driving
COACH_EVENTS = 3                 # ... or after this many alerts
COACH_WINDOW = 600               # ... within this many seconds (10 minutes)


# --------------------------------------------------------------------------- helpers
def compute_ear(lm):
    """Eye Aspect Ratio (nearer eye when the head is turned) - same as fatigue.py."""
    return eye_ear(lm)


# 3D face model (mm). x right, y down, z away from the camera - same frame as the camera.
_MODEL = np.array([(0, 0, 0), (0, 63.6, 12.5), (-43.3, -32.7, 26.0), (43.3, -32.7, 26.0),
                   (-28.9, 28.9, 24.1), (28.9, 28.9, 24.1)], dtype=np.float64)
_MODEL_IDX = (1, 152, 33, 263, 61, 291)    # nose tip, chin, eye corners, mouth corners


def _pose_pnp(lm, aspect):
    """Head pose from 6 face points -> (yaw, pitch, roll) in degrees, or None.
    yaw > 0: head turned to the driver's right.  pitch > 0: head nodded down.
    Works whatever the camera angle - the camera angle simply shows up as a constant offset,
    which calibration removes."""
    try:
        w, h = aspect * 480.0, 480.0
        pts = np.array([(lm[i].x * w, lm[i].y * h) for i in _MODEL_IDX], dtype=np.float64)
        cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
        ok, rvec, tvec = cv2.solvePnP(_MODEL, pts, cam, None, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tvec[2][0] <= 0:
            return None
        R, _ = cv2.Rodrigues(rvec)
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -R[1, 2]))))
        yaw = math.degrees(math.atan2(R[0, 2], R[2, 2]))
        roll = math.degrees(math.atan2(R[1, 0], R[1, 1]))
        return yaw, pitch, roll
    except Exception:
        return None


def _pose_3d(lm, aspect):
    """Head pose straight from MediaPipe's own 3D landmarks (needs no face-model assumption)."""
    try:
        w, h = aspect * 480.0, 480.0

        def P(i):
            return np.array([lm[i].x * w, lm[i].y * h, lm[i].z * w], dtype=np.float64)

        def unit(v):
            n = np.linalg.norm(v)
            return v / n if n > 1e-9 else None

        parts_x = [unit(P(454) - P(234)), unit(P(263) - P(33)), unit(P(291) - P(61))]
        parts_y = [unit(P(152) - P(10)), unit(0.5 * (P(13) + P(14)) - 0.5 * (P(33) + P(263)))]
        if any(v is None for v in parts_x + parts_y):
            return None
        xv = unit(sum(parts_x))
        yv = unit(sum(parts_y))
        zv = unit(np.cross(xv, yv))
        if zv is None:
            return None
        yv = unit(np.cross(zv, xv))
        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -zv[1]))))
        yaw = math.degrees(math.atan2(zv[0], zv[2]))
        roll = math.degrees(math.atan2(xv[1], yv[1]))
        return yaw, pitch, roll
    except Exception:
        return None


def estimate_head_pose(lm, aspect):
    """Head pose (yaw, pitch, roll) in degrees.  yaw > 0: head turned to the driver's right.
    pitch > 0: head nodded down.  The 3D-model fit is used (it stays accurate even when the
    landmark depth values are noisy); MediaPipe's own 3D landmarks are only a fallback."""
    return _pose_pnp(lm, aspect) or _pose_3d(lm, aspect)


def pose_corr(yaw_deg, pitch_deg):
    """Undo how head yaw / pitch squeeze the eye and mouth shapes in the image."""
    return (max(0.55, math.cos(math.radians(abs(yaw_deg))))
            / max(0.55, math.cos(math.radians(abs(pitch_deg)))))


def hand_flags(lm, hands, aspect):
    """Is a hand at the mouth (eating/drinking) or at the ear (phone call)?"""
    if not hands:
        return False, False

    def d(ax, ay, bx, by):
        return math.hypot((ax - bx) * aspect, ay - by)

    fw = d(lm[10].x, lm[10].y, lm[152].x, lm[152].y)         # face height
    if fw <= 1e-6:
        return False, False
    mx, my = (lm[13].x + lm[14].x) / 2, (lm[13].y + lm[14].y) / 2
    ears = [(lm[234].x, lm[234].y), (lm[454].x, lm[454].y)]
    at_mouth = at_ear = False
    for pts in hands:
        dm = min(d(x, y, mx, my) for x, y in pts) / fw
        de = min(d(x, y, ex, ey) for x, y in pts for ex, ey in ears) / fw
        if dm < HAND_AT_MOUTH and (de >= HAND_AT_EAR or dm <= de):
            at_mouth = True                      # nearer the mouth than the ear
        elif de < HAND_AT_EAR:
            at_ear = True
    return at_mouth, at_ear


def fmt_time(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


# --------------------------------------------------------------------------- calibration
class Calibration:
    DURATION = 5.0

    def __init__(self):
        self.active = False
        self.done = False
        self.failed = False
        self.message = ""
        self.t0 = 0.0
        self.ears, self.yaws, self.pitches = [], [], []
        self.ear_open = None
        self.ear_thresh = 0.18      # default until calibrated
        self.yaw0 = 0.0             # head pose while looking at the road (camera angle offset)
        self.pitch0 = 0.0

    def start(self, now):
        self.active, self.done, self.failed, self.message = True, False, False, ""
        self.t0 = now
        self.ears, self.yaws, self.pitches = [], [], []

    def progress(self, now):
        return min(1.0, (now - self.t0) / self.DURATION) if self.active else 0.0

    def feed(self, ear, yaw, pitch, now):
        if self.active:
            self.ears.append(ear)
            self.yaws.append(yaw)
            self.pitches.append(pitch)
            if now - self.t0 >= self.DURATION:
                self._finish()

    def check_timeout(self, now):
        if self.active and now - self.t0 >= self.DURATION:
            self._finish()

    def _finish(self):
        self.active = False
        n = len(self.ears)
        if n < 15:
            self.failed, self.message = True, "Face not seen long enough. Try again facing the camera."
            return
        ears = sorted(self.ears)
        ear_open = ears[int(0.7 * (n - 1))]     # ignores blinks
        if ear_open < 0.12:
            self.failed, self.message = True, "Eyes looked closed. Keep them open and try again."
            return
        self.ear_open = ear_open
        self.ear_thresh = min(0.25, max(0.10, 0.65 * ear_open))
        yaws, pitches = sorted(self.yaws), sorted(self.pitches)
        self.yaw0 = yaws[len(yaws) // 2]
        self.pitch0 = pitches[len(pitches) // 2]
        self.done = True
        self.message = (f"Calibrated. Open-eye level {ear_open:.2f}, closed-eye limit {self.ear_thresh:.2f}, "
                        f"camera angle {self.yaw0:+.0f} / {self.pitch0:+.0f} deg.")


# --------------------------------------------------------------------------- PERCLOS
class PerclosTracker:
    """PERCLOS = share of time the eyes are closed during the last minute."""

    def __init__(self, window=60.0, min_span=15.0):
        self.window, self.min_span = window, min_span
        self.q = deque()

    def add(self, now, closed):
        self.q.append((now, bool(closed)))
        while self.q and now - self.q[0][0] > self.window:
            self.q.popleft()

    def value(self):
        if len(self.q) < 5 or self.q[-1][0] - self.q[0][0] < self.min_span:
            return 0.0
        return sum(1 for _, c in self.q if c) / len(self.q)


# --------------------------------------------------------------------------- trip log
class TripLog:
    def __init__(self):
        self.start = None          # set at the first reading
        self.samples = []          # one per second
        self.events = []           # finished alert periods
        self.cur = None            # alert period in progress
        self._last_bad = 0.0
        self._last_sample = 0.0
        self.blinks = 0
        self.yawns = 0

    def tick(self, now, fatigue, perclos, status, reason, blinks, yawns, attention=100.0):
        if self.start is None:
            self.start = now
        self.blinks, self.yawns = blinks, yawns
        # alert periods (gaps shorter than 2 s are merged)
        if status != "Normal":
            self._last_bad = now
            if self.cur is None:
                self.cur = {"start": now - self.start, "end": now - self.start,
                            "level": status, "reason": reason}
            else:
                self.cur["end"] = now - self.start
                if status == "Danger" and self.cur["level"] != "Danger":
                    self.cur["level"], self.cur["reason"] = "Danger", reason
        elif self.cur is not None and now - self._last_bad > 2.0:
            self.events.append(self.cur)
            self.cur = None
        # one sample per second for the charts
        if now - self._last_sample >= 1.0:
            self._last_sample = now
            self.samples.append({"t": round(now - self.start, 1), "fatigue": round(fatigue, 3),
                                 "perclos": round(perclos, 3), "attention": round(attention, 1),
                                 "status": status, "reason": reason})

    def all_events(self):
        return list(self.events) + ([dict(self.cur)] if self.cur else [])

    def summary(self):
        dur = self.samples[-1]["t"] if self.samples else 0.0
        events = self.all_events()
        unatt = sum(max(1.0, e["end"] - e["start"]) for e in events)
        unatt = min(unatt, dur) if dur else 0.0
        pct = (unatt / dur * 100) if dur else 0.0
        warn = sum(1 for e in events if e["level"] == "Warning")
        danger = sum(1 for e in events if e["level"] == "Danger")
        reasons = Counter(s["reason"] for s in self.samples if s["status"] != "Normal" and s["reason"])
        fat = [s["fatigue"] for s in self.samples] or [0.0]
        per = [s["perclos"] for s in self.samples] or [0.0]

        penalty = pct * 0.6 + min(40.0, danger * 5.0 + warn * 1.5)
        score = int(round(max(0.0, min(100.0, 100.0 - penalty))))
        grade = "A" if score >= 90 else "B" if score >= 75 else "C" if score >= 60 else "D" if score >= 40 else "F"
        return {
            "duration": dur, "unattentive_s": unatt, "unattentive_pct": pct,
            "warnings": warn, "dangers": danger, "events": events,
            "reasons": dict(reasons), "avg_fatigue": sum(fat) / len(fat),
            "max_fatigue": max(fat), "max_perclos": max(per),
            "blinks": self.blinks, "yawns": self.yawns,
            "away_s": reasons.get("Looking away", 0),
            "phone_s": reasons.get("Using phone", 0) + reasons.get("Phone call", 0),
            "eating_s": reasons.get("Eating or drinking", 0), "score": score, "grade": grade,
        }


# --------------------------------------------------------------------------- camera position check
def _lin(x, x0, x1, y0, y1):
    """Straight-line mapping of x from [x0, x1] to [y0, y1], clamped."""
    if x1 == x0:
        return y1
    t = max(0.0, min(1.0, (x - x0) / (x1 - x0)))
    return y0 + t * (y1 - y0)


def face_stats(img, lm):
    """(brightness, contrast, sharpness) of the face region, or None."""
    try:
        h, w = img.shape[:2]
        xs = [lm[i].x for i in (10, 152, 234, 454, 1)]
        ys = [lm[i].y for i in (10, 152, 234, 454, 1)]
        x0, x1 = int(max(0, min(xs)) * w), int(min(1, max(xs)) * w)
        y0, y1 = int(max(0, min(ys)) * h), int(min(1, max(ys)) * h)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        g = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (96, 96))
        return float(g.mean()), float(g.std()), float(cv2.Laplacian(small, cv2.CV_64F).var())
    except Exception:
        return None


class CameraCheck:
    """Rates how well the camera is placed (0-100) and says what to fix."""

    WEIGHTS = {"angle": 0.35, "distance": 0.20, "center": 0.15, "light": 0.20, "focus": 0.10}

    def __init__(self):
        self.hist = deque(maxlen=24)          # about 3 seconds of readings
        self.no_face_since = None
        self.score, self.verdict, self.tips, self.parts = 0, "NO FACE", [], {}
        self.facts = {}

    def update(self, lm, stats, now, yaw_ref, pitch_ref):
        if lm is None:
            if self.no_face_since is None:
                self.no_face_since = now
            if now - self.no_face_since > 1.0:
                self.score, self.verdict, self.parts = 0, "NO FACE", {}
                self.tips = ["Face not found. Point the camera at your face, about 40 to 60 cm away."]
            return
        self.no_face_since = None

        ang = math.hypot(yaw_ref, 1.3 * pitch_ref)
        if ang <= 15:
            angle = 100.0
        elif ang <= 30:
            angle = _lin(ang, 15, 30, 100, 70)
        elif ang <= 45:
            angle = _lin(ang, 30, 45, 70, 30)
        else:
            angle = _lin(ang, 45, 60, 30, 0)

        fh = abs(lm[152].y - lm[10].y)                      # face height as a share of the picture
        if fh < 0.33:
            dist = _lin(fh, 0.18, 0.33, 0, 100)
        elif fh <= 0.62:
            dist = 100.0
        else:
            dist = _lin(fh, 0.62, 0.85, 100, 0)

        pts = [(lm[i].x, lm[i].y) for i in (10, 152, 234, 454, 1)]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        off = max(abs(cx - 0.5), abs(cy - 0.5))
        center = 100.0 if off <= 0.12 else _lin(off, 0.12, 0.30, 100, 0)
        if min(min(xs), 1 - max(xs), min(ys), 1 - max(ys)) < 0.03:
            center = min(center, 40.0)

        light, focus, bright = 100.0, 100.0, None
        if stats:
            bright, contrast, sharp = stats
            if 80 <= bright <= 190:
                light = 100.0
            elif bright < 80:
                light = _lin(bright, 25, 80, 0, 100)
            else:
                light = _lin(bright, 190, 235, 100, 0)
            if contrast < 20:
                light = min(light, 60.0)
            focus = _lin(sharp, 8, 40, 0, 100)

        self.facts = {"yaw": yaw_ref, "pitch": pitch_ref, "fh": fh, "cx": cx, "cy": cy, "bright": bright}
        self.hist.append({"angle": angle, "distance": dist, "center": center, "light": light, "focus": focus})

        med = {k: sorted(h[k] for h in self.hist)[len(self.hist) // 2] for k in self.WEIGHTS}
        self.parts = med
        weighted = sum(med[k] * w for k, w in self.WEIGHTS.items())
        worst = min(med[k] for k in ("angle", "distance", "center", "light"))
        self.score = int(round(min(weighted, worst + 30)))      # one bad part cannot hide behind good ones
        self.verdict = ("BEST POSITION" if self.score >= 95 else "GOOD" if self.score >= 75
                        else "ADJUST CAMERA" if self.score >= 45 else "POOR POSITION")
        self.tips = self._tips(med)

    def _tips(self, med):
        f, tips = self.facts, []
        if med["angle"] < 75:
            yaw, pitch = f["yaw"], f["pitch"]
            if abs(yaw) >= abs(pitch):
                tips.append(f"Camera sees you from about {abs(yaw):.0f} degrees to the side. Turn it toward your face.")
            elif pitch < 0:
                tips.append(f"Camera is about {abs(pitch):.0f} degrees above your eye level. Lower it or tilt it down toward you.")
            else:
                tips.append(f"Camera is about {abs(pitch):.0f} degrees below your face. Raise it a little.")
        if med["distance"] < 75:
            tips.append("Face is too small. Move the camera closer (about 40 to 60 cm)." if f["fh"] < 0.33
                        else "Face is too big. Move the camera back a little.")
        if med["center"] < 75:
            where = ("left" if f["cx"] < 0.5 else "right") if abs(f["cx"] - 0.5) >= abs(f["cy"] - 0.5) \
                else ("top" if f["cy"] < 0.5 else "bottom")
            tips.append(f"Face is near the {where} of the picture. Point the camera at your face.")
        if med["light"] < 75 and f["bright"] is not None:
            tips.append("Face is too dark. Add light on your face." if f["bright"] < 80
                        else "Too bright or glare on your face. Avoid direct light and reflections.")
        if med["focus"] < 50:
            tips.append("Picture looks blurry. Hold the phone steady and clean the lens.")
        return tips[:3]


# --------------------------------------------------------------------------- the monitor
class DriverMonitor:
    """Feed it face landmarks (or None) many times per second; it keeps all the state."""

    def __init__(self):
        self.calib = Calibration()
        self.perclos = PerclosTracker()
        self.trip = TripLog()
        self.cam = CameraCheck()
        self.status, self.reason, self.fatigue, self.gaze = "Normal", "", 0.0, "Center"
        self.perclos_pct = 0.0
        self.attention = 100.0
        self.limit_scale = 1.0          # alert sensitivity: Low 1.35 / Medium 1.0 / High 0.7
        self.pose = None
        self.yaw_rel = self.pitch_rel = 0.0
        self.ear_now = 0.0
        self.ear_hist = deque(maxlen=3)
        self.auto_tries = 0
        self.reset_counters()

    def reset_counters(self):
        self.blinks = self.yawns = 0
        self.closed = self.mouth = self.head_down = self.away = 0.0
        self.was_closed = self.was_yawn = False
        self.bad_since = self.ok_since = None
        self.bad_seconds = 0.0
        self.blink_times = deque()
        self.hand_mouth = self.hand_ear = self.hand_phone = 0.0

    def reset(self):
        self.reset_counters()
        self.perclos = PerclosTracker()
        self.trip = TripLog()

    def update(self, lm, now, step, hands=None, aspect=4 / 3, stats=None):
        c = self.calib
        ls = self.limit_scale
        c.check_timeout(now)
        cands = []                 # (rank, reason)
        fatigue, gaze = 0.0, "Center"

        if lm is not None:
            # --- 3D head pose (smoothed). Camera can be mounted at any angle.
            raw = estimate_head_pose(lm, aspect)
            if raw is None:
                self.pose = None
            else:
                self.pose = raw if self.pose is None else tuple(0.6 * n + 0.4 * o for n, o in zip(raw, self.pose))
            yaw_abs, pitch_abs = (self.pose[0], self.pose[1]) if self.pose else (0.0, 0.0)

            # --- automatic calibration the first time a face is seen
            if not (c.active or c.done) and self.auto_tries < 3:
                self.auto_tries += 1
                c.start(now)
            # eye openness, corrected for the head angle and median-filtered over 3 readings
            # (a single jittery reading can no longer look like a closed eye)
            self.ear_hist.append(compute_ear(lm) * pose_corr(yaw_abs, pitch_abs))
            self.ear_now = sorted(self.ear_hist)[len(self.ear_hist) // 2]
            c.feed(self.ear_now, yaw_abs, pitch_abs, now)

            # --- camera position check (uses the calibrated camera angle once known)
            ref = (c.yaw0, c.pitch0) if c.done else (yaw_abs, pitch_abs)
            self.cam.update(lm, stats, now, ref[0], ref[1])

            # --- angles relative to "looking at the road" (removes the camera mounting angle)
            self.yaw_rel, self.pitch_rel = yaw_abs - c.yaw0, pitch_abs - c.pitch0
            head_down_flag = (self.pitch_rel > PITCH_DOWN_DEG) if self.pose else None

            (status, fatigue, gaze, self.closed, self.mouth, self.head_down,
             eye_closed, yawning) = analyze_landmarks(
                lm, self.closed, self.mouth, self.head_down, step, c.ear_thresh,
                yaw_abs, pitch_abs, head_down_flag, self.ear_now, ls)
            if abs(yaw_abs) > 60:                      # nearly side-on: mouth shape is not reliable
                yawning, self.mouth = False, 0.0
            if self.pose:
                if head_down_flag:
                    gaze = "Down"
                elif self.yaw_rel > GAZE_DEG:
                    gaze = "Right"
                elif self.yaw_rel < -GAZE_DEG:
                    gaze = "Left"
                else:
                    gaze = "Center"

            if self.was_closed and not eye_closed:
                self.blinks += 1
                self.blink_times.append(now)
            self.was_closed = eye_closed
            if self.was_yawn and not yawning:
                self.yawns += 1
            self.was_yawn = yawning
            self.perclos.add(now, eye_closed)

            # hands: phone call (hand at ear), eating/drinking (hand at mouth), texting (head down + hand visible)
            at_mouth, at_ear = hand_flags(lm, hands, aspect)
            texting = bool(hands) and self.head_down > 0
            self.hand_mouth = self.hand_mouth + step if at_mouth else 0.0
            self.hand_ear = self.hand_ear + step if at_ear else 0.0
            self.hand_phone = self.hand_phone + step if texting else 0.0

            if status != "Normal":
                scores = {"Eyes closed": self.closed / (30.0 * ls), "Yawning": self.mouth / (60.0 * ls),
                          "Head down": self.head_down / (60.0 * ls)}
                r = max(scores, key=scores.get)
                cands.append((RANK[status], r if scores[r] >= 0.5 else "Drowsy"))

            if self.hand_phone > PHONE_WARN * ls:           # "Head down" is really phone use here
                cands = [c for c in cands if c[1] != "Head down"]
            if self.hand_phone > PHONE_DANGER * ls:
                cands.append((2, "Using phone"))
            elif self.hand_phone > PHONE_WARN * ls:
                cands.append((1, "Using phone"))
            if self.hand_ear > CALL_DANGER * ls:
                cands.append((2, "Phone call"))
            elif self.hand_ear > CALL_WARN * ls:
                cands.append((1, "Phone call"))
            if self.hand_mouth > EAT_DANGER * ls:
                cands.append((2, "Eating or drinking"))
            elif self.hand_mouth > EAT_WARN * ls:
                cands.append((1, "Eating or drinking"))

            # distraction: head turned away from straight ahead
            turned = bool(self.pose) and abs(self.yaw_rel) > YAW_LIMIT_DEG
            if turned and self.head_down == 0:
                self.away += step
            else:
                self.away = 0.0
        else:
            # face not visible (turned far away, or dropped out of view)
            self.cam.update(None, None, now, 0.0, 0.0)
            self.head_down += step
            self.away = 0.0
            self.hand_mouth = self.hand_ear = self.hand_phone = 0.0
            gaze = "Not visible"
            if self.head_down > 90:
                cands.append((2, "Face not visible"))
                fatigue = min(1.0, 0.4 + self.head_down * 0.01)
            elif self.head_down > 45:
                cands.append((1, "Face not visible"))

        if self.away > AWAY_DANGER * ls:
            cands.append((2, "Looking away"))
        elif self.away > AWAY_WARN * ls:
            cands.append((1, "Looking away"))

        p = self.perclos.value()
        self.perclos_pct = p * 100
        if p >= PERCLOS_DANGER:
            cands.append((2, "Drowsy (PERCLOS)"))
        elif p >= PERCLOS_WARN:
            cands.append((1, "Drowsy (PERCLOS)"))
        fatigue = max(fatigue, min(1.0, p / 0.4))

        if c.active:               # no alerts while calibrating
            status, reason = "Normal", "Calibrating"
        elif cands:
            rank, reason = max(cands, key=lambda x: x[0])
            status = LEVELS[rank]
        else:
            status, reason = "Normal", ""

        self.status, self.reason, self.fatigue, self.gaze = status, reason, fatigue, gaze

        # how long has the driver been CONTINUOUSLY inattentive? (up to 3 s of normal is forgiven)
        if status != "Normal":
            self.ok_since = None
            if self.bad_since is None:
                self.bad_since = now
        else:
            if self.ok_since is None:
                self.ok_since = now
            if self.bad_since is not None and now - self.ok_since > 3.0:
                self.bad_since = None
        self.bad_seconds = (now - self.bad_since) if self.bad_since else 0.0

        # live attention score (0-100): smooth, so the gauge does not jump around
        perclos_risk = max(0.0, (p - 0.08) / (PERCLOS_DANGER - 0.08))   # normal blinking (<8 %) costs nothing
        risk = max(min(fatigue, 1.0), min(1.0, perclos_risk), min(1.0, self.away / AWAY_DANGER))
        if status == "Danger":
            risk = max(risk, 0.85)
        elif status == "Warning":
            risk = max(risk, 0.5)
        self.attention += 0.25 * (100.0 * (1.0 - risk) - self.attention)

        self.trip.tick(now, fatigue, p, status, reason, self.blinks, self.yawns, self.attention)

    def blink_rate(self, now):
        """Blinks per minute over the last minute (None until enough data)."""
        while self.blink_times and now - self.blink_times[0] > 60:
            self.blink_times.popleft()
        if self.trip.start is None or now - self.trip.start < 20:
            return None
        return len(self.blink_times) * 60.0 / min(now - self.trip.start, 60.0)

    def coach(self, now):
        """Smart co-pilot advice -> (level, text); level is 'ok', 'tip' or 'break'."""
        if self.trip.start is None:
            return "ok", "Co-pilot online. Drive safe."
        elapsed = now - self.trip.start
        recent = [e for e in self.trip.all_events() if elapsed - e["end"] <= COACH_WINDOW]
        if len(recent) >= COACH_EVENTS:
            return "break", (f"{len(recent)} alerts in the last {COACH_WINDOW // 60} minutes. "
                             "Please take a break at the next safe place.")
        if elapsed >= COACH_DRIVE_SECONDS:
            return "break", "You have been driving for over two hours. Please take a rest break."
        if self.away > 450:      # about 15 s looking away: maybe the phone moved
            return "tip", "Looking away for a long time. If the phone was bumped, tap Calibrate."
        if self.perclos_pct >= 12:
            return "tip", "Your eyes are closing more often. Open a window or sip some water."
        return "ok", f"All good. Driving time {fmt_time(elapsed)}."


# --------------------------------------------------------------------------- reports
def samples_csv(trip):
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["seconds", "fatigue", "perclos", "attention", "status", "reason"])
    for s in trip.samples:
        w.writerow([s["t"], s["fatigue"], s["perclos"], s.get("attention", ""), s["status"], s["reason"]])
    return buf.getvalue()


def _svg_chart(trip, width=640, height=220):
    samples = trip.samples
    if len(samples) < 2:
        return ""
    pad_l, pad_r, pad_t, pad_b = 36, 10, 10, 26
    w, h = width - pad_l - pad_r, height - pad_t - pad_b
    tmax = max(samples[-1]["t"], 1.0)

    def x(t):
        return pad_l + t / tmax * w

    def y(v):
        return pad_t + (1 - max(0.0, min(1.0, v))) * h

    step = max(1, len(samples) // 300)
    pts = samples[::step]
    fat = " ".join(f"{x(s['t']):.1f},{y(s['fatigue']):.1f}" for s in pts)
    per = " ".join(f"{x(s['t']):.1f},{y(s['perclos']):.1f}" for s in pts)

    bands = ""
    for e in trip.all_events():
        color = "#ef4444" if e["level"] == "Danger" else "#f59e0b"
        x1, x2 = x(e["start"]), max(x(e["end"]), x(e["start"]) + 2)
        bands += f'<rect x="{x1:.1f}" y="{pad_t}" width="{x2 - x1:.1f}" height="{h}" fill="{color}" opacity="0.18"/>'

    grid = ""
    for v in (0, 0.5, 1.0):
        grid += (f'<line x1="{pad_l}" x2="{width - pad_r}" y1="{y(v):.1f}" y2="{y(v):.1f}" stroke="#d1d5db" stroke-width="1"/>'
                 f'<text x="{pad_l - 6}" y="{y(v) + 4:.1f}" font-size="10" text-anchor="end" fill="#6b7280">{v:.1f}</text>')
    xl = "".join(
        f'<text x="{x(t):.1f}" y="{height - 8}" font-size="10" text-anchor="middle" fill="#6b7280">{fmt_time(t)}</text>'
        for t in (0, tmax / 2, tmax))
    return (f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg">'
            f'{grid}{bands}'
            f'<polyline points="{fat}" fill="none" stroke="#2563eb" stroke-width="2"/>'
            f'<polyline points="{per}" fill="none" stroke="#9333ea" stroke-width="2" stroke-dasharray="5 3"/>'
            f'{xl}</svg>')


def build_report_html(trip, driver_name="Driver"):
    s = trip.summary()
    esc = _html.escape
    started = time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(trip.start or time.time()))
    rows = "".join(
        f"<tr><td>{fmt_time(e['start'])}</td><td>{max(1, int(e['end'] - e['start']))} s</td>"
        f"<td class='{e['level'].lower()}'>{e['level']}</td><td>{esc(e['reason'] or '-')}</td></tr>"
        for e in s["events"]) or "<tr><td colspan='4'>No alerts during this trip.</td></tr>"
    reasons = "".join(f"<li>{esc(k)}: {v} s</li>" for k, v in
                      sorted(s["reasons"].items(), key=lambda kv: -kv[1])) or "<li>None</li>"
    cards = [
        ("Safety score", f"{s['score']}/100 ({s['grade']})"),
        ("Trip time", fmt_time(s["duration"])),
        ("Unattentive", f"{s['unattentive_pct']:.0f}%"),
        ("Warnings / Dangers", f"{s['warnings']} / {s['dangers']}"),
        ("Max fatigue", f"{s['max_fatigue']:.2f}"),
        ("Max PERCLOS", f"{s['max_perclos'] * 100:.0f}%"),
        ("Blinks / Yawns", f"{s['blinks']} / {s['yawns']}"),
        ("Looking away", f"{int(s['away_s'])} s"),
        ("Phone use", f"{int(s['phone_s'])} s"),
        ("Eating / drinking", f"{int(s['eating_s'])} s"),
    ]
    cards_html = "".join(f"<div class='card'><div class='l'>{k}</div><div class='v'>{v}</div></div>"
                         for k, v in cards)
    return f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Driver trip report</title>
<style>
body{{font-family:Arial,Helvetica,sans-serif;margin:0;padding:16px;background:#fff;color:#111827;max-width:760px;margin:auto}}
h1{{font-size:22px;margin:0 0 4px}} h2{{font-size:16px;margin:22px 0 8px}} .sub{{color:#6b7280;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin-top:14px}}
.card{{border:1px solid #e5e7eb;border-radius:10px;padding:10px}} .l{{font-size:12px;color:#6b7280}} .v{{font-size:20px;font-weight:700}}
table{{width:100%;border-collapse:collapse;font-size:14px}} td,th{{border-bottom:1px solid #e5e7eb;padding:6px;text-align:left}}
.danger{{color:#dc2626;font-weight:700}} .warning{{color:#d97706;font-weight:700}}
.legend span{{margin-right:14px;font-size:12px}} .note{{font-size:12px;color:#6b7280;margin-top:20px}}
</style></head><body>
<h1>AI Driver Monitoring - Trip Report</h1>
<div class="sub">{esc(driver_name)} &middot; started {started}</div>
<div class="grid">{cards_html}</div>
<h2>Fatigue and PERCLOS over time</h2>
<div class="legend"><span style="color:#2563eb">&#9644; Fatigue index</span>
<span style="color:#9333ea">&#9644; PERCLOS</span><span style="color:#d97706">&#9608; Alert period</span></div>
{_svg_chart(trip)}
<h2>Alerts</h2>
<table><tr><th>At</th><th>Length</th><th>Level</th><th>Reason</th></tr>{rows}</table>
<h2>Time by reason</h2><ul>{reasons}</ul>
<p class="note">Safety score = 100 minus penalties for the share of the trip spent unattentive and for each
warning/danger alert. PERCLOS is the percentage of the last minute with the eyes closed. This report is
produced by a student project and is not a certified safety device.</p>
</body></html>"""
