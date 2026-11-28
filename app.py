# app.py - AI Driver Monitoring System (main file)
import hmac
import json
import math
import threading
import time
from datetime import datetime

import cv2
import requests

import av
import streamlit.components.v1 as components
import streamlit as st
from streamlit_webrtc import VideoProcessorBase, WebRtcMode, webrtc_streamer

import ui
from advanced import DriverMonitor, build_report_html, face_stats, fmt_time, samples_csv
from detector import extract_hands, initialize_face_mesh, initialize_hands, process_frame
from driver_utils import draw_overlay

st.set_page_config(
    page_title="AI Driver Monitoring System",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="collapsed",
)

def _pin_gate():
    """If a secret APP_PIN is set, nobody can use the app (or trigger Telegram alerts) without it."""
    try:
        pin = st.secrets.get("APP_PIN")
    except Exception:
        pin = None
    if not pin or st.session_state.get("pin_ok"):
        return
    st.markdown("### 🔒 AI Driver Monitor")
    entered = st.text_input("Enter PIN", type="password")
    if entered:
        if hmac.compare_digest(str(entered), str(pin)):
            st.session_state["pin_ok"] = True
            st.rerun()
        st.error("Wrong PIN")
    st.stop()


_pin_gate()

try:                                   # optional: phone location for owner alerts
    from streamlit_js_eval import get_geolocation
    HAS_GEO = True
except Exception:
    HAS_GEO = False

def local_time_str():
    """Time in the phone's own time zone when Streamlit can tell it, otherwise UTC."""
    try:
        tz = st.context.timezone
        if tz:
            from zoneinfo import ZoneInfo
            return datetime.now(ZoneInfo(tz)).strftime("%Y-%m-%d %H:%M:%S") + f" ({tz})"
    except Exception:
        pass
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime()) + " UTC"


def ice_servers():
    """Servers that help the phone and the server find each other. On mobile data a TURN relay is
    often needed: add TURN_URL, TURN_USERNAME and TURN_CREDENTIAL to the Secrets to use one."""
    servers = [{"urls": ["stun:stun.l.google.com:19302", "stun:stun1.l.google.com:19302",
                         "stun:stun.cloudflare.com:3478"]}]
    try:
        url, user, cred = st.secrets["TURN_URL"], st.secrets["TURN_USERNAME"], st.secrets["TURN_CREDENTIAL"]
        servers.append({"urls": [str(url)], "username": str(user), "credential": str(cred)})
    except Exception:
        pass
    return servers


def _tg_config():
    """Read Telegram settings from Streamlit Secrets (never store them in GitHub)."""
    try:
        return st.secrets["TELEGRAM_BOT_TOKEN"], str(st.secrets["TELEGRAM_CHAT_ID"])
    except Exception:
        return None, None


def send_telegram(text, jpg=None):
    """Send a message (and optional photo) to the owner. Returns (ok, info)."""
    token, chat_id = _tg_config()
    if not token or not chat_id:
        return False, "Telegram is not set up yet (add TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID in Secrets)."
    base = f"https://api.telegram.org/bot{token}"
    try:
        if jpg is not None:
            r = requests.post(f"{base}/sendPhoto", data={"chat_id": chat_id, "caption": text},
                              files={"photo": ("driver.jpg", jpg, "image/jpeg")}, timeout=6)
        else:
            r = requests.post(f"{base}/sendMessage", data={"chat_id": chat_id, "text": text}, timeout=6)
        data = r.json()
        if data.get("ok"):
            return True, "Sent"
        return False, data.get("description", "Telegram refused the message")
    except Exception as e:
        return False, f"Could not reach Telegram ({type(e).__name__})"


def send_telegram_location(lat, lon):
    """Send a map pin the owner can tap to open in Maps."""
    token, chat_id = _tg_config()
    if not token or not chat_id:
        return
    try:
        requests.post(f"https://api.telegram.org/bot{token}/sendLocation",
                      data={"chat_id": chat_id, "latitude": lat, "longitude": lon}, timeout=10)
    except Exception:
        pass


class DriverProcessor(VideoProcessorBase):
    """Keeps the video smooth: recv() only stores the newest frame and returns at once.
    A background worker thread does the heavy face / hand analysis (about 8 times a second)
    on the newest frame only, so slow analysis can never make the video lag."""

    ANALYSIS_HZ = 8

    def __init__(self):
        self.face_mesh = initialize_face_mesh()
        self.hands = initialize_hands()
        self.monitor = DriverMonitor()
        self.last_img = None
        self.fps = 0.0
        self.proc_ms = 0.0
        self.debug = False
        self._dbg_pts = []
        self._prev = time.time()
        self._hands_pts = []
        self._tick = 0
        self._last_proc = 0.0
        self._latest = None
        self._last_frame_t = time.time()
        self._lock = threading.Lock()
        self._worker = None
        self._start_worker()

    def _start_worker(self):
        if self.face_mesh is None:                       # models were released after a pause
            self.face_mesh = initialize_face_mesh()
            self.hands = initialize_hands()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        self._worker.start()

    def _release(self):
        """Free the MediaPipe models (memory) when the camera has stopped."""
        for model in (self.face_mesh, self.hands):
            try:
                if model is not None:
                    model.close()
            except Exception:
                pass
        self.face_mesh = None
        self.hands = None

    def _loop(self):
        period = 1.0 / self.ANALYSIS_HZ
        while time.time() - self._last_frame_t < 5.0:      # stops by itself when the camera stops
            t0 = time.time()
            with self._lock:
                img, self._latest = self._latest, None
            if img is None:
                time.sleep(0.02)
                continue
            try:
                self._analyze(img, t0)
            except Exception:
                pass
            self.proc_ms = 0.8 * self.proc_ms + 0.2 * (time.time() - t0) * 1000
            time.sleep(max(0.0, period - (time.time() - t0)))
        self._release()

    def _analyze(self, img, now):
        dt = (now - self._last_proc) if self._last_proc else 1.0 / self.ANALYSIS_HZ
        self._last_proc = now
        step = min(dt * 30.0, 6.0)                       # "frames at 30 fps" that passed
        _, results = process_frame(img, self.face_mesh)
        lm = None
        if results and results.multi_face_landmarks:
            lm = results.multi_face_landmarks[0].landmark
        self._dbg_pts = [(lm[i].x, lm[i].y) for i in (1, 152, 10, 33, 263, 61, 291, 234, 454)] if lm is not None else []
        self._tick += 1
        if self._tick % 3 == 0:                          # hands are checked about 3 times per second
            self._hands_pts = extract_hands(img, self.hands)
        h, w = img.shape[:2]
        stats = face_stats(img, lm) if lm is not None else None
        self.monitor.update(lm, now, step, self._hands_pts, w / h, stats)

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        img = frame.to_ndarray(format="bgr24")
        now = time.time()
        self._last_frame_t = now
        inst = 1 / (now - self._prev) if now > self._prev else 0
        self.fps = 0.8 * self.fps + 0.2 * inst
        self._prev = now

        with self._lock:
            self._latest = img.copy()                    # newest frame for the worker (older ones are dropped)
        if self._worker is None or not self._worker.is_alive():
            self._start_worker()

        m = self.monitor
        img = draw_overlay(img, ui.overlay_color_bgr(m), self.fps if self.debug else None)
        if m.calib.active:
            cv2.putText(img, "CALIBRATING - look at the road", (8, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
        if self.debug:
            h, w = img.shape[:2]
            for x, y in self._dbg_pts:
                cv2.circle(img, (int(x * w), int(y * h)), 2, (0, 255, 255), -1)
            ya, pa = (m.pose[0], m.pose[1]) if m.pose else (0.0, 0.0)
            lines = [f"face {'YES' if self._dbg_pts else 'NO'}  pose {'ok' if m.pose else 'none'}  calib {'yes' if m.calib.done else 'no'}",
                     f"yaw {ya:+.0f} (rel {m.yaw_rel:+.0f})  pitch {pa:+.0f} (rel {m.pitch_rel:+.0f})",
                     f"eye {m.ear_now:.2f} / limit {m.calib.ear_thresh:.2f}   {m.status} {m.reason}"]
            for k, text in enumerate(lines):
                cv2.putText(img, text, (6, h - 38 + k * 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 0), 1)
        self.last_img = img
        return av.VideoFrame.from_ndarray(img, format="bgr24")


VOICE = {
    ("Danger", "Eyes closed"): "Danger! Your eyes are closed. Wake up!",
    ("Danger", "Yawning"): "Danger! You are very sleepy. Please take a break.",
    ("Danger", "Head down"): "Danger! Keep your head up and look at the road!",
    ("Danger", "Face not visible"): "Danger! I cannot see your face. Look at the road!",
    ("Warning", "Eyes closed"): "Warning. Keep your eyes open.",
    ("Warning", "Yawning"): "Warning. You seem tired.",
    ("Warning", "Head down"): "Warning. Please look up.",
    ("Warning", "Looking away"): "Warning. Eyes on the road.",
    ("Danger", "Looking away"): "Danger! Look at the road!",
    ("Warning", "Using phone"): "Warning. Please put your phone down.",
    ("Danger", "Using phone"): "Danger! Stop using your phone now!",
    ("Warning", "Phone call"): "Warning. Please end the call or use hands free.",
    ("Danger", "Phone call"): "Danger! Put the phone down and focus on driving!",
    ("Warning", "Eating or drinking"): "Warning. Please keep your hands on the wheel.",
    ("Danger", "Eating or drinking"): "Danger! Stop eating and keep both hands on the wheel!",
}

ALERT_JS = """<script>/*__NONCE__*/
// 1) beep
if (__BEEP__) { try {
  const C = window.AudioContext || window.webkitAudioContext;
  const ctx = new C(); ctx.resume();
  for (let i = 0; i < __BEEPS__; i++) {
    const o = ctx.createOscillator(), g = ctx.createGain();
    o.type = 'square'; o.frequency.value = __FREQ__; g.gain.value = 0.5;
    o.connect(g); g.connect(ctx.destination);
    const t = ctx.currentTime + i * 0.35; o.start(t); o.stop(t + 0.25);
  }
} catch (e) {} }
// 2) full-screen flash
if (__FLASH__) { try {
  const d = window.parent.document;
  if (!d.getElementById('dms-style')) {
    const st = d.createElement('style'); st.id = 'dms-style';
    st.textContent = '@keyframes dmsflash{0%{opacity:0}12%{opacity:.8}30%{opacity:.15}50%{opacity:.75}100%{opacity:0}}';
    d.head.appendChild(st);
  }
  const old = d.getElementById('dms-flash'); if (old) old.remove();
  const el = d.createElement('div'); el.id = 'dms-flash';
  el.style.cssText = 'position:fixed;inset:0;z-index:2147483647;pointer-events:none;opacity:0;background:__COLOR__;animation:dmsflash 1.3s ease-out forwards;';
  d.body.appendChild(el);
} catch (e) {} }
// 3) voice warning (uses the main page's speech engine so it survives iframe refresh)
if (__VOICE__) { try {
  const W = window.parent, S = W.speechSynthesis, now = Date.now();
  // speak if idle, or if the engine looks stuck (more than 5 s since last start)
  if (S && (!S.speaking || now - (W.__dmsVoiceAt || 0) > 5000)) {
    S.cancel(); S.resume();
    const u = new W.SpeechSynthesisUtterance(__TEXT__);
    u.rate = 1.0; u.volume = 1; u.lang = 'en-US';
    W.__dmsU = u; W.__dmsVoiceAt = now;      // keep a reference so it is not garbage-collected
    W.setTimeout(function () { S.speak(u); }, 120);
  }
} catch (e) {} }
// 4) vibration
if (__VIBRATE__) { try { navigator.vibrate(__VIB__); } catch (e) {} }
</script>"""


def fire_alert(box, status, reason, beep=True, voice=True, flash=True, vibrate=True):
    """Phone alert: beep + spoken warning + full-screen flash + vibration."""
    danger = status == "Danger"
    text = VOICE.get((status, reason),
                     "Danger! Stay alert!" if danger else "Warning. You look drowsy.")
    js = (ALERT_JS
          .replace("__NONCE__", str(time.time_ns()))
          .replace("__BEEP__", "true" if beep else "false")
          .replace("__BEEPS__", "2" if danger else "1")
          .replace("__FREQ__", "2200" if danger else "1200")
          .replace("__FLASH__", "true" if flash else "false")
          .replace("__COLOR__", "rgba(255,0,0,1)" if danger else "rgba(255,170,0,1)")
          .replace("__VOICE__", "true" if voice else "false")
          .replace("__TEXT__", json.dumps(text))
          .replace("__VIBRATE__", "true" if vibrate else "false")
          .replace("__VIB__", "[300,100,300,100,300]" if danger else "[250]"))
    with box:
        components.html(js, height=0)


SPEAK_JS = """<script>/*__NONCE__*/
try { const W = window.parent, S = W.speechSynthesis;
  if (S && !S.speaking) { S.cancel(); S.resume();
    const u = new W.SpeechSynthesisUtterance(__TEXT__); u.lang = 'en-US'; W.__dmsCoach = u;
    W.setTimeout(function () { S.speak(u); }, 120); } } catch (e) {}
</script>"""


RUN_IN_PAGE_JS = """<script>/*__NONCE__*/
try { window.parent.eval(__CODE__); } catch (e) {}
</script>"""

WAKE_CODE = """(function () {
  var lock = function () {
    try { if (navigator.wakeLock && !window.__dmsWake) {
      navigator.wakeLock.request('screen').then(function (s) {
        window.__dmsWake = s; s.addEventListener('release', function () { window.__dmsWake = null; }); }).catch(function () {}); } } catch (e) {}
  };
  lock();
  if (!window.__dmsWakeVis) { window.__dmsWakeVis = true;
    document.addEventListener('visibilitychange', function () { if (document.visibilityState === 'visible') lock(); }); }
})();"""

FULLSCREEN_CODE = """(function () { var d = document, e = d.documentElement;
  if (d.fullscreenElement) { d.exitFullscreen(); } else if (e.requestFullscreen) { e.requestFullscreen(); } })();"""


def run_in_page(box, code):
    """Run a small piece of JavaScript in the phone's page (wake lock, fullscreen)."""
    with box:
        components.html(RUN_IN_PAGE_JS.replace("__NONCE__", str(time.time_ns())).replace("__CODE__", json.dumps(code)), height=0)


def speak_text(box, text):
    with box:
        components.html(SPEAK_JS.replace("__NONCE__", str(time.time_ns())).replace("__TEXT__", json.dumps(text)), height=0)


CAM_COL = {"BEST POSITION": "#22c55e", "GOOD": "#7dd3fc", "ADJUST CAMERA": "#f59e0b",
           "POOR POSITION": "#ef4444", "NO FACE": "#ef4444"}


def camera_card_html(live, score, verdict, tips, parts):
    """Camera position panel: score bar, five factor scores and what to fix."""
    if not live:
        return ('<div class="campos"><div class="cp-h"><span>📷 CAMERA POSITION</span><b style="color:#64748b">STANDBY</b></div>'
                '<div class="cp-tip" style="color:#94a3b8">Start the camera to check how well it is placed.</div></div>')
    col = CAM_COL.get(verdict, "#94a3b8")

    def pc(v):
        return "#22c55e" if v >= 75 else "#f59e0b" if v >= 45 else "#ef4444"

    names = (("angle", "ANGLE"), ("distance", "DISTANCE"), ("center", "CENTER"), ("light", "LIGHT"), ("focus", "FOCUS"))
    ps = ('<div class="cp-parts">' + "".join(
        f'<span style="color:{pc(parts[k])}">{n} {parts[k]:.0f}</span>' for k, n in names if k in parts) + '</div>') if parts else ""
    body = "".join(f'<div class="cp-tip">• {t}</div>' for t in tips) or '<div class="cp-tip" style="color:#86efac">✓ Camera is well placed.</div>'
    return (f'<div class="campos" style="border-color:{col}55"><div class="cp-h"><span>📷 CAMERA POSITION</span>'
            f'<b style="color:{col}">{verdict} · {score}</b></div>'
            f'<div class="cp-bar"><div style="width:{score}%;background:{col};box-shadow:0 0 8px {col}"></div></div>{ps}{body}</div>')


SENS = {"Low": 1.35, "Medium": 1.0, "High": 0.7}


def seg(label, options, default, key):
    """Pill selector (falls back to a radio on older Streamlit)."""
    try:
        v = st.segmented_control(label, options, default=default, key=key, label_visibility="collapsed")
    except Exception:
        v = st.radio(label, options, index=options.index(default), horizontal=True, key=key, label_visibility="collapsed")
    return v or default


def stats_data():
    """Totals for the Stats screen: finished trips of this session plus the running trip."""
    hist = st.session_state.get("history", [])
    cur = st.session_state.get("trip")
    sums = [h["sum"] for h in hist]
    chart_trip = hist[-1]["trip"] if hist else None
    if cur is not None and not getattr(cur, "saved", False) and cur.samples:
        sums.append(cur.summary())
        chart_trip = cur
    total = sum(x["duration"] for x in sums)
    alerts = sum(len(x["events"]) for x in sums)
    avg = (sum(x["avg_fatigue"] * x["duration"] for x in sums) / total) if total else 0.0
    return (total, alerts, avg, chart_trip.samples if chart_trip else [],
            chart_trip.all_events() if chart_trip else [])


def render_stats(box):
    box.markdown(ui.stats_html(*stats_data()), unsafe_allow_html=True)


def save_finished_trip(driver_name):
    trip = st.session_state.get("trip")
    if trip is not None and len(trip.samples) >= 5 and not getattr(trip, "saved", False):
        trip.saved = True
        st.session_state.setdefault("history", []).append(
            {"trip": trip, "sum": trip.summary(), "at": local_time_str(), "name": driver_name})


def render_history(slot):
    hist = st.session_state.get("history", [])
    with slot.container():
        if not hist:
            st.info("Your finished trips appear here after you stop the camera. "
                    "(Free hosting keeps them only while this page stays open.)")
            return
        for n, h in reversed(list(enumerate(hist, 1))):
            s = h["sum"]
            st.markdown(f'<div class="ds-stile" style="margin-bottom:8px"><b>Trip {n}</b> · {h["at"]}<br>'
                        f'<span class="ds-sl">{ui.fmt_short(s["duration"])} · safety {s["score"]}/100 ({s["grade"]}) · '
                        f'{len(s["events"])} alerts</span></div>', unsafe_allow_html=True)
        with st.expander("Full report of the latest trip"):
            render_report(hist[-1]["trip"], hist[-1]["name"])


def render_report(trip, driver_name):
    """Trip report shown after the camera is stopped."""
    import pandas as pd
    if trip is None or len(trip.samples) < 3:
        st.info("This trip was too short for a report.")
        return
    s = trip.summary()
    st.subheader("📊 Trip report")
    items = [("Safety score", f"{s['score']}/100 ({s['grade']})"), ("Trip time", fmt_time(s["duration"])),
             ("Unattentive", f"{s['unattentive_pct']:.0f}%"), ("Warnings / Dangers", f"{s['warnings']} / {s['dangers']}"),
             ("Max fatigue", f"{s['max_fatigue']:.2f}"), ("Max PERCLOS", f"{s['max_perclos'] * 100:.0f}%"),
             ("Phone use", f"{int(s['phone_s'])} s"), ("Eating / drinking", f"{int(s['eating_s'])} s")]
    for row in (items[:4], items[4:]):
        for col, (k, v) in zip(st.columns(4), row):
            col.metric(k, v)

    df = pd.DataFrame(trip.samples)
    df["Minutes"] = df["t"] / 60.0
    st.line_chart(df.rename(columns={"fatigue": "Fatigue", "perclos": "PERCLOS"})
                    .set_index("Minutes")[["Fatigue", "PERCLOS"]])

    if s["events"]:
        st.caption("Alerts during the trip")
        st.dataframe(pd.DataFrame([{"At": fmt_time(ev["start"]),
                                    "Length (s)": max(1, int(ev["end"] - ev["start"])),
                                    "Level": ev["level"], "Reason": ev["reason"]}
                                   for ev in s["events"]]), hide_index=True)
    else:
        st.success("No alerts during this trip. Great driving!")

    st.download_button("⬇️ Download report (HTML)", build_report_html(trip, driver_name),
                       file_name="trip_report.html", mime="text/html")
    st.download_button("⬇️ Download data (CSV)", samples_csv(trip),
                       file_name="trip_data.csv", mime="text/csv")


st.markdown(ui.CSS, unsafe_allow_html=True)

st.session_state.setdefault("history", [])
tab_home, tab_stats, tab_hist, tab_set = st.tabs(["🏠 Home", "📊 Stats", "🕘 History", "⚙️ Settings"])

# =============================== HOME ===============================
with tab_home:
    st.markdown(ui.header_html(), unsafe_allow_html=True)
    banner_box = st.empty()
    cam_col, rows_col = st.columns([1, 1])
    with cam_col:
        st.markdown('<span class="cam-row"></span>', unsafe_allow_html=True)
        ctx = webrtc_streamer(
            key="driver-monitor",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=DriverProcessor,
            media_stream_constraints={
                "video": {"facingMode": "user", "width": {"ideal": 320, "max": 640}, "height": {"ideal": 240, "max": 480},
                          "frameRate": {"ideal": 12, "max": 15}},
                "audio": False,
            },
            video_html_attrs={"style": {"width": "100%", "borderRadius": "16px",
                                        "border": "1px solid rgba(148,163,184,0.25)"},
                              "controls": False, "autoPlay": True, "playsInline": True},
            rtc_configuration={"iceServers": ice_servers()},
            async_processing=True,
        )
    with rows_col:
        rows_box = st.empty()
    tiles_box = st.empty()
    action_box = st.empty()

    alerts_on = st.session_state.get("alerts_on", True)
    ac1, ac2 = st.columns([3, 1])
    if ac1.button("🔔  ALERTS: ON" if alerts_on else "🔕  ALERTS: OFF", key="alerts_btn",
                  type="primary" if alerts_on else "secondary"):
        st.session_state["alerts_on"] = not alerts_on
        st.rerun()
    btn_full = ac2.button("⛶ Full")
    bc1, bc2, bc3 = st.columns(3)
    btn_reset = bc1.button("🔄 New trip")
    btn_cal = bc2.button("🎯 Calibrate")
    btn_test = bc3.button("🔊 Test")
    hint_box = st.empty()
    coach_box = st.empty()
    cam_box = st.empty()
    calib_box = st.empty()
    loc_box = st.empty()
    sound_box = st.empty()
    test_box = st.empty()
    geo_box = st.empty()
    page_js_box = st.empty()
    coach_sound_box = st.empty()
    notify_box = st.empty()

# =============================== STATS ===============================
with tab_stats:
    st.markdown("#### Statistics")
    rng = seg("Range", ["Today", "7 Days", "30 Days"], "Today", "stats_range")
    if rng != "Today":
        st.caption("Free hosting does not keep old trips, so this shows the trips of this session.")
    stats_box = st.empty()

# =============================== HISTORY ===============================
with tab_hist:
    st.markdown("#### History")
    hist_slot = st.empty()

# =============================== SETTINGS ===============================
with tab_set:
    st.markdown("#### Settings")
    st.caption("Alert Sensitivity")
    sens = seg("Alert Sensitivity", ["Low", "Medium", "High"], "Medium", "sens")
    with st.expander("📷  Camera Settings"):
        dbg = st.toggle("Debug view (shows measured head angles on the video)", value=False)
        st.caption("Tip: tap 🎯 Calibrate on the Home screen whenever you move the phone.")
    notify_on = st.toggle("🔔  Notifications (message the owner)", value=True)
    with st.expander("Notification details"):
        notify_after = st.number_input("Send after (seconds)", min_value=10, max_value=600, value=60, step=5)
        driver_name = st.text_input("Driver / vehicle name", value="My vehicle")
        if HAS_GEO:
            loc_on = st.toggle("📍 Include location in alerts", value=False)
        else:
            loc_on = False
            st.caption("📍 Location needs streamlit-js-eval (see requirements.txt).")
        if st.button("📨 Send test message"):
            ok, info = send_telegram(f"✅ Test message from Driver Monitoring System ({driver_name}). Notifications are working.")
            st.success("Test message sent!") if ok else st.error(info)
    with st.expander("ℹ️  About"):
        st.markdown("**Driver Monitoring System** - a student project that watches the driver through the phone camera "
                    "(MediaPipe face and hand tracking, OpenCV, Streamlit) and warns about drowsiness, yawning, "
                    "looking away, phone use and eating or drinking. It is **not** a certified safety device.")
    with st.expander("🛡️  Privacy Policy"):
        st.markdown("Video is analysed live and is **not saved** by this app. Only numbers (fatigue, alert times) are kept "
                    "while the page is open. If owner notifications are on, one photo of the driver is sent to the owner's "
                    "Telegram when an alert is raised. Use the app only with people who agree.")
    if st.button("🔄  Reset Data"):
        st.session_state["history"] = []
        st.session_state.pop("trip", None)
        st.session_state["notified"] = False
        if ctx.video_processor:
            ctx.video_processor.monitor.reset()
        st.success("Data reset.")

opt_beep = opt_voice = opt_flash = opt_vibrate = alerts_on

cam_box.markdown(camera_card_html(False, 0, "", [], {}), unsafe_allow_html=True)
if alerts_on and not st.session_state.get("sound_ok"):
    hint_box.caption("👆 Tap 🔊 Test once so your phone allows sound and voice alerts.")

# ---- button actions
if ctx.video_processor:
    ctx.video_processor.debug = dbg
if btn_reset and ctx.video_processor:
    ctx.video_processor.monitor.reset()
if btn_cal:
    if ctx.video_processor:
        ctx.video_processor.monitor.calib.start(time.time())
    else:
        st.warning("Tap START on the camera first.")
if btn_full:
    run_in_page(page_js_box, FULLSCREEN_CODE)
if btn_test:
    st.session_state["sound_ok"] = True
    fire_alert(test_box, "Danger", "Eyes closed", opt_beep, opt_voice, opt_flash, opt_vibrate)

# ---- phone location (refreshed about every 30 seconds)
geo_window = int(time.time() // 30)
if loc_on and HAS_GEO:
    with geo_box:
        try:
            g = get_geolocation(component_key=f"geo_{geo_window}")
        except Exception:
            g = None
    if isinstance(g, dict) and isinstance(g.get("coords"), dict):
        co = g["coords"]
        if co.get("latitude") is not None and co.get("longitude") is not None:
            st.session_state["loc"] = (co["latitude"], co["longitude"], time.time())

render_history(hist_slot)

# =============================== LIVE LOOP ===============================
if ctx.state.playing:
    run_in_page(page_js_box, WAKE_CODE)          # keep the phone screen on while driving
    last_banner = last_rows = last_tiles = last_action = last_coach_sig = last_cam = None
    last_stats = 0.0
    while ctx.state.playing:
        try:
            p = ctx.video_processor
            if p is not None:
                m = p.monitor
                now = time.time()
                m.limit_scale = SENS.get(sens, 1.0)
                if st.session_state.get("trip") is not m.trip:
                    st.session_state["trip"] = m.trip

                # ---- the dashboard (each part is redrawn only when it changed)
                s = ui.ui_state(True, m)
                drive = now - (m.trip.start or now)
                if (s["title"], s["color"]) != last_banner:
                    last_banner = (s["title"], s["color"])
                    banner_box.markdown(ui.banner_html(s), unsafe_allow_html=True)
                rows_sig = tuple((r[1], r[2]) for r in s["rows"])
                if rows_sig != last_rows:
                    last_rows = rows_sig
                    rows_box.markdown(ui.rows_html(s), unsafe_allow_html=True)
                tiles_sig = (int(s["fatigue"] * 100), int(drive))
                if tiles_sig != last_tiles:
                    last_tiles = tiles_sig
                    tiles_box.markdown(ui.tiles_html(s["fatigue"], drive), unsafe_allow_html=True)
                if s["action"] != last_action:
                    last_action = s["action"]
                    if s["action"]:
                        action_box.markdown(ui.action_html(s), unsafe_allow_html=True)
                    else:
                        action_box.empty()
                if now - last_stats > 3:
                    last_stats = now
                    render_stats(stats_box)

                # ---- camera position card
                cam = m.cam
                cam_sig = (cam.verdict, cam.score // 3, tuple(cam.tips))
                if cam_sig != last_cam:
                    last_cam = cam_sig
                    cam_box.markdown(camera_card_html(True, cam.score, cam.verdict, cam.tips, cam.parts),
                                     unsafe_allow_html=True)
                if cam.verdict == "POOR POSITION":
                    st.session_state.setdefault("cam_poor_since", now)
                    if (opt_voice and now - st.session_state["cam_poor_since"] > 8
                            and now - st.session_state.get("last_camvoice", 0) > 90):
                        speak_text(coach_sound_box, "Camera position is poor. Please adjust the camera.")
                        st.session_state["last_camvoice"] = now
                else:
                    st.session_state.pop("cam_poor_since", None)

                # ---- co-pilot advice
                lvl, advice = m.coach(now)
                if (lvl, advice) != last_coach_sig:
                    last_coach_sig = (lvl, advice)
                    coach_box.markdown(f'<div class="coach coach-{lvl}">🧠 <b>Co-pilot:</b> {advice}</div>',
                                       unsafe_allow_html=True)
                if lvl == "break" and opt_voice and now - st.session_state.get("last_coach", 0) > 300:
                    speak_text(coach_sound_box, advice)
                    st.session_state["last_coach"] = now

                # ---- calibration status
                cal = m.calib
                if cal.active:
                    calib_box.progress(cal.progress(now), text="🎯 Calibrating: look at the road ahead as you normally drive, eyes open")
                elif cal.failed:
                    calib_box.warning(cal.message)
                elif cal.done:
                    calib_box.caption("🎯 " + cal.message)

                # ---- location status
                loc = st.session_state.get("loc")
                if loc_on and loc:
                    loc_box.caption(f"📍 Location updated {int(now - loc[2])} s ago")

                # ---- owner notification after continuous inattention
                if notify_on:
                    if m.bad_seconds > 0:
                        notify_box.progress(min(m.bad_seconds / notify_after, 1.0),
                                            text=f"Inattentive for {int(m.bad_seconds)}s / {int(notify_after)}s")
                    else:
                        notify_box.empty()
                    if m.bad_seconds >= notify_after and not st.session_state.get("notified") \
                            and now - st.session_state.get("last_sent", 0) > 120:
                        jpg = None
                        if p.last_img is not None:
                            okj, buf = cv2.imencode(".jpg", p.last_img)
                            jpg = buf.tobytes() if okj else None
                        where = ""
                        if loc_on and loc:
                            where = f"Location: https://maps.google.com/?q={loc[0]},{loc[1]} (updated {int(now - loc[2])} s ago)\n"
                        msg = (f"🚨 DRIVER ALERT - {driver_name}\n"
                               f"The driver has been inattentive for {int(m.bad_seconds)} seconds.\n"
                               f"Reason: {m.reason or 'Drowsy'}\n"
                               f"{where}"
                               f"Time: {local_time_str()}\n"
                               f"Please call the driver immediately.")
                        ok, info = send_telegram(msg, jpg)
                        if ok and loc_on and loc:
                            send_telegram_location(loc[0], loc[1])
                        st.session_state["notified"] = True
                        st.session_state["last_sent"] = now
                        st.toast("📨 Owner notified" if ok else f"⚠️ Notification failed: {info}")
                    if m.bad_seconds == 0:
                        st.session_state["notified"] = False

                # ---- phone alerts (beep + voice + flash + vibration)
                if opt_voice:
                    gap = 2.5 if m.status == "Danger" else 4.0
                else:
                    gap = 1.4 if m.status == "Danger" else 2.0
                last_beep = st.session_state.get("last_beep", 0.0)
                if m.status in ("Warning", "Danger") and now - last_beep > gap:
                    fire_alert(sound_box, m.status, m.reason, opt_beep, opt_voice, opt_flash, opt_vibrate)
                    st.session_state["last_beep"] = now
                elif m.status == "Normal" and now - last_beep > 2.0:
                    sound_box.empty()

                # ---- refresh the location component every 30 s
                if loc_on and HAS_GEO and int(now // 30) != geo_window:
                    st.rerun()
        except Exception:
            pass                      # one bad reading must never stop the live dashboard
        time.sleep(0.4)

# camera is stopped (or was never started)
if not ctx.state.playing:
    idle = ui.ui_state(False, None)
    banner_box.markdown(ui.banner_html(idle), unsafe_allow_html=True)
    rows_box.markdown(ui.rows_html(idle), unsafe_allow_html=True)
    tiles_box.markdown(ui.tiles_html(0.0, 0), unsafe_allow_html=True)
    action_box.empty()
    notify_box.empty()
    save_finished_trip(driver_name)
    render_stats(stats_box)
    render_history(hist_slot)
