# ui.py - the dashboard design (pure HTML / CSS / SVG builders, no Streamlit needed)
import math

GREEN, ORANGE, RED, YELLOW, BLUE, GRAY = "#22c55e", "#f59e0b", "#ef4444", "#facc15", "#3b82f6", "#64748b"
BGR = {GREEN: (94, 197, 34), ORANGE: (11, 158, 245), RED: (68, 68, 239), YELLOW: (21, 204, 250),
       BLUE: (246, 130, 59), GRAY: (139, 116, 100)}

# ----------------------------------------------------------------------------- icons (24x24, line style)
ICONS = {
    "eye": '<path d="M2 12s4-7 10-7 10 7 10 7-4 7-10 7S2 12 2 12z"/><circle cx="12" cy="12" r="3"/>',
    "eye_closed": '<path d="M3 11c3 4.5 15 4.5 18 0"/><path d="M6 15.5l-1.8 2M12 17v2.6M18 15.5l1.8 2"/>',
    "yawn": '<circle cx="12" cy="12" r="9.5"/><ellipse cx="12" cy="15.5" rx="2.6" ry="3.4"/><path d="M8.3 9.2h.01M15.7 9.2h.01"/>',
    "face": '<circle cx="12" cy="12" r="9.5"/><path d="M8.5 15c1 1.2 2.1 1.8 3.5 1.8s2.5-.6 3.5-1.8"/><path d="M8.3 9.5h.01M15.7 9.5h.01"/>',
    "head": '<circle cx="12" cy="8" r="4"/><path d="M4 21c0-4.5 3.5-7 8-7s8 2.5 8 7"/>',
    "head_down": '<circle cx="11" cy="9" r="4"/><path d="M3.5 21c0-4.2 3.2-6.6 7.5-6.6 1.4 0 2.6.3 3.7.8"/><path d="M18 14v6m0 0l-2.4-2.4M18 20l2.4-2.4"/>',
    "hand": '<path d="M8 13V5.5a1.5 1.5 0 0 1 3 0V11m0-1.5a1.5 1.5 0 0 1 3 0V11m0-.5a1.5 1.5 0 0 1 3 0V15a6 6 0 0 1-6 6h-1a6 6 0 0 1-4.6-2.2L4 15.5a1.5 1.5 0 0 1 2.3-1.9L8 15"/>',
    "wheel": '<circle cx="12" cy="12" r="9.5"/><circle cx="12" cy="12" r="2.3"/><path d="M2.6 12h7.1M14.3 12h7.1M12 14.3v7.2"/>',
    "bed": '<path d="M3 19V6M3 15h18v4M21 15v-2.5A3.5 3.5 0 0 0 17.5 9H11v6"/><circle cx="7" cy="11.2" r="1.8"/>',
    "phone_off": '<rect x="7" y="2.5" width="10" height="19" rx="2.2"/><path d="M3.5 3.5l17 17"/>',
    "warning": '<path d="M12 3.2l10 17.6H2L12 3.2z"/><path d="M12 10v4.6M12 17.8h.01"/>',
    "bell": '<path d="M6 16.5V11a6 6 0 0 1 12 0v5.5l2 2H4l2-2zM10 21.5h4"/>',
    "camera": '<path d="M3.5 8h3.2l1.8-2.8h7l1.8 2.8h3.2v11.5h-17z"/><circle cx="12" cy="13.5" r="3.7"/>',
    "clock": '<circle cx="12" cy="13.2" r="8.2"/><path d="M12 9v4.4l3 1.8M9.5 2.5h5"/>',
    "ban": '<circle cx="12" cy="12" r="9.5"/><path d="M5.3 5.3l13.4 13.4"/>',
    "eyes_road": '<path d="M2 12s4-6 10-6 10 6 10 6-4 6-10 6S2 12 2 12z"/><path d="M12 8.5v7M9 12h6"/>',
    "cup": '<path d="M6 4h12l-1.4 16H7.4L6 4z"/><path d="M6.6 9h10.8"/>',
    "gear": '<circle cx="12" cy="12" r="3.2"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M18.7 5.3l-2.1 2.1M7.4 16.6l-2.1 2.1"/>',
}


def icon(name, size=22, color="currentColor", stroke=1.9):
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}" fill="none" stroke="{color}" '
            f'stroke-width="{stroke}" stroke-linecap="round" stroke-linejoin="round">{ICONS[name]}</svg>')


def _check(size, color):
    return (f'<svg viewBox="0 0 24 24" width="{size}" height="{size}"><circle cx="12" cy="12" r="11" fill="{color}"/>'
            f'<path d="M7 12.6l3.3 3.3L17.2 8.8" fill="none" stroke="#052e16" stroke-width="2.6" '
            f'stroke-linecap="round" stroke-linejoin="round"/></svg>')


def _polar(cx, cy, r, ang):
    t = math.radians(ang)
    return cx + r * math.cos(t), cy + r * math.sin(t)


def mini_gauge(frac, color, width=46):
    """Small half-circle fatigue gauge for the tile."""
    frac = max(0.0, min(1.0, frac))
    cx, cy, r = 24, 27, 18
    x0, y0 = _polar(cx, cy, r, 180)
    x1, y1 = _polar(cx, cy, r, 360)
    xf, yf = _polar(cx, cy, r, 180 + 180 * frac)
    tx, ty = _polar(cx, cy, r - 3, 180 + 180 * frac)
    fg = (f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {xf:.1f},{yf:.1f}" fill="none" stroke="{color}" '
          f'stroke-width="5" stroke-linecap="round"/>') if frac > 0.02 else ""
    return (f'<svg viewBox="0 0 48 34" width="{width}" height="{width * 34 / 48:.0f}">'
            f'<path d="M{x0:.1f},{y0:.1f} A{r},{r} 0 0 1 {x1:.1f},{y1:.1f}" fill="none" stroke="#1e2a47" stroke-width="5" stroke-linecap="round"/>'
            f'{fg}<line x1="{cx}" y1="{cy}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#f8fafc" stroke-width="2" stroke-linecap="round"/>'
            f'<circle cx="{cx}" cy="{cy}" r="2.6" fill="#f8fafc"/></svg>')


# ----------------------------------------------------------------------------- state
def fatigue_color(f):
    return GREEN if f < 0.25 else ORANGE if f < 0.5 else RED


def _rows(m, face):
    """The four status rows: (icon, label, colour, kind)."""
    if not face:
        return [("eye", "Eyes N/A", GRAY, "na"), ("yawn", "Yawning N/A", GRAY, "na"),
                ("head", "Head N/A", GRAY, "na"), ("hand", "Hands N/A", GRAY, "na")]
    rows = []
    rows.append(("eye_closed", "Eyes Closed", RED, "dot") if m.closed >= 8 else ("eye", "Eyes Open", GREEN, "dot"))
    if m.mouth >= 10:
        rows.append(("yawn", "Yawning", RED if m.mouth >= 30 else ORANGE, "dot"))
    else:
        rows.append(("face", "No Yawning", GREEN, "dot"))
    if m.head_down >= 15:
        rows.append(("head_down", "Head Down", RED if m.head_down >= 45 else ORANGE, "dot"))
    elif abs(m.yaw_rel) > 25:
        rows.append(("head", "Head Turned", ORANGE, "dot"))
    else:
        rows.append(("head", "Head Straight", GREEN, "dot"))
    if m.hand_phone >= 20:
        rows.append(("phone_off", "Phone in Use", ORANGE, "dot"))
    elif m.hand_ear >= 20:
        rows.append(("phone_off", "Phone Call", ORANGE, "dot"))
    elif m.hand_mouth >= 20:
        rows.append(("cup", "Eating / Drinking", ORANGE, "dot"))
    else:
        rows.append(("hand", "Hands OK", GREEN, "dot"))
    return rows


# reason -> (banner title, banner text, banner icon, action text, action icon)
REASON_UI = {
    "Eyes closed": ("Drowsiness Detected!", "Please stay awake and alert", "bed", "Stay Awake!", "bell"),
    "Drowsy": ("Drowsiness Detected!", "Please stay awake and alert", "bed", "Stay Awake!", "bell"),
    "Drowsy (PERCLOS)": ("Drowsiness Detected!", "Please stay awake and alert", "bed", "Stay Awake!", "bell"),
    "Yawning": ("Drowsiness Detected!", "Please stay awake and alert", "bed", "Stay Awake!", "bell"),
    "Head down": ("Head Down Detected!", "Please look up at the road", "head_down", "Look at the Road", "eyes_road"),
    "Using phone": ("Phone Usage Detected!", "Please put your phone away", "phone_off", "Put Phone Away", "ban"),
    "Phone call": ("Phone Call Detected!", "Please end the call or use hands-free", "phone_off", "Put Phone Away", "ban"),
    "Eating or drinking": ("Eating or Drinking!", "Please keep both hands on the wheel", "cup", "Hands on the Wheel", "hand"),
    "Looking away": ("Eyes Off the Road!", "Please look at the road ahead", "eyes_road", "Eyes on the Road", "eyes_road"),
}


def ui_state(live, m):
    """Everything the Home screen needs, decided from the monitor."""
    if not live or m is None:
        return dict(kind="standby", color=BLUE, title="System Standby", sub="Tap START to begin monitoring",
                    icon="camera", action=None, rows=_rows(None, False), fatigue=0.0, face=False)
    face = m.cam.verdict != "NO FACE"
    fat = m.fatigue
    if not face:
        return dict(kind="noface", color=YELLOW, title="No Face Detected", sub="Please adjust your position",
                    icon="warning", action=("Face the Camera", "camera"), rows=_rows(m, False), fatigue=fat, face=False)
    if m.calib.active:
        return dict(kind="calib", color=BLUE, title="Calibrating...", sub="Look at the road ahead, eyes open",
                    icon="camera", action=None, rows=_rows(m, True), fatigue=fat, face=True)
    if m.status == "Normal":
        return dict(kind="ok", color=GREEN, title="You are Alert!", sub="Keep driving safely",
                    icon="check", action=None, rows=_rows(m, True), fatigue=fat, face=True)
    color = RED if m.status == "Danger" else ORANGE
    title, sub, icn, act, act_icon = REASON_UI.get(
        m.reason, ("Attention Needed!", "Please focus on the road", "warning", "Stay Alert!", "bell"))
    return dict(kind="alert", color=color, title=title, sub=sub, icon=icn, action=(act, act_icon),
                rows=_rows(m, True), fatigue=fat, face=True)


def overlay_color_bgr(m):
    """Colour of the corner brackets drawn on the video."""
    if m.cam.verdict == "NO FACE":
        return BGR[YELLOW]
    if m.calib.active:
        return BGR[BLUE]
    return BGR[GREEN if m.status == "Normal" else RED if m.status == "Danger" else ORANGE]


# ----------------------------------------------------------------------------- html pieces
def header_html():
    return ('<div class="ds-head"><span class="ds-logo">' + icon("wheel", 30, BLUE, 1.8) + '</span>'
            '<div class="ds-ht"><div class="ds-title">Driver Monitoring System</div>'
            '<div class="ds-sub">Drive Safe. Stay Alert.</div></div>'
            '<span class="ds-gear">' + icon("gear", 24, "#94a3b8", 1.7) + '</span></div>')


def banner_html(s):
    c = s["color"]
    ico = _check(34, GREEN) if s["icon"] == "check" else icon(s["icon"], 34, c, 1.8)
    tcol = {GREEN: "#4ade80", RED: "#f87171", ORANGE: "#fbbf24", YELLOW: "#fde047", BLUE: "#93c5fd"}.get(c, "#f8fafc")
    pulse = " ds-pulse" if s["kind"] == "alert" and c == RED else ""
    return (f'<div class="ds-banner{pulse}" style="border-color:{c};background:linear-gradient(90deg,{c}22,{c}0d);'
            f'box-shadow:0 0 22px {c}55, 0 0 0 1px {c}33 inset">'
            f'<span class="ds-bi">{ico}</span><div class="ds-bt"><div class="ds-bh" style="color:{tcol}">{s["title"]}</div>'
            f'<div class="ds-bs">{s["sub"]}</div></div></div>')


def rows_html(s):
    out = []
    for icn, label, col, kind in s["rows"]:
        tail = '<span class="ds-chev">&rsaquo;</span>' if kind == "na" else \
            f'<i class="ds-dot" style="background:{col};box-shadow:0 0 8px {col}"></i>'
        icol = "#60a5fa" if col == GREEN else col
        out.append(f'<div class="ds-row"><span class="ds-ri" style="color:{icol}">{icon(icn, 22, icol)}</span>'
                   f'<span class="ds-rt">{label}</span>{tail}</div>')
    return '<div class="ds-rows">' + "".join(out) + '</div>'


def fmt_hms(seconds):
    seconds = int(max(0, seconds))
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


def fmt_short(seconds):
    seconds = int(max(0, seconds))
    h, mn = seconds // 3600, seconds % 3600 // 60
    return f"{h}h {mn:02d}m" if h else f"{mn}m {seconds % 60:02d}s"


def tiles_html(fatigue, drive_seconds):
    fc = fatigue_color(fatigue)
    return ('<div class="ds-tiles">'
            f'<div class="ds-tile"><span class="ds-ti">{mini_gauge(fatigue, fc)}</span><div><div class="ds-tl">Fatigue</div>'
            f'<div class="ds-tv" style="color:{fc}">{fatigue * 100:.0f}<small>%</small></div></div></div>'
            f'<div class="ds-tile"><span class="ds-ti" style="color:{BLUE}">{icon("clock", 30, BLUE, 1.7)}</span><div>'
            f'<div class="ds-tl">Driving Time</div><div class="ds-tv">{fmt_hms(drive_seconds)}</div></div></div></div>')


def action_html(s):
    if not s["action"]:
        return ""
    text, icn = s["action"]
    c = s["color"]
    dark = c in (YELLOW, ORANGE)
    fg = "#1f1300" if dark else "#fff"
    return (f'<div class="ds-action" style="background:linear-gradient(180deg,{c},{c}cc);color:{fg};'
            f'box-shadow:0 0 20px {c}66">{icon(icn, 22, fg, 2)}<span>{text}</span></div>')


# ----------------------------------------------------------------------------- statistics screen
def trend_svg(samples, events, width=360, height=170):
    """Alert level over the trip: green line, red where the level is high."""
    pl, pr, pt, pb = 44, 8, 8, 24
    w, h = width - pl - pr, height - pt - pb
    grid = ""
    for frac, label in ((0.9, "High"), (0.5, "Medium"), (0.1, "Low")):
        y = pt + (1 - frac) * h
        grid += (f'<line x1="{pl}" x2="{width - pr}" y1="{y:.1f}" y2="{y:.1f}" stroke="#1e2a47" stroke-width="1"/>'
                 f'<text x="{pl - 6}" y="{y + 3:.1f}" text-anchor="end" font-size="9" fill="#94a3b8">{label}</text>')
    if len(samples) < 2:
        return (f'<svg viewBox="0 0 {width} {height}" width="100%">{grid}'
                f'<text x="{width / 2}" y="{height / 2}" text-anchor="middle" font-size="11" fill="#64748b">'
                f'Trend appears once you start driving</text></svg>')
    tmax = max(samples[-1]["t"], 1.0)
    step = max(1, len(samples) // 80)
    pts = samples[::step] + ([samples[-1]] if samples[::step][-1] is not samples[-1] else [])
    xy = [(pl + p["t"] / tmax * w, pt + (1 - (0.1 + 0.8 * min(1.0, p["fatigue"]))) * h, p["fatigue"]) for p in pts]
    seg, glow = "", ""
    for (x0, y0, f0), (x1, y1, f1) in zip(xy, xy[1:]):
        col = RED if max(f0, f1) >= 0.5 else ORANGE if max(f0, f1) >= 0.25 else GREEN
        seg += f'<line x1="{x0:.1f}" y1="{y0:.1f}" x2="{x1:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="2.4" stroke-linecap="round"/>'
        if col == RED:
            glow += f'<polygon points="{x0:.1f},{y0:.1f} {x1:.1f},{y1:.1f} {x1:.1f},{pt + h} {x0:.1f},{pt + h}" fill="{RED}" opacity="0.13"/>'
    dots = "".join(f'<circle cx="{pl + e["start"] / tmax * w:.1f}" cy="{pt + (1 - 0.88) * h:.1f}" r="3.2" fill="{RED if e["level"] == "Danger" else ORANGE}"/>'
                   for e in events if e["start"] <= tmax)
    ticks = ""
    for k in range(5):
        t = tmax * k / 4
        label = fmt_short(t) if t >= 60 else f"{int(t)}s"
        anchor = "start" if k == 0 else "end" if k == 4 else "middle"
        ticks += (f'<text x="{pl + w * k / 4:.1f}" y="{height - 7}" text-anchor="{anchor}" font-size="9" '
                  f'fill="#94a3b8">{label}</text>')
    return f'<svg viewBox="0 0 {width} {height}" width="100%">{grid}{glow}{seg}{dots}{ticks}</svg>'


def stats_html(total_seconds, n_alerts, avg_fatigue, samples, events):
    fc = fatigue_color(avg_fatigue)
    tiles = ('<div class="ds-stiles">'
             f'<div class="ds-stile"><span style="color:{BLUE}">{icon("clock", 26, BLUE, 1.7)}</span>'
             f'<div class="ds-sl">Total Drive Time</div><div class="ds-sv">{fmt_short(total_seconds)}</div></div>'
             f'<div class="ds-stile"><span style="color:{ORANGE}">{icon("bell", 26, ORANGE, 1.7)}</span>'
             f'<div class="ds-sl">Alerts</div><div class="ds-sv">{n_alerts}</div></div>'
             f'<div class="ds-stile"><span>{mini_gauge(avg_fatigue, fc, 34)}</span>'
             f'<div class="ds-sl">Avg Fatigue</div><div class="ds-sv" style="color:{fc}">{avg_fatigue * 100:.0f}%</div></div></div>')
    chart = ('<div class="ds-chart"><div class="ds-ch"><b>Driver Alert Trends</b><span class="ds-lg">'
             f'<i style="background:{RED}"></i>Alert Level <i style="background:{GREEN}"></i>Normal</span></div>'
             + trend_svg(samples, events) + '</div>')
    return tiles + chart


# ----------------------------------------------------------------------------- stylesheet
CSS = """
<style>
.stApp { background: radial-gradient(circle at 50% 0%, #0f1a33 0%, #070b16 60%, #05080f 100%); color: #f1f5f9; }
.block-container { padding: 2.2rem 0.9rem 5.2rem 0.9rem !important; max-width: 980px !important; }
header[data-testid="stHeader"] { background: transparent; }
div[data-testid="stHorizontalBlock"] { gap: 0.7rem; }
/* keep camera + status list side by side, even on a narrow phone screen */
div[data-testid="stHorizontalBlock"]:has(.cam-row) { flex-wrap: nowrap !important; align-items: stretch; }
div[data-testid="stHorizontalBlock"]:has(.cam-row) > div[data-testid="stColumn"],
div[data-testid="stHorizontalBlock"]:has(.cam-row) > div[data-testid="column"] { min-width: 0 !important; }

/* header */
.ds-head { display: flex; align-items: center; gap: 12px; margin-bottom: 10px; }
.ds-logo { display: inline-flex; padding: 6px; border-radius: 50%; background: rgba(59,130,246,0.12); border: 1px solid rgba(59,130,246,0.35); }
.ds-ht { flex: 1; }
.ds-title { font-size: 1.15rem; font-weight: 700; color: #f8fafc; line-height: 1.2; }
.ds-sub { font-size: 0.8rem; color: #cbd5e1; }
.ds-gear { opacity: 0.9; }

/* status banner */
.ds-banner { display: flex; align-items: center; justify-content: center; gap: 14px; padding: 12px 16px; border-radius: 18px;
  border: 2px solid; margin: 4px 0 12px; }
.ds-bt { text-align: left; }
.ds-bh { font-size: 1.3rem; font-weight: 800; line-height: 1.15; }
.ds-bs { font-size: 0.9rem; color: #e2e8f0; }
.ds-pulse { animation: dspulse 1s ease-in-out infinite; }
@keyframes dspulse { 0%,100% { filter: brightness(1); } 50% { filter: brightness(1.35); } }

/* status rows */
.ds-rows { display: flex; flex-direction: column; gap: 6px; height: 100%; justify-content: space-between; }
.ds-row { display: flex; align-items: center; gap: 10px; padding: 8px 10px; border-radius: 12px; flex: 1;
  background: rgba(30,41,75,0.55); border: 1px solid rgba(148,163,184,0.12); }
.ds-ri { display: inline-flex; }
.ds-rt { flex: 1; font-size: 0.92rem; color: #f1f5f9; white-space: nowrap; }
.ds-dot { width: 11px; height: 11px; border-radius: 50%; display: inline-block; }
.ds-chev { color: #94a3b8; font-size: 1.2rem; }

/* tiles and action */
.ds-tiles { display: flex; gap: 10px; margin: 12px 0 10px; }
.ds-tile { flex: 1; display: flex; align-items: center; gap: 12px; padding: 10px 14px; border-radius: 16px;
  background: rgba(20,30,60,0.7); border: 1px solid rgba(148,163,184,0.15); }
.ds-ti { display: inline-flex; }
.ds-tl { font-size: 0.8rem; color: #cbd5e1; }
.ds-tv { font-size: 1.45rem; font-weight: 700; color: #f8fafc; line-height: 1.15; }
.ds-tv small { font-size: 0.9rem; }
.ds-action { display: flex; align-items: center; justify-content: center; gap: 10px; padding: 13px; border-radius: 16px;
  font-weight: 700; font-size: 1.05rem; margin-bottom: 8px; }

/* statistics */
.ds-stiles { display: flex; gap: 8px; margin: 8px 0 12px; }
.ds-stile { flex: 1; padding: 10px; border-radius: 14px; background: rgba(20,30,60,0.7); border: 1px solid rgba(148,163,184,0.15); }
.ds-sl { font-size: 0.72rem; color: #cbd5e1; margin-top: 4px; }
.ds-sv { font-size: 1.35rem; font-weight: 700; color: #f8fafc; }
.ds-chart { padding: 10px 12px; border-radius: 16px; background: rgba(15,23,48,0.7); border: 1px solid rgba(148,163,184,0.12); }
.ds-ch { display: flex; justify-content: space-between; align-items: center; margin-bottom: 4px; font-size: 0.95rem; }
.ds-lg { font-size: 0.7rem; color: #cbd5e1; }
.ds-lg i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin: 0 4px 0 8px; }

/* bottom navigation (the Streamlit tab bar, fixed to the bottom of the screen) */
div[data-baseweb="tab-list"] { position: fixed; left: 0; right: 0; bottom: 0; z-index: 999; gap: 0; justify-content: space-around;
  background: rgba(8,13,28,0.97); border-top: 1px solid rgba(148,163,184,0.18); padding: 2px 0 4px; }
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] { display: none; }
button[data-baseweb="tab"] { flex: 1; justify-content: center; height: 46px; color: #94a3b8; }
button[data-baseweb="tab"][aria-selected="true"] { color: #3b82f6; }
button[data-baseweb="tab"] p { font-size: 0.78rem; margin: 0; }

/* settings rows */
div[data-testid="stExpander"] { border: 1px solid rgba(148,163,184,0.15) !important; border-radius: 14px !important;
  background: rgba(20,30,60,0.6); }
div[data-testid="stExpander"] summary { font-weight: 600; }

/* small cards */
.coach { padding: 10px 14px; border-radius: 14px; font-size: 0.92rem; margin: 6px 0; }
.coach-ok { background: rgba(8,47,73,0.6); border: 1px solid rgba(56,189,248,0.35); color: #7dd3fc; }
.coach-tip { background: rgba(120,53,15,0.55); border: 1px solid rgba(251,191,36,0.45); color: #fcd34d; }
.coach-break { background: rgba(127,29,29,0.7); border: 1px solid rgba(248,113,113,0.6); color: #fca5a5; }
.campos { background: #0a1124; border: 1px solid #1e293b; border-radius: 14px; padding: 8px 10px; margin: 6px 0; }
.cp-h { display: flex; justify-content: space-between; font-size: 11px; letter-spacing: 2px; color: #94a3b8; }
.cp-h b { letter-spacing: 1px; }
.cp-bar { height: 6px; background: #111827; border-radius: 5px; margin: 6px 0; overflow: hidden; }
.cp-bar div { height: 100%; border-radius: 5px; }
.cp-parts { display: flex; justify-content: space-between; font-size: 9px; color: #64748b; letter-spacing: 1px; }
.cp-tip { font-size: 12px; color: #e2e8f0; margin-top: 4px; }
</style>
"""
