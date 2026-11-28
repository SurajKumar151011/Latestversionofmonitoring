# driver_utils.py - drawing helper for the video
import cv2
import numpy as np


def draw_overlay(frame: np.ndarray, color_bgr=(94, 197, 34), fps=None) -> np.ndarray:
    """Four coloured corner brackets around the picture (green = fine, orange / red = alert,
    yellow = no face, blue = calibrating). Optional small FPS text for the debug view."""
    h, w = frame.shape[:2]
    side = min(w, h)
    m, length, t = int(side * 0.05), int(side * 0.18), max(2, int(side * 0.014))
    for (x, y, dx, dy) in ((m, m, 1, 1), (w - m, m, -1, 1), (m, h - m, 1, -1), (w - m, h - m, -1, -1)):
        cv2.line(frame, (x, y), (x + dx * length, y), color_bgr, t, cv2.LINE_AA)
        cv2.line(frame, (x, y), (x, y + dy * length), color_bgr, t, cv2.LINE_AA)
    if fps is not None:
        cv2.putText(frame, f"{fps:.0f} fps", (w - 62, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    return frame
