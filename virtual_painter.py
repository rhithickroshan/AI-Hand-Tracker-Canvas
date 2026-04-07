"""
╔══════════════════════════════════════════════════════════════════════╗
║           AI PREMIUM VIRTUAL NOTE — Full Desktop Application         ║
║           Built with OpenCV + MediaPipe + NumPy                      ║
╚══════════════════════════════════════════════════════════════════════╝

GESTURE GUIDE:
  ✌️  Index + Middle Up     → Hover / UI Selection Mode
  ☝️  Index Only Up         → Drawing Mode
  🖐  All 5 Fingers Up      → Clear Canvas (2s cooldown)
  🤟  Index + Pinky Up      → Save to White BG (3s cooldown)

TOOLS:
  Row 1 (Y 0–60)   : Colors → Red, Green, Blue, Yellow, Pink, Eraser
  Row 2 (Y 60–120) : Tools  → Freehand, Rectangle, Circle
                     Size   → Small (5px), Medium (15px), Large (30px)

KEYBOARD SHORTCUTS:
  Q / ESC  → Quit
  C        → Clear canvas
  S        → Save drawing
  U        → Undo last stroke
"""

import cv2
import numpy as np
import math
import time
import sys
import os

# ── MediaPipe import with version-bug workaround ─────────────────────
try:
    from mediapipe.python.solutions import hands as mp_hands
    from mediapipe.python.solutions import drawing_utils as mp_draw
except ImportError:
    import mediapipe as mp
    mp_hands = mp.solutions.hands
    mp_draw  = mp.solutions.drawing_utils

# ══════════════════════════════════════════════════════════════════════
#  CONSTANTS & THEME
# ══════════════════════════════════════════════════════════════════════

SAVE_FOLDER = "Premium_Notes"
WINDOW_NAME = "✦ AI Premium Virtual Note ✦"

# Dashboard dimensions
DASH_H       = 120          # total dashboard height
ROW1_H       = 60           # colour row height
ROW2_H       = 60           # tool / size row height
INDICATOR_H  = 8            # coloured strip at very top

# Premium colour palette
COLORS = {
    "Red"    : (45,  45,  220),
    "Green"  : (50,  200,  80),
    "Blue"   : (230, 120,  40),
    "Yellow" : (30,  220, 230),
    "Pink"   : (200,  80, 220),
    "Eraser" : (0,    0,    0),   # draws black → erases
}
COLOR_NAMES   = list(COLORS.keys())
COLOR_VALUES  = list(COLORS.values())

# Display colour for eraser button (white swatch)
ERASER_DISPLAY = (220, 220, 220)

# Tool names
TOOLS = ["Freehand", "Rectangle", "Circle"]

# Thickness options
THICKNESSES = {"S": 5, "M": 15, "L": 30}

# UI palette (BGR)
UI_BG       = (18, 18, 28)        # very dark navy
UI_ACCENT   = (255, 200, 80)      # gold
UI_SEL_BG   = (40, 40, 65)       # selected cell bg
UI_TEXT     = (230, 230, 240)
UI_DIM      = (100, 100, 120)
CURSOR_CLR  = (255, 255, 255)
SAVE_FLASH  = (40, 200, 100)
CLEAR_FLASH = (60, 130, 255)

# ══════════════════════════════════════════════════════════════════════
#  STROKE HISTORY  (for undo)
# ══════════════════════════════════════════════════════════════════════

class StrokeHistory:
    def __init__(self, max_undo=20):
        self.snapshots = []
        self.max_undo  = max_undo

    def push(self, canvas: np.ndarray):
        self.snapshots.append(canvas.copy())
        if len(self.snapshots) > self.max_undo:
            self.snapshots.pop(0)

    def pop(self) -> np.ndarray | None:
        if self.snapshots:
            return self.snapshots.pop()
        return None


# ══════════════════════════════════════════════════════════════════════
#  DASHBOARD RENDERER
# ══════════════════════════════════════════════════════════════════════

def draw_dashboard(frame, sel_color_idx, sel_tool, sel_thickness, hover_pt, mode_label):
    h, w = frame.shape[:2]

    # ── Background panel ─────────────────────────────────────────────
    cv2.rectangle(frame, (0, 0), (w, DASH_H), UI_BG, -1)

    # ── Colour strip indicator at very top ───────────────────────────
    strip_color = COLOR_VALUES[sel_color_idx] if sel_color_idx < len(COLOR_VALUES) - 1 else ERASER_DISPLAY
    cv2.rectangle(frame, (0, 0), (w, INDICATOR_H), strip_color, -1)

    # ── ROW 1 : Colours ──────────────────────────────────────────────
    cell_w = w // len(COLOR_NAMES)
    for i, name in enumerate(COLOR_NAMES):
        x1, y1 = i * cell_w, INDICATOR_H
        x2, y2 = x1 + cell_w, ROW1_H

        # Selection highlight
        if i == sel_color_idx:
            cv2.rectangle(frame, (x1, y1), (x2, y2), UI_SEL_BG, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), UI_ACCENT, 2)

        # Colour swatch circle
        swatch_color = ERASER_DISPLAY if name == "Eraser" else COLOR_VALUES[i]
        cx, cy = x1 + cell_w // 2, (y1 + y2) // 2 - 4
        cv2.circle(frame, (cx, cy), 14, swatch_color, -1)
        if name == "Eraser":
            cv2.circle(frame, (cx, cy), 14, UI_DIM, 1)
            # X mark
            cv2.line(frame, (cx-7, cy-7), (cx+7, cy+7), UI_DIM, 2)
            cv2.line(frame, (cx+7, cy-7), (cx-7, cy+7), UI_DIM, 2)

        # Label
        label_color = UI_ACCENT if i == sel_color_idx else UI_DIM
        cv2.putText(frame, name, (x1 + 4, y2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, label_color, 1, cv2.LINE_AA)

        # Hover highlight
        if hover_pt:
            hx, hy = hover_pt
            if x1 <= hx <= x2 and y1 <= hy <= y2 and i != sel_color_idx:
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), -1)
                cv2.addWeighted(overlay, 0.07, frame, 0.93, 0, frame)

    # ── Divider ───────────────────────────────────────────────────────
    cv2.line(frame, (0, ROW1_H), (w, ROW1_H), (50, 50, 80), 1)

    # ── ROW 2 : Tools + Thickness ────────────────────────────────────
    # Tools occupy left 60%, thickness right 40%
    tool_zone_w  = int(w * 0.60)
    thick_zone_w = w - tool_zone_w
    tool_cell_w  = tool_zone_w // len(TOOLS)

    for i, tool in enumerate(TOOLS):
        x1, y1 = i * tool_cell_w, ROW1_H
        x2, y2 = x1 + tool_cell_w, DASH_H

        if tool == sel_tool:
            cv2.rectangle(frame, (x1, y1), (x2, y2), UI_SEL_BG, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), UI_ACCENT, 2)

        # Mini icon
        mx, my = x1 + tool_cell_w // 2, y1 + 20
        if tool == "Freehand":
            pts = np.array([(mx-12, my+8),(mx-6, my),(mx, my+4),(mx+6, my-4),(mx+12, my)], np.int32)
            cv2.polylines(frame, [pts], False, UI_TEXT if tool == sel_tool else UI_DIM, 2)
        elif tool == "Rectangle":
            cv2.rectangle(frame, (mx-12, my-8), (mx+12, my+8),
                          UI_TEXT if tool == sel_tool else UI_DIM, 2)
        elif tool == "Circle":
            cv2.circle(frame, (mx, my), 12,
                       UI_TEXT if tool == sel_tool else UI_DIM, 2)

        label_color = UI_ACCENT if tool == sel_tool else UI_DIM
        cv2.putText(frame, tool, (x1 + 6, y2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, label_color, 1, cv2.LINE_AA)

        if hover_pt:
            hx, hy = hover_pt
            if x1 <= hx <= x2 and y1 <= hy <= y2 and tool != sel_tool:
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), -1)
                cv2.addWeighted(overlay, 0.07, frame, 0.93, 0, frame)

    # ── Thickness buttons ────────────────────────────────────────────
    thick_names = list(THICKNESSES.keys())
    thick_vals  = list(THICKNESSES.values())
    tcell_w = thick_zone_w // len(thick_names)
    for i, (tname, tval) in enumerate(zip(thick_names, thick_vals)):
        x1 = tool_zone_w + i * tcell_w
        y1 = ROW1_H
        x2 = x1 + tcell_w
        y2 = DASH_H
        is_sel = tval == sel_thickness

        if is_sel:
            cv2.rectangle(frame, (x1, y1), (x2, y2), UI_SEL_BG, -1)
            cv2.rectangle(frame, (x1, y1), (x2, y2), UI_ACCENT, 2)

        cx, cy = (x1 + x2) // 2, y1 + 20
        cv2.circle(frame, (cx, cy), tval // 2 + 2,
                   UI_TEXT if is_sel else UI_DIM, -1)

        lc = UI_ACCENT if is_sel else UI_DIM
        cv2.putText(frame, tname, (x1 + tcell_w//2 - 5, y2 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, lc, 1, cv2.LINE_AA)

        if hover_pt:
            hx, hy = hover_pt
            if x1 <= hx <= x2 and y1 <= hy <= y2 and not is_sel:
                overlay = frame.copy()
                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), -1)
                cv2.addWeighted(overlay, 0.07, frame, 0.93, 0, frame)

    # ── Mode badge (bottom-right) ─────────────────────────────────────
    badge_text = f"MODE: {mode_label}"
    tw, _ = cv2.getTextSize(badge_text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)[0], None
    bx = w - tw[0] - 12
    cv2.putText(frame, badge_text, (bx, DASH_H - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, UI_ACCENT, 1, cv2.LINE_AA)

    # ── Hint bar (bottom-left) ────────────────────────────────────────
    hints = "☝ Draw  ✌ Hover  🖐 Clear  🤟 Save  [U]ndo  [Q]uit"
    cv2.putText(frame, hints, (8, DASH_H - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.36, UI_DIM, 1, cv2.LINE_AA)


# ══════════════════════════════════════════════════════════════════════
#  HIT-TEST HELPERS
# ══════════════════════════════════════════════════════════════════════

def hit_color_row(x, y, w):
    if INDICATOR_H <= y <= ROW1_H:
        cell_w = w // len(COLOR_NAMES)
        return x // cell_w
    return -1

def hit_tool_row(x, y, w):
    if ROW1_H <= y <= DASH_H:
        tool_zone_w = int(w * 0.60)
        thick_zone_w = w - tool_zone_w
        if x < tool_zone_w:
            cell_w = tool_zone_w // len(TOOLS)
            return ("tool", TOOLS[x // cell_w])
        else:
            tcell_w = thick_zone_w // len(THICKNESSES)
            idx = (x - tool_zone_w) // tcell_w
            if idx < len(THICKNESSES):
                return ("thickness", list(THICKNESSES.values())[idx])
    return None


# ══════════════════════════════════════════════════════════════════════
#  FINGER STATE DETECTOR
# ══════════════════════════════════════════════════════════════════════

def get_finger_states(landmarks, handedness="Right"):
    """Returns list of 5 ints: [Thumb, Index, Middle, Ring, Pinky]"""
    lm = landmarks
    fingers = []

    # Thumb — compare tip x vs IP joint x (mirrored for right hand)
    if handedness == "Right":
        fingers.append(1 if lm[4].x < lm[3].x else 0)
    else:
        fingers.append(1 if lm[4].x > lm[3].x else 0)

    # Other 4 fingers — tip y vs PIP joint y
    tips = [8, 12, 16, 20]
    pips = [6, 10, 14, 18]
    for tip, pip in zip(tips, pips):
        fingers.append(1 if lm[tip].y < lm[pip].y else 0)

    return fingers


# ══════════════════════════════════════════════════════════════════════
#  MAIN APPLICATION
# ══════════════════════════════════════════════════════════════════════

def main():
    os.makedirs(SAVE_FOLDER, exist_ok=True)

    # ── Camera ───────────────────────────────────────────────────────
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam. Check your camera connection.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    ret, test_frame = cap.read()
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"[INFO] Camera resolution: {W}x{H}")

    # ── MediaPipe hands ───────────────────────────────────────────────
    hands_detector = mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=1,
        min_detection_confidence=0.72,
        min_tracking_confidence=0.65,
    )

    # ── State ─────────────────────────────────────────────────────────
    canvas      = np.zeros((H, W, 3), dtype=np.uint8)
    history     = StrokeHistory(max_undo=25)

    sel_color_idx = 0
    sel_tool      = "Freehand"
    sel_thickness = THICKNESSES["M"]

    prev_x, prev_y  = None, None
    shape_start      = None          # for rect / circle start point
    mode_label       = "HOVER"

    clear_ts = 0.0
    save_ts  = 0.0
    flash_color = None
    flash_until = 0.0

    # ── Window ────────────────────────────────────────────────────────
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, W, H)

    print("[INFO] App started. Press Q or ESC to quit.")

    # ═════════════════════════════════════════════════════════════════
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Frame capture failed.")
            break

        frame = cv2.flip(frame, 1)          # mirror
        rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = hands_detector.process(rgb)

        # ── Keyboard shortcuts ────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('Q'), 27):
            break
        elif key in (ord('c'), ord('C')):
            history.push(canvas)
            canvas = np.zeros((H, W, 3), dtype=np.uint8)
            flash_color = CLEAR_FLASH
            flash_until = time.time() + 0.3
        elif key in (ord('s'), ord('S')):
            _save_canvas(canvas, SAVE_FOLDER)
            flash_color = SAVE_FLASH
            flash_until = time.time() + 0.4
        elif key in (ord('u'), ord('U')):
            prev = history.pop()
            if prev is not None:
                canvas = prev

        hover_pt = None

        if result.multi_hand_landmarks:
            hand_lm  = result.multi_hand_landmarks[0]
            handedness_label = "Right"
            if result.multi_handedness:
                handedness_label = result.multi_handedness[0].classification[0].label

            lm    = hand_lm.landmark
            fingers = get_finger_states(lm, handedness_label)

            # Index fingertip in pixel coords
            ix = int(lm[8].x * W)
            iy = int(lm[8].y * H)

            # ── GESTURE: All fingers up → CLEAR ─────────────────────
            if fingers == [1, 1, 1, 1, 1]:
                mode_label = "CLEAR"
                now = time.time()
                if now - clear_ts > 2.0:
                    history.push(canvas)
                    canvas = np.zeros((H, W, 3), dtype=np.uint8)
                    clear_ts = now
                    flash_color = CLEAR_FLASH
                    flash_until = now + 0.35
                prev_x, prev_y = None, None
                shape_start = None

            # ── GESTURE: Index + Pinky → SAVE ────────────────────────
            elif fingers[1] == 1 and fingers[4] == 1 and fingers[2] == 0 and fingers[3] == 0:
                mode_label = "SAVE"
                now = time.time()
                if now - save_ts > 3.0:
                    _save_canvas(canvas, SAVE_FOLDER)
                    save_ts = now
                    flash_color = SAVE_FLASH
                    flash_until = now + 0.45
                prev_x, prev_y = None, None
                shape_start = None

            # ── GESTURE: Index + Middle → HOVER / UI ─────────────────
            elif fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0:
                mode_label = "HOVER"
                hover_pt = (ix, iy)

                # Snap: only register UI click if finger in dashboard zone
                if iy <= DASH_H:
                    ci = hit_color_row(ix, iy, W)
                    if ci >= 0:
                        sel_color_idx = ci

                    hit = hit_tool_row(ix, iy, W)
                    if hit:
                        kind, val = hit
                        if kind == "tool":
                            sel_tool = val
                        elif kind == "thickness":
                            sel_thickness = val

                prev_x, prev_y = None, None
                shape_start = None

                # Cursor dot
                cv2.circle(frame, (ix, iy), 10, CURSOR_CLR, 2)
                cv2.circle(frame, (ix, iy),  3, CURSOR_CLR, -1)

            # ── GESTURE: Index only → DRAW ────────────────────────────
            elif fingers[1] == 1 and fingers[2] == 0:
                mode_label = "DRAW"

                # Don't draw inside dashboard
                if iy > DASH_H:
                    draw_color = COLOR_VALUES[sel_color_idx]

                    if sel_tool == "Freehand":
                        if prev_x is not None:
                            history.push(canvas)
                            cv2.line(canvas, (prev_x, prev_y), (ix, iy),
                                     draw_color, sel_thickness)
                        prev_x, prev_y = ix, iy
                        shape_start = None

                    elif sel_tool in ("Rectangle", "Circle"):
                        if shape_start is None:
                            shape_start = (ix, iy)
                        # Live preview on a temp canvas
                        preview = canvas.copy()
                        if sel_tool == "Rectangle":
                            cv2.rectangle(preview, shape_start, (ix, iy),
                                          draw_color, sel_thickness)
                        else:
                            r = int(math.hypot(ix - shape_start[0],
                                               iy - shape_start[1]))
                            cv2.circle(preview, shape_start, r,
                                       draw_color, sel_thickness)
                        # Blit preview
                        mask = cv2.cvtColor(preview, cv2.COLOR_BGR2GRAY)
                        _, mask = cv2.threshold(mask, 1, 255, cv2.THRESH_BINARY)
                        frame_bg = cv2.bitwise_and(frame,  frame, mask=cv2.bitwise_not(mask))
                        frame    = cv2.bitwise_or(frame_bg, preview)
                        # Don't update canvas here (only on gesture end)
                        prev_x, prev_y = ix, iy
                else:
                    prev_x, prev_y = None, None

                cv2.circle(frame, (ix, iy), sel_thickness // 2 + 2,
                           COLOR_VALUES[sel_color_idx], 2)

            # ── Any other gesture → idle ──────────────────────────────
            else:
                mode_label = "IDLE"
                # Commit shape when drawing fingers released
                if shape_start and sel_tool in ("Rectangle", "Circle"):
                    history.push(canvas)
                    draw_color = COLOR_VALUES[sel_color_idx]
                    if sel_tool == "Rectangle":
                        cv2.rectangle(canvas, shape_start, (prev_x, prev_y),
                                      draw_color, sel_thickness)
                    else:
                        r = int(math.hypot(prev_x - shape_start[0],
                                           prev_y - shape_start[1]))
                        cv2.circle(canvas, shape_start, r, draw_color, sel_thickness)
                shape_start = None
                prev_x, prev_y = None, None

            # Draw hand skeleton (subtle)
            mp_draw.draw_landmarks(
                frame, hand_lm, mp_hands.HAND_CONNECTIONS,
                mp_draw.DrawingSpec(color=(80, 80, 120), thickness=1, circle_radius=2),
                mp_draw.DrawingSpec(color=(60, 60, 100), thickness=1),
            )

        else:
            mode_label = "NO HAND"
            # Commit dangling shape
            if shape_start and sel_tool in ("Rectangle", "Circle") and prev_x:
                history.push(canvas)
                draw_color = COLOR_VALUES[sel_color_idx]
                if sel_tool == "Rectangle":
                    cv2.rectangle(canvas, shape_start, (prev_x, prev_y),
                                  draw_color, sel_thickness)
                else:
                    r = int(math.hypot(prev_x - shape_start[0],
                                       prev_y - shape_start[1]))
                    cv2.circle(canvas, shape_start, r, draw_color, sel_thickness)
            shape_start = None
            prev_x, prev_y = None, None

        # ── Merge canvas onto frame ───────────────────────────────────
        gray_mask = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
        _, mask   = cv2.threshold(gray_mask, 1, 255, cv2.THRESH_BINARY)
        inv_mask  = cv2.bitwise_not(mask)
        frame_bg  = cv2.bitwise_and(frame, frame, mask=inv_mask)
        frame     = cv2.bitwise_or(frame_bg, canvas)

        # ── Flash overlay ─────────────────────────────────────────────
        if flash_color and time.time() < flash_until:
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, DASH_H), (W, H), flash_color, -1)
            cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)
        else:
            flash_color = None

        # ── Draw dashboard ────────────────────────────────────────────
        draw_dashboard(frame, sel_color_idx, sel_tool, sel_thickness,
                       hover_pt, mode_label)

        cv2.imshow(WINDOW_NAME, frame)

    # ── Cleanup ───────────────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()
    print("[INFO] Application closed cleanly.")


# ══════════════════════════════════════════════════════════════════════
#  SAVE HELPER
# ══════════════════════════════════════════════════════════════════════

def _save_canvas(canvas: np.ndarray, folder: str):
    """Extract painted pixels onto a pure white background and save."""
    white = np.full(canvas.shape, 255, dtype=np.uint8)
    gray  = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)
    inv = cv2.bitwise_not(mask)
    white_bg  = cv2.bitwise_and(white,  white,  mask=inv)
    drawing   = cv2.bitwise_and(canvas, canvas, mask=mask)
    result    = cv2.bitwise_or(white_bg, drawing)

    ts   = time.strftime("%Y%m%d_%H%M%S")
    path = os.path.join(folder, f"note_{ts}.png")
    cv2.imwrite(path, result)
    print(f"[SAVED] → {path}")


# ══════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    main()