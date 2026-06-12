"""
Air Keyboard v2
- Both hands supported simultaneously
- Virtual CLOSE button (pinch to exit)
- Keyboard sits at the very bottom — face fully visible above
- Clean, high-contrast UI
"""

import cv2
import mediapipe as mp
import numpy as np
import time
import argparse
import urllib.request
import os
import sys

from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

# ── Model ─────────────────────────────────────────────────────────────────────
MODEL_URL  = ("https://storage.googleapis.com/mediapipe-models/"
              "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "hand_landmarker.task")

IDX_THUMB = 4
IDX_INDEX = 8

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (0,17),(13,17),(17,18),(18,19),(19,20),
]

# ── Keyboard layout ───────────────────────────────────────────────────────────
ROWS = [
    ["Q","W","E","R","T","Y","U","I","O","P"],
    ["A","S","D","F","G","H","J","K","L"],
    ["Z","X","C","V","B","N","M"],
    ["SPACE","BACK","CLEAR"],
]

# Key sizing  — keyboard spans bottom ~280 px of a 720-tall frame
KEY_W   = 84     # normal key width
KEY_H   = 62     # key height
KEY_GAP = 6      # gap between keys
KB_Y    = 290    # top of keyboard row-0 — raised so fingers stay in detection zone

SPECIAL_W = {"SPACE": 290, "BACK": 155, "CLEAR": 155}

PINCH_NORM   = 0.055   # normalised pinch threshold
COOLDOWN     = 0.45    # seconds per key before it can fire again
FLASH_FRAMES = 8

# ── Colour palette (BGR) ──────────────────────────────────────────────────────
COL = {
    "bg_dark"   : ( 12,  14,  20),
    "key_idle"  : ( 38,  42,  58),
    "key_hover" : ( 30, 120, 210),
    "key_press" : ( 35, 195,  75),
    "border"    : ( 65,  70,  90),
    "border_h"  : ( 50, 150, 240),
    "label"     : (220, 222, 230),
    "label_act" : (  8,   8,  12),
    "text_bg"   : ( 15,  17,  25),
    "cursor"    : (  0, 210, 155),
    "finger_l"  : (  0, 230, 255),   # left  hand — cyan
    "finger_r"  : (255, 160,  20),   # right hand — amber
    "pinch"     : ( 30, 255,  90),
    "close_idle": ( 40,  40, 180),
    "close_hov" : ( 40,  80, 230),
    "close_prs" : ( 30,  30, 220),
}


# ── Model download ────────────────────────────────────────────────────────────
def _ensure_model():
    if os.path.exists(MODEL_PATH):
        return
    print("Downloading hand landmarker model (~25 MB)...")
    try:
        def _prog(blk, bsz, total):
            pct = min(blk * bsz * 100 // total, 100)
            print(f"\r  {pct}%", end="", flush=True)
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH, _prog)
        print("\r  Done.                  ")
    except Exception as e:
        print(f"\nDownload failed: {e}\nSave manually:\n  {MODEL_URL}\n-> {MODEL_PATH}")
        sys.exit(1)


# ── Build keyboard key list ───────────────────────────────────────────────────
def _build_keys(W):
    keys = []
    for r, row in enumerate(ROWS):
        y = KB_Y + r * (KEY_H + KEY_GAP)
        if r < 3:
            rw  = len(row) * KEY_W + (len(row)-1) * KEY_GAP
            x0  = (W - rw) // 2
            for c, lbl in enumerate(row):
                keys.append({"label": lbl,
                              "x": x0 + c*(KEY_W+KEY_GAP), "y": y,
                              "w": KEY_W, "h": KEY_H, "kind": "key"})
        else:
            ws      = [SPECIAL_W[k] for k in row]
            total_w = sum(ws) + KEY_GAP*(len(row)-1)
            cx      = (W - total_w) // 2
            for lbl, w in zip(row, ws):
                keys.append({"label": lbl, "x": cx, "y": y,
                              "w": w, "h": KEY_H, "kind": "key"})
                cx += w + KEY_GAP
    return keys


# ── Build close button ────────────────────────────────────────────────────────
def _close_btn(W):
    w, h = 100, 46
    return {"label": "CLOSE", "x": W - w - 14, "y": 14,
            "w": w, "h": h, "kind": "close"}


# ── Rounded-rectangle helper ──────────────────────────────────────────────────
def _rrect(dst, x, y, w, h, r, color, thick=-1):
    r = min(r, w//2, h//2)
    if thick == -1:
        cv2.rectangle(dst, (x+r, y),   (x+w-r, y+h),   color, -1)
        cv2.rectangle(dst, (x,   y+r), (x+w,   y+h-r), color, -1)
        for cx, cy in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
            cv2.circle(dst, (cx,cy), r, color, -1)
    else:
        for cx, cy in [(x+r,y+r),(x+w-r,y+r),(x+r,y+h-r),(x+w-r,y+h-r)]:
            cv2.ellipse(dst,(cx,cy),(r,r),0,0,360,color,thick)
        cv2.rectangle(dst,(x+r,y),(x+w-r,y),color,thick)
        cv2.rectangle(dst,(x+r,y+h),(x+w-r,y+h),color,thick)
        cv2.rectangle(dst,(x,y+r),(x,y+h-r),color,thick)
        cv2.rectangle(dst,(x+w,y+r),(x+w,y+h-r),color,thick)


# ── Draw a single button / key ────────────────────────────────────────────────
def _draw_button(dst, btn, state, font):
    x, y, w, h = btn["x"], btn["y"], btn["w"], btn["h"]
    lbl  = btn["label"]
    kind = btn["kind"]

    if kind == "close":
        bg  = COL["close_prs"] if state=="press" else \
              COL["close_hov"] if state=="hover" else COL["close_idle"]
        brd = (120, 120, 220)
    else:
        bg  = COL["key_press"] if state=="press" else \
              COL["key_hover"] if state=="hover" else COL["key_idle"]
        brd = COL["border_h"]  if state in ("press","hover") else COL["border"]

    _rrect(dst, x, y, w, h, 10, bg)
    _rrect(dst, x, y, w, h, 10, brd, 1)

    is_active = state in ("press","hover")
    col   = COL["label_act"] if (is_active and kind!="close") else COL["label"]
    scale = 0.50 if lbl in SPECIAL_W else (0.52 if kind=="close" else 0.62)
    thick = 2
    (tw, th), _ = cv2.getTextSize(lbl, font, scale, thick)
    cv2.putText(dst, lbl, (x+(w-tw)//2, y+(h+th)//2),
                font, scale, col, thick, cv2.LINE_AA)


# ── Draw full keyboard + close button ────────────────────────────────────────
def _draw_ui(frame, keys, close_btn, hover_lbl, pressed_lbl):
    ov   = frame.copy()
    font = cv2.FONT_HERSHEY_SIMPLEX

    all_btns = keys + [close_btn]
    for btn in all_btns:
        lbl   = btn["label"]
        state = ("press" if lbl == pressed_lbl else
                 "hover" if lbl == hover_lbl   else "idle")
        _draw_button(ov, btn, state, font)

    cv2.addWeighted(ov, 0.82, frame, 0.18, 0, frame)

    # Re-draw text on top (stays crisp after blend)
    for btn in all_btns:
        lbl   = btn["label"]
        x, y, w, h = btn["x"], btn["y"], btn["w"], btn["h"]
        state = ("press" if lbl == pressed_lbl else
                 "hover" if lbl == hover_lbl   else "idle")
        is_active = state in ("press","hover")
        kind  = btn["kind"]
        col   = COL["label_act"] if (is_active and kind!="close") else COL["label"]
        scale = 0.50 if lbl in SPECIAL_W else (0.52 if kind=="close" else 0.62)
        thick = 2
        (tw, th), _ = cv2.getTextSize(lbl, font, scale, thick)
        cv2.putText(frame, lbl, (x+(w-tw)//2, y+(h+th)//2),
                    font, scale, col, thick, cv2.LINE_AA)


# ── Top text bar ──────────────────────────────────────────────────────────────
def _draw_text_bar(frame, text, W):
    cv2.rectangle(frame, (0,0), (W, 72), COL["text_bg"], -1)
    cv2.line(frame, (0, 72), (W, 72), (50, 55, 75), 2)
    cv2.putText(frame, "AIR KEYBOARD",
                (16, 25), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (80, 82, 110), 1, cv2.LINE_AA)
    disp = ("..." + text[-50:]) if len(text) > 50 else text
    cv2.putText(frame, disp + "|",
                (16, 60), cv2.FONT_HERSHEY_SIMPLEX,
                0.90, COL["cursor"], 2, cv2.LINE_AA)


# ── Bottom hint bar ───────────────────────────────────────────────────────────
def _draw_hint(frame, H, W, n_hands):
    cv2.rectangle(frame, (0, H-26), (W, H), (8, 8, 14), -1)
    if n_hands == 0:
        msg = "Show your hand(s) to the camera"
    else:
        msg = f"{n_hands} hand{'s' if n_hands>1 else ''} detected  |  Hover over key then Pinch to type  |  Pinch CLOSE to exit"
    cv2.putText(frame, msg, (10, H-8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                (110, 115, 130), 1, cv2.LINE_AA)


# ── Draw hand skeleton ────────────────────────────────────────────────────────
def _draw_hand(frame, landmarks, W, H, hand_side):
    pts = [(int(lm.x*W), int(lm.y*H)) for lm in landmarks]
    line_col = (70, 170, 70)
    for s, e in HAND_CONNECTIONS:
        cv2.line(frame, pts[s], pts[e], line_col, 1, cv2.LINE_AA)
    for i, pt in enumerate(pts):
        r = 5 if i in (4,8,12,16,20) else 3
        cv2.circle(frame, pt, r, (60,185,60), -1)


# ── Cooldown arc around fingertip ─────────────────────────────────────────────
def _draw_cooldown(frame, cx, cy, elapsed, cooldown):
    ratio = min(elapsed / cooldown, 1.0)
    if ratio < 1.0:
        cv2.ellipse(frame, (cx,cy), (18,18), -90, 0, int(360*ratio),
                    (100,100,240), 2, cv2.LINE_AA)


# ── Hit-test any button ───────────────────────────────────────────────────────
def _hit(btn_list, fx, fy):
    for b in btn_list:
        if b["x"] < fx < b["x"]+b["w"] and b["y"] < fy < b["y"]+b["h"]:
            return b["label"]
    return None


# ── Main ──────────────────────────────────────────────────────────────────────
def main(camera_index=0):
    _ensure_model()

    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.IMAGE,
        num_hands=2,
        min_hand_detection_confidence=0.72,
        min_hand_presence_confidence=0.72,
        min_tracking_confidence=0.72,
    )
    detector = mp_vision.HandLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)

    ret, probe = cap.read()
    FH, FW = probe.shape[:2] if ret else (720, 1280)

    keys      = _build_keys(FW)
    close_btn = _close_btn(FW)
    all_btns  = keys + [close_btn]

    typed_text   = ""
    key_cooldown = {}     # label -> last_press_time (per-key cooldown)
    pressed_lbl  = None
    flash_cnt    = 0
    frame_count  = 0      # skip WND_PROP_VISIBLE check on first few frames

    print("Air Keyboard v2 ready.")
    print("-> Show one or both hands to the camera")
    print("-> Hover index finger over a key, then Pinch to type")
    print("-> Pinch the CLOSE button or press ESC to quit\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        frame_count += 1
        frame = cv2.flip(frame, 1)
        H, W  = frame.shape[:2]

        # Darken keyboard zone so keys pop
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, KB_Y-18), (W, H), (6, 7, 12), -1)
        cv2.addWeighted(overlay, 0.52, frame, 0.48, 0, frame)

        # Also dim top-right area for close button legibility
        cv2.rectangle(overlay, (W-130, 0), (W, 76), (6, 7, 12), -1)
        cv2.addWeighted(overlay, 0.52, frame, 0.48, 0, frame)

        # Run hand detection
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB,
                          data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = detector.detect(mp_img)

        n_hands      = len(result.hand_landmarks)
        hover_labels = []   # one per hand
        should_close = False

        for h_idx, lm_list in enumerate(result.hand_landmarks):
            hand_info   = result.handedness[h_idx][0]
            hand_side   = hand_info.category_name          # "Left" / "Right"
            finger_col  = COL["finger_l"] if hand_side=="Left" else COL["finger_r"]

            _draw_hand(frame, lm_list, W, H, hand_side)

            ix = int(lm_list[IDX_INDEX].x * W)
            iy = int(lm_list[IDX_INDEX].y * H)
            tx = int(lm_list[IDX_THUMB].x  * W)
            ty = int(lm_list[IDX_THUMB].y  * H)

            ni, ti   = lm_list[IDX_INDEX], lm_list[IDX_THUMB]
            p_dist   = ((ni.x-ti.x)**2 + (ni.y-ti.y)**2)**0.5
            pinching = p_dist < PINCH_NORM

            hovered  = _hit(all_btns, ix, iy)
            hover_labels.append(hovered)

            # Fingertip dot
            tip_c = COL["pinch"] if pinching else finger_col
            cv2.circle(frame, (ix,iy), 14, tip_c, -1)
            cv2.circle(frame, (ix,iy), 14, (240,240,240), 1)

            if pinching:
                mx, my = (ix+tx)//2, (iy+ty)//2
                cv2.line(frame, (ix,iy),(tx,ty), COL["pinch"], 2, cv2.LINE_AA)
                cv2.circle(frame, (mx,my), 7, COL["pinch"], -1)
            else:
                cv2.circle(frame, (tx,ty), 8, finger_col, -1)

            # Cooldown arc (show near keyboard zone only)
            if iy > KB_Y - 60:
                now_cd = time.time()
                last_t = key_cooldown.get(hovered, 0) if hovered else 0
                _draw_cooldown(frame, ix, iy, now_cd - last_t, COOLDOWN)

            # Press logic
            if pinching and hovered:
                now = time.time()
                if hovered == "CLOSE":
                    should_close = True
                elif (now - key_cooldown.get(hovered, 0)) > COOLDOWN:
                    key_cooldown[hovered] = now
                    pressed_lbl = hovered
                    flash_cnt   = FLASH_FRAMES
                    if   hovered == "SPACE": typed_text += " "
                    elif hovered == "BACK":  typed_text  = typed_text[:-1]
                    elif hovered == "CLEAR": typed_text  = ""
                    else:                    typed_text += hovered

        # Determine which key shows hover state (first hovered wins for display)
        active_hover = next((h for h in hover_labels if h), None)

        # Flash decay
        current_press = pressed_lbl if flash_cnt > 0 else None
        if flash_cnt > 0:
            flash_cnt -= 1
        else:
            pressed_lbl = None

        # Render
        _draw_ui(frame, keys, close_btn, active_hover, current_press)
        _draw_text_bar(frame, typed_text, W)
        _draw_hint(frame, H, W, n_hands)

        cv2.imshow("Air Keyboard", frame)

        # Exit conditions
        if should_close:
            break
        if (cv2.waitKey(1) & 0xFF) == 27:     # ESC key
            break
        if frame_count > 10 and cv2.getWindowProperty("Air Keyboard", cv2.WND_PROP_VISIBLE) < 1:
            break                               # title-bar X clicked

    cap.release()
    cv2.destroyAllWindows()
    detector.close()
    if typed_text:
        print(f"\nFinal text: {typed_text}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Air Keyboard v2 — type in the air with both hands")
    ap.add_argument("--camera", type=int, default=0,
                    help="Camera device index (default: 0)")
    main(camera_index=ap.parse_args().camera)
