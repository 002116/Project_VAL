#!/usr/bin/env python3
"""
Project Val - hold-to-identify live classifier.

Phone camera stream -> laptop -> CLIP zero-shot classifier.

Hold SPACE for SCAN_SECONDS (default 10). During that time every frame is
classified and the most frequent answer wins. When the scan ends it stops,
shows the conclusion on screen, plays a sound, and:
  - IDENTIFIED: saves a picture with the name written on it to this computer
  - NOT IDENTIFIED: saves the best frame to the review drive and plays the alarm

Keys (click the video window first for these):
  + / -  volume    M  mute    T  test alarm sound    Y  test success sound    Q  quit
"""
import json
import os
import re
import time
from collections import Counter, defaultdict

import cv2
import pygame
import torch
import open_clip
from PIL import Image
from pynput import keyboard

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ---------------- SETTINGS (edit these) ----------------
STREAM_URL = "http://192.168.1.50:8080/video"      # from your phone app
REVIEW_DIR = "/media/kali/MYHDD/review"             # external HDD folder for unknowns
LOCAL_SAVE_DIR = os.path.expanduser("~/project_val/identified")   # identified pictures
LOCAL_UNKNOWN_DIR = os.path.expanduser("~/project_val/unknown")   # used if the HDD is missing
LABELS_FILE = os.path.join(BASE_DIR, "labels.txt")

SCAN_SECONDS = 10          # how long to hold SPACE
RESULT_SECONDS = 6         # how long the conclusion stays on screen
THRESHOLD = 0.45           # winner's average confidence must be at least this
MIN_AGREEMENT = 0.40       # winner must top at least this share of frames
HOLD_KEY = keyboard.Key.space
NEGATIVE_LABELS = {"Empty field"}   # "nothing here" labels

SUCCESS_SOUND = os.path.join(BASE_DIR, "success.mp3")   # played when identified
ALARM_SOUND = os.path.join(BASE_DIR, "alarm.mp3")       # played when NOT identified
START_VOLUME = 0.5         # 0.0 to 1.0
VOLUME_STEP = 0.1
# -------------------------------------------------------

FONT = cv2.FONT_HERSHEY_SIMPLEX
GREEN = (0, 255, 0)
ORANGE = (0, 165, 255)
WHITE = (255, 255, 255)
YELLOW = (255, 255, 0)
GREY = (200, 200, 200)

pressed = False
t_release = 0.0


def on_press(key):
    global pressed
    if key == HOLD_KEY:
        pressed = True


def on_release(key):
    global pressed, t_release
    if key == HOLD_KEY:
        pressed = False
        t_release = time.time()


def is_held():
    # small grace period smooths over key auto-repeat flicker
    return pressed or (time.time() - t_release) < 0.1


def load_labels(path):
    names, prompts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            name, _, prompt = line.partition("|")
            names.append(name.strip())
            prompts.append(prompt.strip() or name.strip())
    return names, prompts


def put_text(img, text, y, color, scale=0.8):
    cv2.putText(img, text, (15, y), FONT, scale, (0, 0, 0), 4)
    cv2.putText(img, text, (15, y), FONT, scale, color, 2)


def draw_banner(img, lines, color):
    """Dark banner at the top; first line in `color`, the rest in white."""
    w = img.shape[1]
    cv2.rectangle(img, (0, 0), (w, 25 + 35 * len(lines)), (0, 0, 0), -1)
    for i, text in enumerate(lines):
        put_text(img, text, 35 + 35 * i, color if i == 0 else WHITE, 0.8 if i == 0 else 0.65)


def safe_name(name):
    return re.sub(r"[^A-Za-z0-9_-]+", "_", name).strip("_") or "object"


def save_identified(frame, name, conf):
    """Save a picture with the name written on it, on this computer."""
    try:
        os.makedirs(LOCAL_SAVE_DIR, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        img = frame.copy()
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w, 60), (0, 0, 0), -1)
        cv2.putText(img, f"{name} ({conf:.0%})", (15, 42), FONT, 1.1, GREEN, 3)
        cv2.rectangle(img, (0, h - 40), (w, h), (0, 0, 0), -1)
        cv2.putText(img, f"Project Val  {time.strftime('%Y-%m-%d %H:%M:%S')}",
                    (15, h - 12), FONT, 0.7, WHITE, 2)
        path = os.path.join(LOCAL_SAVE_DIR, f"{stamp}_{safe_name(name)}.jpg")
        if cv2.imwrite(path, img):
            return path
    except OSError as e:
        print("Save failed:", e)
    return None


def save_unknown(frame, info):
    """Save the best frame (clean) plus a JSON of the vote tally for review."""
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for folder in (REVIEW_DIR, LOCAL_UNKNOWN_DIR):
        try:
            os.makedirs(folder, exist_ok=True)
            img_path = os.path.join(folder, f"{stamp}.jpg")
            if not cv2.imwrite(img_path, frame):
                continue
            with open(os.path.join(folder, f"{stamp}.json"), "w") as f:
                json.dump(info, f, indent=2)
            return img_path
        except OSError as e:
            print(f"Could not save to {folder}: {e}")
    return None


def conclude(votes, conf_sum, best, n):
    """Most frequent top answer wins; then check it is trustworthy."""
    name, count = votes.most_common(1)[0]
    share = count / n
    avg = conf_sum[name] / count
    if name in NEGATIVE_LABELS:
        kind = "nothing"
    elif share >= MIN_AGREEMENT and avg >= THRESHOLD:
        kind = "identified"
    else:
        kind = "unknown"
    return {"kind": kind, "name": name, "share": share, "avg": avg,
            "frame": best[name][1], "votes": dict(votes), "frames": n}


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Using device:", device)

    print("Loading model (first run downloads ~600 MB)...")
    model, _, preprocess = open_clip.create_model_and_transforms(
        "ViT-B-32", pretrained="laion2b_s34b_b79k"
    )
    model = model.to(device).eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")

    names, prompts = load_labels(LABELS_FILE)
    print(f"Loaded {len(names)} labels")
    with torch.no_grad():
        text_feat = model.encode_text(tokenizer(prompts).to(device))
        text_feat /= text_feat.norm(dim=-1, keepdim=True)

    def classify(frame_bgr):
        img = Image.fromarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        x = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            f = model.encode_image(x)
            f /= f.norm(dim=-1, keepdim=True)
            probs = (100.0 * f @ text_feat.T).softmax(dim=-1)[0]
        vals, idxs = probs.topk(min(3, len(names)))
        return [(names[i], float(v)) for v, i in zip(vals.tolist(), idxs.tolist())]

    # ---- audio ----
    volume = START_VOLUME
    muted = False
    sound_ok = False
    try:
        pygame.mixer.init()
        sound_ok = True
    except Exception as e:
        print(f"WARNING: audio disabled ({e})")
    for path in (SUCCESS_SOUND, ALARM_SOUND):
        if sound_ok and not os.path.exists(path):
            print(f"WARNING: sound file not found: {path}")

    def play(path):
        if not sound_ok:
            return
        try:
            pygame.mixer.music.load(path)
            pygame.mixer.music.set_volume(0.0 if muted else volume)
            pygame.mixer.music.play()
        except Exception as e:
            print(f"Could not play {os.path.basename(path)}: {e}")

    # ---- camera ----
    cap = cv2.VideoCapture(STREAM_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("Could not open the phone stream. Check STREAM_URL and Wi-Fi.")
        return

    keyboard.Listener(on_press=on_press, on_release=on_release).start()
    print(f"Ready. Hold SPACE for {SCAN_SECONDS} seconds to identify.")
    print("In the video window: +/- volume, M mute, T test alarm, Y test success sound, Q quit.")

    state = "idle"          # idle -> scanning -> result -> idle
    need_release = False    # must let go of SPACE after a result before scanning again
    scan_start = 0.0
    result_until = 0.0
    notice, notice_until = "", 0.0
    banner_lines, banner_color = [], WHITE
    votes, conf_sum, best, n_frames = Counter(), defaultdict(float), {}, 0

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost stream, retrying...")
            time.sleep(1)
            cap.release()
            cap = cv2.VideoCapture(STREAM_URL)
            continue

        shown = frame.copy()
        h, w = shown.shape[:2]
        held = is_held()
        now = time.time()

        # ---------- idle ----------
        if state == "idle":
            if not held:
                need_release = False
            if held and not need_release:
                state = "scanning"
                scan_start = now
                votes, conf_sum, best, n_frames = Counter(), defaultdict(float), {}, 0
            elif now < notice_until:
                put_text(shown, notice, 35, ORANGE, 0.7)
            else:
                put_text(shown, f"Hold SPACE for {SCAN_SECONDS} s to identify", 35, WHITE)

        # ---------- scanning ----------
        if state == "scanning":
            if not held:
                state = "idle"
                notice = f"Scan cancelled - keep holding SPACE for {SCAN_SECONDS} s"
                notice_until = time.time() + 3
                put_text(shown, notice, 35, ORANGE, 0.7)
            else:
                name, conf = classify(frame)[0]
                votes[name] += 1
                conf_sum[name] += conf
                n_frames += 1
                if name not in best or conf > best[name][0]:
                    best[name] = (conf, frame.copy())

                elapsed = time.time() - scan_start
                lead, lead_n = votes.most_common(1)[0]
                put_text(shown, f"Scanning... {max(0.0, SCAN_SECONDS - elapsed):.0f}s left", 35, YELLOW)
                put_text(shown, f"Leading: {lead} ({lead_n / n_frames:.0%})", 70, WHITE, 0.7)
                frac = min(1.0, elapsed / SCAN_SECONDS)
                cv2.rectangle(shown, (15, h - 75), (w - 15, h - 55), (0, 0, 0), -1)
                cv2.rectangle(shown, (17, h - 73), (17 + int((w - 34) * frac), h - 57), YELLOW, -1)

                if elapsed >= SCAN_SECONDS:
                    res = conclude(votes, conf_sum, best, n_frames)
                    detail = f"{res['share']:.0%} of frames, avg confidence {res['avg']:.0%}"
                    if res["kind"] == "identified":
                        path = save_identified(res["frame"], res["name"], res["avg"])
                        play(SUCCESS_SOUND)
                        banner_color = GREEN
                        banner_lines = [
                            f"IDENTIFIED: {res['name']}", detail,
                            f"Picture saved: {os.path.basename(path)}" if path
                            else "WARNING: could not save the picture",
                        ]
                    elif res["kind"] == "unknown":
                        info = {"time": time.strftime("%Y%m%d_%H%M%S"),
                                "frames_scanned": res["frames"], "votes": res["votes"],
                                "leading_guess": res["name"],
                                "share": round(res["share"], 3),
                                "avg_confidence": round(res["avg"], 3)}
                        path = save_unknown(res["frame"], info)
                        play(ALARM_SOUND)
                        banner_color = ORANGE
                        banner_lines = [
                            "NOT IDENTIFIED", f"Best guess: {res['name']} - {detail}",
                            f"Sent for review: {os.path.basename(path)}" if path
                            else "WARNING: could not save for review",
                        ]
                    else:
                        play(ALARM_SOUND)
                        banner_color = GREY
                        banner_lines = ["NO SAMPLE DETECTED", "The field of view looked empty."]
                    state = "result"
                    result_until = time.time() + RESULT_SECONDS
                    need_release = True

        # ---------- result ----------
        if state == "result":
            draw_banner(shown, banner_lines, banner_color)
            if time.time() >= result_until:
                state = "idle"

        # ---------- volume overlay ----------
        vol_text = "Vol: MUTED" if muted else f"Vol: {int(volume * 100)}%"
        if not sound_ok:
            vol_text = "Audio disabled"
        put_text(shown, vol_text, h - 15, YELLOW, 0.7)

        cv2.imshow("Project Val", shown)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("+"), ord("=")):
            volume = min(1.0, volume + VOLUME_STEP)
        elif key in (ord("-"), ord("_")):
            volume = max(0.0, volume - VOLUME_STEP)
        elif key == ord("m"):
            muted = not muted
        elif key == ord("t"):
            play(ALARM_SOUND)
        elif key == ord("y"):
            play(SUCCESS_SOUND)
        if sound_ok:
            pygame.mixer.music.set_volume(0.0 if muted else volume)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
