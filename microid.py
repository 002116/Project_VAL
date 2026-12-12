#!/usr/bin/env python3
"""
Hold-to-identify live ID tool.
Phone camera stream -> laptop -> CLIP zero-shot classifier.
Hold SPACE to identify. Low-confidence frames are saved to the HDD for review.
Press Q in the video window to quit.
"""
import json
import os
import time

import cv2
import pygame
import torch
import open_clip
from PIL import Image
from pynput import keyboard

# ---------------- SETTINGS (edit these) ----------------
STREAM_URL = "http://192.168.1.50:8080/video"   # from your phone app
REVIEW_DIR = "/media/kali/MYHDD/review"          # folder on the external HDD
LABELS_FILE = "labels.txt"                       # your list of things to identify
THRESHOLD = 0.45                                 # below this = unknown -> review
SAVE_EVERY = 2.0                                 # seconds between saves while holding
HOLD_KEY = keyboard.Key.space
NEGATIVE_LABELS = {"Empty field"}                # "nothing here", never saved
ALARM_FILE = "alarm.mp3"                         # your alarm sound (mp3)
ALARM_COOLDOWN = 3.0                             # min seconds between alarms
START_VOLUME = 0.5                               # 0.0 to 1.0
VOLUME_STEP = 0.1
# -------------------------------------------------------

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


def put_text(img, text, y, color):
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
    cv2.putText(img, text, (15, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)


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

    try:
        os.makedirs(REVIEW_DIR, exist_ok=True)
    except OSError as e:
        print(f"WARNING: cannot use {REVIEW_DIR}: {e}\nUnknowns will NOT be saved.")

    volume = START_VOLUME
    muted = False
    alarm_ok = False
    last_alarm = 0.0
    try:
        pygame.mixer.init()
        pygame.mixer.music.load(ALARM_FILE)
        pygame.mixer.music.set_volume(volume)
        alarm_ok = True
    except Exception as e:
        print(f"WARNING: alarm disabled ({e})")

    cap = cv2.VideoCapture(STREAM_URL)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        print("Could not open the phone stream. Check STREAM_URL and Wi-Fi.")
        return

    keyboard.Listener(on_press=on_press, on_release=on_release).start()
    print("Ready. Hold SPACE to identify. In the video window: +/- volume, M mute, T test alarm, Q quit.")

    last_save = 0.0
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Lost stream, retrying...")
            time.sleep(1)
            cap.release()
            cap = cv2.VideoCapture(STREAM_URL)
            continue

        shown = frame.copy()

        if is_held():
            top = classify(frame)
            name, conf = top[0]
            if name in NEGATIVE_LABELS:
                put_text(shown, "Nothing in view", 35, (200, 200, 200))
            elif conf >= THRESHOLD:
                put_text(shown, f"{name} ({conf:.0%})", 35, (0, 255, 0))
            else:
                put_text(shown, "UNKNOWN - saved for review", 35, (0, 165, 255))
                if (alarm_ok and not pygame.mixer.music.get_busy()
                        and time.time() - last_alarm >= ALARM_COOLDOWN):
                    last_alarm = time.time()
                    pygame.mixer.music.play()
                if time.time() - last_save >= SAVE_EVERY:
                    last_save = time.time()
                    stamp = time.strftime("%Y%m%d_%H%M%S")
                    try:
                        cv2.imwrite(os.path.join(REVIEW_DIR, f"{stamp}.jpg"), frame)
                        with open(os.path.join(REVIEW_DIR, f"{stamp}.json"), "w") as f:
                            json.dump({"time": stamp, "guesses": top}, f, indent=2)
                    except OSError as e:
                        print("Save failed:", e)
            for i, (n, c) in enumerate(top):
                put_text(shown, f"{n}: {c:.0%}", 70 + 30 * i, (255, 255, 255))
        else:
            put_text(shown, "Hold SPACE to identify", 35, (255, 255, 255))

        vol_text = "Vol: MUTED" if muted else f"Vol: {int(volume * 100)}%"
        if not alarm_ok:
            vol_text = "Alarm disabled"
        put_text(shown, vol_text, shown.shape[0] - 15, (255, 255, 0))

        cv2.imshow("MicroID", shown)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("+"), ord("=")):
            volume = min(1.0, volume + VOLUME_STEP)
        elif key in (ord("-"), ord("_")):
            volume = max(0.0, volume - VOLUME_STEP)
        elif key == ord("m"):
            muted = not muted
        elif key == ord("t") and alarm_ok:
            pygame.mixer.music.play()
        if alarm_ok:
            pygame.mixer.music.set_volume(0.0 if muted else volume)

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
