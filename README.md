# Project Val

A hold-to-identify live classifier for microscope, plant, and animal images.
Your **phone** is the camera, your **Kali Linux laptop** runs the model, identified subjects are saved as named pictures on the laptop, and anything it can't identify is sent to an **external drive** for human review.

## How it works

1. The phone streams live video over Wi-Fi (or USB) to the laptop.
2. **Hold SPACE for 10 seconds.** During that time every frame is classified against the labels in `labels.txt` (CLIP model, zero-shot, no training needed).
3. After 10 seconds it **stops scanning**, and the answer that came up most often wins.
4. The conclusion appears on screen and a sound plays:
   - **Identified:** the success sound plays, and a picture with the name written on it is saved on the laptop.
   - **Not identified:** the alarm plays, and the best frame is saved to the external drive for review.
   - **No sample detected:** the alarm plays and nothing is saved (the view was empty).
5. Let go of SPACE and hold it again to start a new scan. Releasing early cancels the scan.

A result counts as **identified** only if the winning answer topped at least 40% of the frames **and** its average confidence is at least 45%. Both numbers can be changed in the settings.

## Limitations (please read)

- This tool gives **suggestions, not diagnoses**. It is not a substitute for lab identification.
- Viruses cannot be seen with an optical microscope, so they can't be identified this way.
- Bacteria generally need staining, culture, or DNA tests to identify reliably. Expect this tool to recognize only broad **shapes and categories** (rods, cocci, yeast, diatoms, pollen, and similar).
- Plants and animals are the most reliable use case.
- Accuracy improves a lot if you fine-tune on your own reviewed images.

## Requirements

- Kali Linux, **X11 session** (global hold-key detection does not work on Wayland)
- Python 3.9+
- About 3 GB free disk space (PyTorch plus model download)
- Internet on the first run (the model, about 600 MB, is downloaded once)
- A phone with a camera-streaming app: **IP Webcam** (Android) or **DroidCam** (Android/iOS)
- Optional: NVIDIA GPU (4 GB VRAM is enough). It runs on CPU too, just slower.

## Installation (Kali Linux)

### 1. System packages

```bash
sudo apt update
sudo apt install -y python3-venv python3-full python3-pip
```

> If `apt update` prints an error about an unrelated third-party repository (for example `pkg.cloudflareclient.com`), it is harmless for this project. Make sure the `apt install` line still runs, because chained `&&` commands stop at the first failure.

### 2. Project folder and virtual environment

Kali blocks system-wide `pip install` ("externally-managed-environment"), so use a virtual environment:

```bash
mkdir -p ~/project_val && cd ~/project_val
python3 -m venv venv
source venv/bin/activate
```

Your prompt should now start with `(venv)`.

### 3. Python dependencies

```bash
pip install torch torchvision open_clip_torch opencv-python pillow pynput pygame-ce
```

The PyTorch download is large, so this can take a while.

### 4. Add the project files

Copy these into `~/project_val`:

- `project_val.py`
- `labels.txt`
- `success.mp3` (sound for "identified")
- `alarm.mp3` (sound for "not identified")

### 5. Optional: check your GPU

```bash
nvidia-smi
```

If this prints a table, the GPU is used automatically. If not, the script falls back to the CPU. To enable the GPU on Kali: `sudo apt install nvidia-driver nvidia-cuda-toolkit`, then reboot.

## Sound files

| File | Played when |
| --- | --- |
| `success.mp3` | A subject is identified |
| `alarm.mp3` | A subject is not identified (or nothing is in view) |

- Use **`.mp3`** files, named exactly as above, in the **same folder as `project_val.py`**.
- Short clips of 1 to 3 seconds work best.
- To use different names or formats (`.wav` and `.ogg` also work), change `SUCCESS_SOUND` and `ALARM_SOUND` in the settings.

## Phone setup

**Android (IP Webcam):**

1. Install **IP Webcam** from the Play Store.
2. Connect the phone and laptop to the same Wi-Fi, or join the phone's hotspot from the laptop.
3. Open the app and tap **Start server**. It shows an address such as `http://192.168.1.50:8080`.
4. On the laptop, open `http://192.168.1.50:8080/video` in a browser to confirm you see the camera.

**DroidCam (Android/iOS):** the stream address is usually `http://PHONE_IP:4747/video`.

Mount the phone so its camera looks into the microscope eyepiece.

## External drive for review images

1. Plug in the drive and find its mount point:

   ```bash
   lsblk
   ```

   Drives usually mount at `/media/<your-username>/<DRIVE-NAME>`.

2. Create a folder for unknown images, for example:

   ```bash
   mkdir -p "/media/<your-username>/<DRIVE-NAME>/review"
   ```

If the drive isn't connected, unknown images are saved to `~/project_val/unknown` instead, so nothing is lost.

## Configuration

Open `project_val.py` in a text editor (`nano project_val.py`) and edit the settings block at the top:

| Setting | Meaning |
| --- | --- |
| `STREAM_URL` | Phone stream address plus `/video` |
| `REVIEW_DIR` | Folder on the external drive for unknown images |
| `LOCAL_SAVE_DIR` | Where identified pictures are saved (default `~/project_val/identified`) |
| `LABELS_FILE` | List of things the model can identify |
| `SCAN_SECONDS` | How long to hold SPACE (default `10`) |
| `RESULT_SECONDS` | How long the conclusion stays on screen (default `6`) |
| `THRESHOLD` | Minimum average confidence of the winning answer (default `0.45`) |
| `MIN_AGREEMENT` | Minimum share of frames the winner must top (default `0.40`) |
| `SUCCESS_SOUND` / `ALARM_SOUND` | Sound files |
| `START_VOLUME` | Starting volume, 0.0 to 1.0 |

## Running

```bash
cd ~/project_val
source venv/bin/activate
python project_val.py
```

The first run downloads the model, so it takes a few minutes. When the terminal prints **Ready**, a video window opens.

### Controls

| Key | Action |
| --- | --- |
| **Hold Space (10 s)** | Run a scan (works anywhere on screen) |
| `+` / `-` | Volume up / down (click the video window first) |
| `M` | Mute / unmute |
| `T` | Test the alarm sound |
| `Y` | Test the success sound |
| `Q` | Quit |

Your system volume still applies on top of the app's volume.

## Where pictures go

**Identified** (on the laptop, in `~/project_val/identified`):

- `YYYYMMDD_HHMMSS_Name.jpg`: the best frame of the scan, with the name and confidence written on it

**Not identified** (on the external drive, in `REVIEW_DIR`):

- `YYYYMMDD_HHMMSS.jpg`: the best frame, clean
- `YYYYMMDD_HHMMSS.json`: the vote tally, leading guess, and confidence

Once you've identified the review images yourself, sort them into folders by label. They make a good dataset for fine-tuning the model later.

## Customizing what it can identify

Edit `labels.txt`. Each line is:

```
Display name | description the model compares the image to
```

Examples:

```
Yeast cells | a microscope image of budding yeast cells
Oak leaf | a photo of an oak leaf
```

The model can only choose from this list, so add whatever you expect to see. Specific, descriptive wording works better. Keep an `Empty field` line so blank views are not flagged as unknown.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `externally-managed-environment` | You're not inside the venv. Run `source venv/bin/activate` first. |
| `ensurepip is not available` / venv not created | `sudo apt install python3-venv python3-full`, delete the `venv` folder, and recreate it. |
| Repo error from `pkg.cloudflareclient.com` | Harmless for this project. Remove the stale entry from `/etc/apt/sources.list.d/` if it bothers you. |
| "Could not open the phone stream" | Check `STREAM_URL`, make sure the phone app's server is running, and make sure both devices are on the same network. Test the URL in a browser. |
| Holding Space does nothing | You are probably on Wayland. Log out and choose an X11 session at the login screen. |
| "Scan cancelled" | You let go of Space before the 10 seconds were up. Hold it the whole time. |
| Always "NOT IDENTIFIED" | Add the subject to `labels.txt`, or lower `THRESHOLD` / `MIN_AGREEMENT` a little. |
| No GPU used | Run `nvidia-smi`. If it fails, install the NVIDIA driver. The script still works on the CPU. |
| Images not saving | Check that the drive is mounted and `REVIEW_DIR` exists and is writable. The script prints a warning. |
| "Audio disabled" or "sound file not found" | Check that `success.mp3` and `alarm.mp3` are in the project folder and that `pygame-ce` is installed. |
| Video is laggy | Lower the phone app's resolution, or use USB or a 5 GHz Wi-Fi connection. |
| `pip` can't find a `torch` version | Your Python may be too new for a PyTorch wheel. Install an older Python (3.11 or 3.12) and create the venv with it. |

## Project files

```
project_val/
├── project_val.py   # main program
├── labels.txt       # what the model can identify
├── success.mp3      # "identified" sound
├── alarm.mp3        # "not identified" sound
├── README.md
├── venv/            # virtual environment (created during install)
├── identified/      # pictures with names (created automatically)
└── unknown/         # fallback if the review drive is missing
```
