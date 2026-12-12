# MicroID

A hold-to-identify live classifier for microscope, plant, and animal images.
Your **phone** acts as the camera, your **Kali Linux laptop** runs the model, and anything the model can't identify is saved to an **external drive** for human review, with an optional alarm sound.

## How it works

1. The phone streams live video over Wi-Fi (or USB) to the laptop.
2. The laptop only identifies while you **hold Space**.
3. Frames are compared against the labels in `labels.txt` using a CLIP model (zero-shot, no training needed).
4. If confidence is below the threshold, the frame is saved to your review folder with a `.json` of the model's top guesses, and the alarm plays.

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
mkdir -p ~/microid && cd ~/microid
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

Copy these into `~/microid`:

- `microid.py`
- `labels.txt`
- `alarm.mp3` (your alarm sound, optional)

### 5. Optional: check your GPU

```bash
nvidia-smi
```

If this prints a table, the GPU will be used automatically. If not, the script falls back to the CPU. To enable the GPU on Kali: `sudo apt install nvidia-driver nvidia-cuda-toolkit`, then reboot.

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

## Configuration

Open `microid.py` in a text editor (`nano microid.py`) and edit the settings block at the top:

| Setting | Meaning |
| --- | --- |
| `STREAM_URL` | Phone stream address plus `/video` |
| `REVIEW_DIR` | Folder on the external drive for unknown images |
| `LABELS_FILE` | List of things the model can identify |
| `THRESHOLD` | Confidence below this counts as unknown (default `0.45`) |
| `SAVE_EVERY` | Minimum seconds between saved images while holding the key |
| `ALARM_FILE` | Alarm sound file (default `alarm.mp3`) |
| `ALARM_COOLDOWN` | Minimum seconds between alarms |
| `START_VOLUME` | Starting alarm volume, 0.0 to 1.0 |

## Running

```bash
cd ~/microid
source venv/bin/activate
python microid.py
```

The first run downloads the model, so it takes a few minutes. When the terminal prints **Ready**, a video window opens.

### Controls

| Key | Action |
| --- | --- |
| **Hold Space** | Identify (works anywhere on screen) |
| `+` / `-` | Alarm volume up / down (click the video window first) |
| `M` | Mute / unmute |
| `T` | Test the alarm |
| `Q` | Quit |

Your system volume still applies on top of the app's volume.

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

## Reviewing saved images

Each unknown frame is saved to `REVIEW_DIR` as two files:

- `YYYYMMDD_HHMMSS.jpg`: the image
- `YYYYMMDD_HHMMSS.json`: the model's top 3 guesses and confidence

Once you've identified these images yourself, sort them into folders by label. They make a good dataset for fine-tuning the model later.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `externally-managed-environment` | You're not inside the venv. Run `source ~/microid/venv/bin/activate` first. |
| `ensurepip is not available` / venv not created | `sudo apt install python3-venv python3-full`, delete the `venv` folder, and recreate it. |
| Repo error from `pkg.cloudflareclient.com` | Harmless for this project. Remove the stale entry from `/etc/apt/sources.list.d/` if it bothers you. |
| "Could not open the phone stream" | Check `STREAM_URL`, make sure the phone app's server is running, and make sure both devices are on the same network. Test the URL in a browser. |
| Holding Space does nothing | You are probably on Wayland. Log out and choose an X11 session at the login screen. |
| No GPU used | Run `nvidia-smi`. If it fails, install the NVIDIA driver. The script still works on the CPU. |
| Images not saving | Check that the drive is mounted and `REVIEW_DIR` exists and is writable. The script prints a warning at startup. |
| "Alarm disabled" | Check that `alarm.mp3` exists in the project folder and that `pygame-ce` is installed. |
| Video is laggy | Lower the phone app's resolution, or use USB or a 5 GHz Wi-Fi connection. |
| `pip` can't find a `torch` version | Your Python may be too new for a PyTorch wheel. Install an older Python (3.11 or 3.12) and create the venv with it. |

## Project files

```
microid/
├── microid.py     # main program
├── labels.txt     # what the model can identify
├── alarm.mp3      # alarm sound (optional)
├── README.md
└── venv/          # virtual environment (created during install)
```
