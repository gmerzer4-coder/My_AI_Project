# YOLOv8n Detection Project

This project loads a pretrained YOLOv8n model (Ultralytics), runs detection on PNG images, prints internal model information required for a university discussion, and saves annotated results.

Structure:

- `main.py` — detection script that prints model info, extracts first conv weights/bias, attempts to read learning rate and optimizer, loops images `10.png`..`90.png` from the `images/` folder, warns about missing files, prints detected object names and confidences, and writes annotated images to `final_results/`.
- `requirements.txt` — Python dependencies.
- `images/` — put your PNG images here (10.png, 20.png, ..., 90.png).

Quick start:

1. Create a virtual environment and activate it.

```bash
python -m venv .venv
.
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# or cmd
.\.venv\Scripts\activate.bat
```

2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Put your images named `10.png, 20.png, ..., 90.png` into the `images/` folder.

4. Run the script:

```bash
python main.py
```

Notes:
- The script uses the Ultralytics `YOLO('yolov8n.pt')` API which will download weights if not present.
- The code attempts to locate the first `Conv2d` layer and print sample weight/bias values for the viva.
- If the script cannot discover LR/Optimizer programmatically it prints a helpful fallback note.
