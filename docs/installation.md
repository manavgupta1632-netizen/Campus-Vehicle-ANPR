# Installation & Setup Guide

## 1. Prerequisites

- **Operating System:** Windows 10/11 (primary), Linux, or macOS
- **Python:** Python 3.11 recommended (required for prebuilt PyTorch / Ultralytics / EasyOCR wheels)
- **Hardware:** Standard laptop/desktop CPU (optional NVIDIA CUDA GPU supported automatically)
- **Internet Access:** Required once to install Python packages and download EasyOCR / license-plate YOLO weights

---

## 2. Create Virtual Environment & Install Dependencies

### Windows (PowerShell / Command Prompt)

```powershell
cd Campus-Vehicle-ANPR
python -m venv venv
venv\Scripts\activate
pip install --upgrade pip
python -m pip install -r requirements.txt -c constraints-windows-py311.txt
python -m pip check
```

The constraints file records package versions from the working Windows x64 Python 3.11 environment. It does not include weights or guarantee compatibility with other Python or GPU configurations. With uv, use `uv pip install --python venv\Scripts\python.exe --link-mode copy -r requirements.txt -c constraints-windows-py311.txt`.

### Linux / macOS

```bash
cd /path/to/VechileMonitoring
python3.11 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 3. Obtain a Plate-Specific YOLO Model

A general COCO YOLO model (`yolov8n.pt`) does **not** detect license plates. Download a license-plate-specific YOLOv8 model and place it at:

```text
models/license_plate_detector.pt
```

See [models/README.md](../models/README.md) for the recommended `Koushim/yolov8-license-plate-detection` (MIT License) download command and manual instructions.

---

## 4. Prepare Sample Media

- Place sample `.mp4` videos in `data/sample_videos/`.
- Place sample `.jpg` / `.jpeg` / `.png` vehicle images in `data/test_images/`.
- Only use authorized sample footage or staged campus test recordings; do not connect real university CCTV feeds without formal institutional permission.

---

## 5. Run the Application

### Launch the Streamlit Dashboard

```powershell
python access.py  # first setup only, choose a private administrator passphrase
python -m streamlit run app.py
```

The SQLite database (`database/vehicle_records.db`) and runtime directories are initialized automatically on startup.

### Optional CLI Batch Processing

```powershell
python main.py --source data/sample_videos/gate_entry.mp4 --camera ENTRY_GATE_1
```

---

## 6. Run Automated Tests

```powershell
pytest -v
```

---

## 7. Common Troubleshooting

| Issue | Solution |
|---|---|
| `ModelNotFoundError: Plate-specific YOLO model not found` | Download a license-plate `.pt` model per `models/README.md` and save it as `models/license_plate_detector.pt`, or update **YOLO Model Path** in **System Settings**. |
| `python` not recognized on Windows | Ensure Python 3.11 is installed with **Add Python to PATH** checked, or activate the project `venv` (`venv\Scripts\activate`). |
| `EasyOCR` slow on first run | EasyOCR downloads its English recognition weights (~100 MB) on its very first run and caches them locally afterward. |
| Webcam fails to open | Verify no other app (Zoom, Teams, browser) is locking the camera, or switch to **Upload Video** / **Sample Video** mode. |
| Hardlink permission error during `uv pip install` on Windows | Pass `--link-mode=copy` to `uv pip install`. |
