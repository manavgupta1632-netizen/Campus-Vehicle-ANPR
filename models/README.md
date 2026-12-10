# License Plate Detection Model (`models/`)

## Why a Plate-Specific YOLO Model Is Required

A standard general-purpose YOLO model (such as `yolov8n.pt` trained on COCO) detects broad object classes like `car`, `motorcycle`, `bus`, and `person`, **not** vehicle license plates.

This system strictly requires a **license-plate-specific** YOLO model (single class `license_plate`) placed at:

```text
models/license_plate_detector.pt
```

The application does **not** substitute a general vehicle detector if this file is missing.

---

## Recommended Pretrained Model

You can obtain a compatible, publicly available YOLOv8 license plate detector from Hugging Face:

- **Repository:** `Koushim/yolov8-license-plate-detection`
  - URL: `https://huggingface.co/Koushim/yolov8-license-plate-detection`
  - Architecture: YOLOv8n (`640x640`, single class `license_plate`)
  - Weights file in repo: `best.pt`
  - Repository License: **MIT License** (verify the current `LICENSE` / model card on Hugging Face and Ultralytics AGPL-3.0 terms for the `ultralytics` runtime before redistribution or commercial deployment).

---

## Setup Instructions

### Option A: Download via Python (`huggingface_hub`)

Run the following inside your activated virtual environment:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import hf_hub_download; import shutil; p = hf_hub_download(repo_id='Koushim/yolov8-license-plate-detection', filename='best.pt'); shutil.copy(p, 'models/license_plate_detector.pt'); print('Saved to models/license_plate_detector.pt')"
```

### Option B: Manual Download

1. Visit `https://huggingface.co/Koushim/yolov8-license-plate-detection`.
2. Download `best.pt` from the **Files and versions** tab.
3. Rename/copy the downloaded file to `models/license_plate_detector.pt`.

### Option C: Custom Path

If your `.pt` weights are stored elsewhere, set `MODEL_PATH` in `.env` or change **YOLO Model Path** on the **System Settings** page in the dashboard.
