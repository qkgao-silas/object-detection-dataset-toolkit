# Object Detection Dataset Toolkit

A lightweight command-line toolkit for building object-detection datasets. It covers video frame extraction, image sampling and renaming, LabelMe/YOLO/Pascal VOC conversion, train/validation splitting, and model-assisted annotation.

> This repository contains general-purpose data-processing tools and a small five-class example dataset. Private training datasets, model weights, and task-specific control code are not included.

## Features

- Extract frames from one or more videos
- Randomly sample images with reproducible seeds
- Sample a fixed number of images from each leaf directory
- Rename image files sequentially
- Split LabelMe image/JSON pairs into train and validation sets
- Convert LabelMe rectangle annotations to YOLO labels
- Convert YOLO prediction labels to editable LabelMe JSON files
- Convert LabelMe annotations to Pascal VOC XML
- Rename paired Pascal VOC images and XML files safely

## Workflow

```text
Videos / raw images
        |
        v
Frame extraction and sampling
        |
        v
Manual annotation of an initial subset in LabelMe
        |
        v
LabelMe JSON -> YOLO TXT
        |
        v
Train a lightweight YOLO detector
        |
        v
Predict unlabeled images to generate pre-annotations
        |
        v
YOLO TXT -> LabelMe JSON
        |
        v
Human review and correction
        |
        v
Export to YOLO or Pascal VOC and continue training
```

This is a human-in-the-loop workflow: model predictions are treated as pre-annotations and must be reviewed before they are used as ground truth.

## Requirements

- Windows, Linux, or macOS
- Python 3.10 or later
- A separate LabelMe installation is recommended for manual correction

## Installation

```bash
git clone https://github.com/qkgao-silas/object-detection-dataset-toolkit.git
cd object-detection-dataset-toolkit
python -m venv .venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Activate it on Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

For manual LabelMe correction:

```bash
pip install labelme
labelme
```

## Quick Start

### 1. Extract frames from videos

```bash
python scripts/extract_frames.py   --input-dir data/videos   --output-dir outputs/frames   --every-n 5   --prefix frame   --clear-output
```

Use `--target-fps 2` instead of `--every-n` to extract approximately two frames per second. Run with `--dry-run` first to preview the operation.

### 2. Randomly sample images

```bash
python scripts/sample_images.py   --input-dir outputs/frames   --output-dir outputs/sampled   --count 500   --seed 42   --clear-output
```

### 3. Sample from every leaf directory

```bash
python scripts/sample_by_folder.py   --input-root data/raw_dataset   --output-dir outputs/unlabeled   --count-per-leaf 100   --seed 42   --on-duplicate suffix   --clear-output
```

Omit `--count-per-leaf` to copy all images. A `sample_manifest.csv` file records the source of each copied image.

### 4. Rename images

```bash
python scripts/rename_images.py   --input-dir outputs/sampled   --output-dir outputs/renamed   --prefix train   --digits 5   --start-index 1   --clear-output
```

The script copies files to a new directory instead of modifying the source files in place.

### 5. Split a LabelMe dataset

Each image should be stored beside its LabelMe JSON file:

```text
data/labelme_all/
├── image_0001.jpg
├── image_0001.json
├── image_0002.jpg
└── image_0002.json
```

Run:

```bash
python scripts/split_labelme_dataset.py   --input-dir data/labelme_all   --train-dir data/labelme/train   --val-dir data/labelme/val   --val-ratio 0.2   --seed 42   --clear-output
```

Use `--allow-missing-json` when background images without JSON files should be included.

### 6. Convert LabelMe to YOLO

```bash
python scripts/labelme_to_yolo.py   --project-root .   --labelme-root data/labelme   --yolo-root outputs/yolo   --classes bear_white bear_brown sandbag_lightblue sandbag_red tennis_green   --clear-output
```

Expected input:

```text
data/labelme/
├── train/
└── val/
```

Output:

```text
outputs/yolo/
├── images/train/
├── images/val/
├── labels/train/
├── labels/val/
└── data.yaml
```

Images without a matching JSON file are treated as background samples and receive an empty YOLO TXT file. Add `--skip-images-without-json` to exclude them.

### 7. Train a YOLO model

```bash
yolo detect train   model=yolo11n.pt   data=outputs/yolo/data.yaml   imgsz=640   epochs=100   batch=8   device=0   name=baseline
```

For CPU-only training, use `device=cpu` and reduce the batch size.

### 8. Generate pre-annotations

```bash
yolo detect predict   model=runs/detect/baseline/weights/best.pt   source=data/unlabeled   imgsz=640   conf=0.5   save_txt=True   save_conf=True   name=prelabel
```

### 9. Convert YOLO predictions to LabelMe JSON

```bash
python scripts/yolo_to_labelme.py   --images data/unlabeled   --labels runs/detect/prelabel/labels   --out-dir outputs/labelme_review   --data-yaml outputs/yolo/data.yaml   --keep-confidence   --clear-output
```

Open `outputs/labelme_review` in LabelMe and correct missed objects, false detections, class errors, and inaccurate boxes.

### 10. Convert LabelMe to Pascal VOC

```bash
python scripts/labelme_to_voc.py   --input-dir outputs/labelme_review   --output-root outputs/voc   --classes bear_white bear_brown sandbag_lightblue sandbag_red tennis_green   --clear-output
```

Output:

```text
outputs/voc/
├── JPEGImages/
└── Annotations/
```

### 11. Rename a Pascal VOC dataset

```bash
python scripts/rename_voc_dataset.py   --input-root outputs/voc   --output-root outputs/voc_renamed   --prefix train   --digits 5   --clear-output
```

The matching image and XML file are renamed together, and the `folder`, `filename`, and `path` fields inside each XML file are updated.

## Included Example

The `examples/` directory contains one 320 × 240 image annotated in LabelMe, YOLO, and Pascal VOC formats. The five example classes are:

```text
bear_white
bear_brown
sandbag_lightblue
sandbag_red
tennis_green
```

See [`examples/README.md`](examples/README.md) for reproducible conversion commands and the expected directory structure.

![Five-class annotated example](examples/images/example.jpg)

## Safety Notes

- Use `--dry-run` before large copy, move, rename, or conversion operations.
- Keep source datasets outside the repository and back them up before processing.
- `--clear-output` deletes the existing output directory contents.
- Do not publish private datasets, model weights, credentials, or absolute local paths.
- Model-generated labels are pre-annotations, not verified ground truth.

## Scripts

| Script | Purpose |
|---|---|
| `extract_frames.py` | Extract frames from videos |
| `sample_images.py` | Randomly sample images |
| `sample_by_folder.py` | Sample images from each leaf directory |
| `rename_images.py` | Sequentially rename images |
| `split_labelme_dataset.py` | Split LabelMe image/JSON pairs |
| `labelme_to_yolo.py` | Convert LabelMe rectangles to YOLO TXT |
| `yolo_to_labelme.py` | Convert YOLO predictions to LabelMe JSON |
| `labelme_to_voc.py` | Convert LabelMe rectangles to Pascal VOC XML |
| `rename_voc_dataset.py` | Rename paired VOC images and XML files |

## License

This project is released under the MIT License.
