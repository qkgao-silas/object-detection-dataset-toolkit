# Example Dataset

This directory provides one annotated image in LabelMe, YOLO, and Pascal VOC formats. All three annotations describe the same 320 × 240 image and use the following class mapping:

| ID | Class |
|---:|---|
| 0 | `bear_white` |
| 1 | `bear_brown` |
| 2 | `sandbag_lightblue` |
| 3 | `sandbag_red` |
| 4 | `tennis_green` |

## Directory Structure

```text
examples/
├── classes.yaml
├── images/example.jpg
├── labelme/
│   ├── train/
│   │   ├── example.jpg
│   │   └── example.json
│   └── val/
├── yolo/
│   ├── data.yaml
│   ├── images/train/example.jpg
│   └── labels/train/example.txt
└── voc/
    ├── JPEGImages/example.jpg
    └── Annotations/example.xml
```

## Verify LabelMe to YOLO Conversion

From the repository root:

```powershell
python scripts\labelme_to_yolo.py `
  --labelme-root examples\labelme `
  --yolo-root outputs\example_yolo `
  --classes bear_white bear_brown sandbag_lightblue sandbag_red tennis_green `
  --clear-output
```

The generated label should be equivalent to `examples/yolo/labels/train/example.txt`. The order of rows may differ, but the class IDs and normalized boxes should match.

## Verify LabelMe to Pascal VOC Conversion

```powershell
python scripts\labelme_to_voc.py `
  --input-dir examples\labelme\train `
  --output-root outputs\example_voc `
  --classes bear_white bear_brown sandbag_lightblue sandbag_red tennis_green `
  --clear-output
```

The generated XML should match the object names, image size, and bounding boxes in `examples/voc/Annotations/example.xml`. The converter intentionally omits machine-specific absolute paths.

## Verify YOLO to LabelMe Conversion

```powershell
python scripts\yolo_to_labelme.py `
  --images examples\yolo\images\train `
  --labels examples\yolo\labels\train `
  --out-dir outputs\example_labelme `
  --data-yaml examples\yolo\data.yaml `
  --clear-output
```

Open the generated directory with LabelMe to inspect and edit the converted rectangles.
