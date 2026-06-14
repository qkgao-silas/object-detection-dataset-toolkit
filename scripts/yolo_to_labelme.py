#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
DEFAULT_PROJECT_ROOT = Path.cwd()
DEFAULT_IMAGES_DIR = Path('data/images')
DEFAULT_LABELS_DIR = Path('data/labels')
DEFAULT_OUT_DIR = Path('outputs/labelme')
DEFAULT_CLASSES = ['bear_white', 'bear_brown', 'sandbag_lightblue', 'sandbag_red', 'tennis_green']
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

def get_project_root() -> Path:
    if DEFAULT_PROJECT_ROOT.exists():
        return DEFAULT_PROJECT_ROOT
    return Path(__file__).resolve().parents[1]

def natural_key(path: Path):
    text = str(path)
    return [int(s) if s.isdigit() else s.lower() for s in re.split('(\\d+)', text)]

def find_images(image_dir: Path) -> List[Path]:
    if not image_dir.exists():
        return []
    images = [p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(images, key=natural_key)

def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def get_image_size(image_path: Path) -> Tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            width, height = img.size
            return (int(width), int(height))
    except Exception:
        pass
    try:
        import cv2
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f'cv2.imread failed: {image_path}')
        height, width = img.shape[:2]
        return (int(width), int(height))
    except Exception as exc:
        raise RuntimeError(f'无法读取图片尺寸：{image_path}。原始错误：{exc}') from exc

def read_class_names(data_yaml: Optional[Path], fallback: List[str]) -> List[str]:
    if data_yaml is None or not data_yaml.exists():
        return fallback
    lines = data_yaml.read_text(encoding='utf-8', errors='ignore').splitlines()
    names: Dict[int, str] = {}
    for line in lines:
        stripped = line.strip()
        if stripped.startswith('names:') and '[' in stripped and (']' in stripped):
            inside = stripped[stripped.find('[') + 1:stripped.rfind(']')]
            parsed = [x.strip().strip('\'"') for x in inside.split(',') if x.strip()]
            if parsed:
                return parsed
    in_names = False
    for line in lines:
        if not line.strip() or line.lstrip().startswith('#'):
            continue
        if line.strip().startswith('names:'):
            in_names = True
            continue
        if in_names:
            if line and (not line.startswith((' ', '\t'))):
                break
            s = line.strip()
            if ':' in s:
                k, v = s.split(':', 1)
                k = k.strip().strip('\'"')
                v = v.strip().strip('\'"')
                if k.isdigit() and v:
                    names[int(k)] = v
    if names:
        return [names[i] for i in sorted(names.keys())]
    return fallback

def yolo_line_to_labelme_shape(line: str, class_names: List[str], img_w: int, img_h: int, keep_confidence: bool) -> Optional[Dict]:
    parts = line.strip().split()
    if len(parts) < 5:
        return None
    try:
        cls_id = int(float(parts[0]))
        xc = float(parts[1])
        yc = float(parts[2])
        bw = float(parts[3])
        bh = float(parts[4])
        conf = float(parts[5]) if len(parts) >= 6 else None
    except ValueError:
        return None
    if cls_id < 0 or cls_id >= len(class_names):
        print(f'[WARN] 类别 id 超出范围，已跳过：class_id={cls_id}, line={line.strip()}')
        return None
    xmin = (xc - bw / 2.0) * img_w
    ymin = (yc - bh / 2.0) * img_h
    xmax = (xc + bw / 2.0) * img_w
    ymax = (yc + bh / 2.0) * img_h
    xmin = max(0.0, min(float(img_w - 1), xmin))
    ymin = max(0.0, min(float(img_h - 1), ymin))
    xmax = max(0.0, min(float(img_w - 1), xmax))
    ymax = max(0.0, min(float(img_h - 1), ymax))
    if xmax <= xmin or ymax <= ymin:
        print(f'[WARN] 无效框，已跳过：{line.strip()}')
        return None
    flags = {}
    description = None
    if keep_confidence and conf is not None:
        flags['confidence'] = round(float(conf), 6)
        description = f'conf={conf:.6f}'
    return {'label': class_names[cls_id], 'points': [[float(round(xmin, 3)), float(round(ymin, 3))], [float(round(xmax, 3)), float(round(ymax, 3))]], 'group_id': None, 'description': description, 'shape_type': 'rectangle', 'flags': flags, 'mask': None}

def create_labelme_json(image_filename: str, img_w: int, img_h: int, shapes: List[Dict], labelme_version: str) -> Dict:
    return {'version': labelme_version, 'flags': {}, 'shapes': shapes, 'imagePath': image_filename, 'imageData': None, 'imageHeight': int(img_h), 'imageWidth': int(img_w)}

def convert_one_image(image_path: Path, label_dir: Path, out_dir: Path, class_names: List[str], labelme_version: str, keep_confidence: bool, copy_images: bool, write_empty_json: bool) -> Tuple[int, bool]:
    img_w, img_h = get_image_size(image_path)
    label_path = label_dir / f'{image_path.stem}.txt'
    shapes: List[Dict] = []
    if label_path.exists():
        for line in label_path.read_text(encoding='utf-8', errors='ignore').splitlines():
            if not line.strip():
                continue
            shape = yolo_line_to_labelme_shape(line, class_names, img_w, img_h, keep_confidence)
            if shape is not None:
                shapes.append(shape)
    if not shapes and (not write_empty_json):
        return (0, False)
    out_dir.mkdir(parents=True, exist_ok=True)
    if copy_images:
        dst_image = out_dir / image_path.name
        if image_path.resolve() != dst_image.resolve():
            shutil.copy2(image_path, dst_image)
    json_data = create_labelme_json(image_path.name, img_w, img_h, shapes, labelme_version)
    out_json = out_dir / f'{image_path.stem}.json'
    out_json.write_text(json.dumps(json_data, ensure_ascii=False, indent=2), encoding='utf-8')
    return (len(shapes), True)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Convert YOLO prediction txt labels to LabelMe rectangle JSON files.')
    parser.add_argument('--project-root', type=Path, default=get_project_root(), help='工程根目录')
    parser.add_argument('--images', type=Path, default=DEFAULT_IMAGES_DIR, help='待转换图片目录')
    parser.add_argument('--labels', type=Path, default=DEFAULT_LABELS_DIR, help='YOLO 预测 txt 目录')
    parser.add_argument('--out-dir', type=Path, default=DEFAULT_OUT_DIR, help='LabelMe JSON 输出目录')
    parser.add_argument('--data-yaml', type=Path, default=None, help='data.yaml 路径，默认：project-root/dataset_yolo/data.yaml')
    parser.add_argument('--labelme-version', type=str, default='5.0.1', help='写入 JSON 的 LabelMe version 字段')
    parser.add_argument('--keep-confidence', action='store_true', help='保留 YOLO txt 第 6 列置信度')
    parser.add_argument('--no-copy-images', action='store_true', help='只生成 JSON，不复制图片')
    parser.add_argument('--no-empty-json', action='store_true', help='没有预测框的图片不生成空 JSON')
    parser.add_argument('--clear-output', action='store_true', help='转换前清空输出目录')
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    image_dir = args.images.resolve()
    label_dir = args.labels.resolve()
    out_dir = args.out_dir.resolve()
    data_yaml = (args.data_yaml or project_root / 'dataset_yolo' / 'data.yaml').resolve()
    class_names = read_class_names(data_yaml, DEFAULT_CLASSES)
    print('[INFO] project_root:', project_root)
    print('[INFO] image_dir:', image_dir)
    print('[INFO] label_dir:', label_dir)
    print('[INFO] out_dir:', out_dir)
    print('[INFO] data_yaml:', data_yaml)
    print('[INFO] class_names:', class_names)
    if not image_dir.exists():
        raise FileNotFoundError(f'找不到图片目录：{image_dir}')
    if not label_dir.exists():
        print(f'[WARN] 找不到预测 labels 目录：{label_dir}')
        print('[WARN] 将为图片生成空 JSON，除非你使用 --no-empty-json。')
    if args.clear_output:
        clear_dir(out_dir)
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
    images = find_images(image_dir)
    if not images:
        print('[WARN] 图片目录中没有找到图片。')
        return 0
    total_images = 0
    total_json = 0
    total_objects = 0
    total_empty = 0
    for image_path in images:
        obj_count, wrote_json = convert_one_image(image_path=image_path, label_dir=label_dir, out_dir=out_dir, class_names=class_names, labelme_version=args.labelme_version, keep_confidence=args.keep_confidence, copy_images=not args.no_copy_images, write_empty_json=not args.no_empty_json)
        total_images += 1
        if wrote_json:
            total_json += 1
            total_objects += obj_count
            if obj_count == 0:
                total_empty += 1
        print(f"[DONE] {image_path.name}: objects={obj_count}, json={('yes' if wrote_json else 'no')}")
    print('\n[SUMMARY]')
    print('  images:', total_images)
    print('  json_files:', total_json)
    print('  objects:', total_objects)
    print('  empty_json:', total_empty)
    print('[OUTPUT]', out_dir)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
