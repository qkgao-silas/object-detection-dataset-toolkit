#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Optional, Tuple
DEFAULT_PROJECT_ROOT = Path.cwd()
DEFAULT_CLASSES = ['bear_white', 'bear_brown', 'sandbag_lightblue', 'sandbag_red', 'tennis_green']
IMAGE_EXTS = ['.jpg', '.jpeg', '.png', '.bmp', '.webp']

def get_project_root() -> Path:
    if DEFAULT_PROJECT_ROOT.exists():
        return DEFAULT_PROJECT_ROOT
    return Path(__file__).resolve().parents[1]

def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def find_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    images: List[Path] = []
    for ext in IMAGE_EXTS:
        images.extend(folder.glob(f'*{ext}'))
        images.extend(folder.glob(f'*{ext.upper()}'))
    return sorted(set(images), key=lambda p: p.name.lower())

def find_json_by_stem(folder: Path, stem: str) -> Optional[Path]:
    p = folder / f'{stem}.json'
    if p.exists():
        return p
    p_upper = folder / f'{stem}.JSON'
    if p_upper.exists():
        return p_upper
    return None

def write_data_yaml(yolo_root: Path, class_names: List[str]) -> None:
    text = [f"path: {str(yolo_root).replace(chr(92), '/')}", '', 'train: images/train', 'val: images/val', '', 'names:']
    for i, name in enumerate(class_names):
        text.append(f'  {i}: {name}')
    (yolo_root / 'data.yaml').write_text('\n'.join(text) + '\n', encoding='utf-8')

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
        raise RuntimeError(f'无法读取图片尺寸：{image_path}。请确认安装 pillow 或 opencv-python。原始错误：{exc}') from exc

def rect_points_to_yolo(points: List[List[float]], img_w: int, img_h: int) -> Optional[Tuple[float, float, float, float]]:
    if len(points) < 2:
        return None
    x1, y1 = points[0]
    x2, y2 = points[1]
    xmin = max(0.0, min(float(img_w - 1), min(x1, x2)))
    ymin = max(0.0, min(float(img_h - 1), min(y1, y2)))
    xmax = max(0.0, min(float(img_w - 1), max(x1, x2)))
    ymax = max(0.0, min(float(img_h - 1), max(y1, y2)))
    if xmax <= xmin or ymax <= ymin:
        return None
    xc = (xmin + xmax) / 2.0 / img_w
    yc = (ymin + ymax) / 2.0 / img_h
    bw = (xmax - xmin) / img_w
    bh = (ymax - ymin) / img_h
    return (xc, yc, bw, bh)

def convert_one_json(json_path: Path, image_path: Path, class_to_id: Dict[str, int]) -> Tuple[List[str], int]:
    data = json.loads(json_path.read_text(encoding='utf-8'))
    img_w = int(data.get('imageWidth', 0) or 0)
    img_h = int(data.get('imageHeight', 0) or 0)
    if img_w <= 0 or img_h <= 0:
        img_w, img_h = get_image_size(image_path)
    lines: List[str] = []
    skipped = 0
    for shape in data.get('shapes', []):
        label = str(shape.get('label', '')).strip()
        shape_type = str(shape.get('shape_type', '')).strip()
        if label not in class_to_id:
            print(f'[WARN] 未知类别，已跳过：{label} in {json_path.name}')
            skipped += 1
            continue
        if shape_type != 'rectangle':
            print(f'[WARN] 非 rectangle 标注，已跳过：{shape_type} in {json_path.name}')
            skipped += 1
            continue
        points = shape.get('points', [])
        box = rect_points_to_yolo(points, img_w, img_h)
        if box is None:
            print(f'[WARN] 无效 rectangle，已跳过：{json_path.name}')
            skipped += 1
            continue
        cls_id = class_to_id[label]
        xc, yc, bw, bh = box
        lines.append(f'{cls_id} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}')
    return (lines, skipped)

def convert_split(src_dir: Path, out_img_dir: Path, out_label_dir: Path, class_to_id: Dict[str, int], copy_images: bool, include_images_without_json: bool) -> Tuple[int, int, int, int]:
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)
    image_files = find_images(src_dir)
    n_images = 0
    n_objects = 0
    n_background = 0
    n_skipped = 0
    for img_path in image_files:
        json_path = find_json_by_stem(src_dir, img_path.stem)
        if json_path is None:
            if not include_images_without_json:
                print(f'[SKIP] 图片没有 json，已跳过：{img_path.name}')
                n_skipped += 1
                continue
            lines: List[str] = []
            print(f'[BG] 无 json，作为背景图处理：{img_path.name}')
            n_background += 1
        else:
            lines, skipped = convert_one_json(json_path, img_path, class_to_id)
            n_skipped += skipped
            if len(lines) == 0:
                n_background += 1
        out_txt = out_label_dir / f'{img_path.stem}.txt'
        out_txt.write_text('\n'.join(lines) + ('\n' if lines else ''), encoding='utf-8')
        if copy_images:
            shutil.copy2(img_path, out_img_dir / img_path.name)
        n_images += 1
        n_objects += len(lines)
    return (n_images, n_objects, n_background, n_skipped)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Convert LabelMe rectangle JSON annotations to YOLO txt labels. Images without json can be included as background.')
    parser.add_argument('--project-root', type=Path, default=get_project_root())
    parser.add_argument('--labelme-root', type=Path, default=None)
    parser.add_argument('--yolo-root', type=Path, default=None)
    parser.add_argument('--classes', nargs='+', default=DEFAULT_CLASSES)
    parser.add_argument('--clear-output', action='store_true')
    parser.add_argument('--no-copy-images', action='store_true')
    parser.add_argument('--skip-images-without-json', action='store_true', help='启用后，没有同名 json 的图片会被跳过。默认不跳过，而是作为背景图生成空 txt。')
    parser.add_argument('--no-write-data-yaml', action='store_true', help='不生成 data.yaml。默认会生成。')
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    labelme_root = (args.labelme_root or project_root / 'data' / 'labelme').resolve()
    yolo_root = (args.yolo_root or project_root / 'outputs' / 'yolo').resolve()
    class_names = list(args.classes)
    class_to_id = {name: i for i, name in enumerate(class_names)}
    print('[INFO] project_root:', project_root)
    print('[INFO] labelme_root:', labelme_root)
    print('[INFO] yolo_root:', yolo_root)
    print('[INFO] class_names:', class_names)
    print('[INFO] 注意：本脚本不会缩放图片。')
    print('[INFO] 无 json 图片处理方式：', '跳过' if args.skip_images_without_json else '作为背景图生成空 txt')
    if args.clear_output:
        clear_dir(yolo_root / 'images' / 'train')
        clear_dir(yolo_root / 'labels' / 'train')
        clear_dir(yolo_root / 'images' / 'val')
        clear_dir(yolo_root / 'labels' / 'val')
    jobs = [('train', labelme_root / 'train', yolo_root / 'images' / 'train', yolo_root / 'labels' / 'train'), ('val', labelme_root / 'val', yolo_root / 'images' / 'val', yolo_root / 'labels' / 'val')]
    total_images = 0
    total_objects = 0
    total_background = 0
    total_skipped = 0
    for split, src_dir, out_img_dir, out_label_dir in jobs:
        if not src_dir.exists():
            print(f'[WARN] 找不到 {split} 目录，已跳过：{src_dir}')
            continue
        n_img, n_obj, n_bg, n_skip = convert_split(src_dir=src_dir, out_img_dir=out_img_dir, out_label_dir=out_label_dir, class_to_id=class_to_id, copy_images=not args.no_copy_images, include_images_without_json=not args.skip_images_without_json)
        print(f'[DONE] {split}: images={n_img}, objects={n_obj}, backgrounds={n_bg}, skipped={n_skip}')
        total_images += n_img
        total_objects += n_obj
        total_background += n_bg
        total_skipped += n_skip
    if not args.no_write_data_yaml:
        write_data_yaml(yolo_root, class_names)
        print(f"[DONE] 已生成：{yolo_root / 'data.yaml'}")
    print(f'[SUMMARY] images={total_images}, objects={total_objects}, backgrounds={total_background}, skipped={total_skipped}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
