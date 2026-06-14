#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple
DEFAULT_INPUT_DIR = Path('data/input')
DEFAULT_OUTPUT_ROOT = Path('outputs/voc_renamed')
DEFAULT_CLASSES = ['bear_white', 'bear_brown', 'sandbag_lightblue', 'sandbag_red', 'tennis_green']
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

def clear_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)

def find_images(folder: Path) -> List[Path]:
    if not folder.exists():
        return []
    return sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS], key=lambda p: p.name.lower())

def find_json_by_stem(folder: Path, stem: str) -> Optional[Path]:
    p = folder / f'{stem}.json'
    if p.exists():
        return p
    p = folder / f'{stem}.JSON'
    if p.exists():
        return p
    return None

def get_image_size(image_path: Path) -> Tuple[int, int, int]:
    try:
        from PIL import Image
        with Image.open(image_path) as img:
            width, height = img.size
            depth = len(img.getbands())
            return (int(width), int(height), int(depth))
    except Exception:
        pass
    try:
        import cv2
        img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f'cv2.imread failed: {image_path}')
        height, width = img.shape[:2]
        depth = 1 if len(img.shape) == 2 else img.shape[2]
        return (int(width), int(height), int(depth))
    except Exception as exc:
        raise RuntimeError(f'无法读取图片尺寸：{image_path}。原始错误：{exc}') from exc

def add_text(parent: ET.Element, tag: str, text: object) -> ET.Element:
    child = ET.SubElement(parent, tag)
    child.text = str(text)
    return child

def indent_xml(elem: ET.Element, level: int=0) -> None:
    i = '\n' + level * '  '
    if len(elem):
        if not elem.text or not elem.text.strip():
            elem.text = i + '  '
        for child in elem:
            indent_xml(child, level + 1)
        if not elem[-1].tail or not elem[-1].tail.strip():
            elem[-1].tail = i
    if level and (not elem.tail or not elem.tail.strip()):
        elem.tail = i

def create_voc_xml(image_path_for_xml: Path, folder_name: str, width: int, height: int, depth: int, objects: List[Tuple[str, int, int, int, int]]) -> ET.ElementTree:
    root = ET.Element('annotation')
    add_text(root, 'folder', folder_name)
    add_text(root, 'filename', image_path_for_xml.name)
    source = ET.SubElement(root, 'source')
    add_text(source, 'database', 'Unknown')
    size = ET.SubElement(root, 'size')
    add_text(size, 'width', width)
    add_text(size, 'height', height)
    add_text(size, 'depth', depth)
    add_text(root, 'segmented', 0)
    for cls_name, xmin, ymin, xmax, ymax in objects:
        obj = ET.SubElement(root, 'object')
        add_text(obj, 'name', cls_name)
        add_text(obj, 'pose', 'Unspecified')
        add_text(obj, 'truncated', 0)
        add_text(obj, 'difficult', 0)
        box = ET.SubElement(obj, 'bndbox')
        add_text(box, 'xmin', xmin)
        add_text(box, 'ymin', ymin)
        add_text(box, 'xmax', xmax)
        add_text(box, 'ymax', ymax)
    indent_xml(root)
    return ET.ElementTree(root)

def rectangle_points_to_voc_box(points: List[List[float]], img_w: int, img_h: int) -> Optional[Tuple[int, int, int, int]]:
    if len(points) < 2:
        return None
    try:
        x1, y1 = (float(points[0][0]), float(points[0][1]))
        x2, y2 = (float(points[1][0]), float(points[1][1]))
    except Exception:
        return None
    xmin = int(round(min(x1, x2)))
    ymin = int(round(min(y1, y2)))
    xmax = int(round(max(x1, x2)))
    ymax = int(round(max(y1, y2)))
    xmin = max(0, min(img_w - 1, xmin))
    ymin = max(0, min(img_h - 1, ymin))
    xmax = max(0, min(img_w - 1, xmax))
    ymax = max(0, min(img_h - 1, ymax))
    if xmax <= xmin or ymax <= ymin:
        return None
    return (xmin, ymin, xmax, ymax)

def parse_labelme_json(json_path: Path, image_path: Path, allowed_classes: List[str]) -> Tuple[List[Tuple[str, int, int, int, int]], int]:
    data = json.loads(json_path.read_text(encoding='utf-8'))
    img_w = int(data.get('imageWidth', 0) or 0)
    img_h = int(data.get('imageHeight', 0) or 0)
    if img_w <= 0 or img_h <= 0:
        img_w, img_h, _ = get_image_size(image_path)
    objects: List[Tuple[str, int, int, int, int]] = []
    skipped = 0
    for shape in data.get('shapes', []):
        label = str(shape.get('label', '')).strip()
        shape_type = str(shape.get('shape_type', '')).strip()
        if label not in allowed_classes:
            print(f'[WARN] 未知类别，已跳过：{label} in {json_path.name}')
            skipped += 1
            continue
        if shape_type != 'rectangle':
            print(f'[WARN] 非 rectangle 标注，已跳过：{shape_type} in {json_path.name}')
            skipped += 1
            continue
        points = shape.get('points', [])
        box = rectangle_points_to_voc_box(points, img_w, img_h)
        if box is None:
            print(f'[WARN] 无效 rectangle，已跳过：{json_path.name}')
            skipped += 1
            continue
        xmin, ymin, xmax, ymax = box
        objects.append((label, xmin, ymin, xmax, ymax))
    return (objects, skipped)

def convert_dataset(input_dir: Path, output_root: Path, allowed_classes: List[str], copy_images: bool, include_images_without_json: bool) -> Tuple[int, int, int, int]:
    images_dir = output_root / 'JPEGImages'
    anno_dir = output_root / 'Annotations'
    images_dir.mkdir(parents=True, exist_ok=True)
    anno_dir.mkdir(parents=True, exist_ok=True)
    images = find_images(input_dir)
    n_images = 0
    n_objects = 0
    n_backgrounds = 0
    n_skipped = 0
    for img_path in images:
        json_path = find_json_by_stem(input_dir, img_path.stem)
        img_w, img_h, depth = get_image_size(img_path)
        if json_path is None:
            if not include_images_without_json:
                print(f'[SKIP] 图片没有 json，已跳过：{img_path.name}')
                n_skipped += 1
                continue
            objects: List[Tuple[str, int, int, int, int]] = []
            print(f'[BG] 无 json，作为背景图生成空 XML：{img_path.name}')
            n_backgrounds += 1
        else:
            objects, skipped = parse_labelme_json(json_path, img_path, allowed_classes)
            n_skipped += skipped
            if len(objects) == 0:
                n_backgrounds += 1
        out_img_path = images_dir / img_path.name
        if copy_images:
            if img_path.resolve() != out_img_path.resolve():
                shutil.copy2(img_path, out_img_path)
        xml_tree = create_voc_xml(image_path_for_xml=out_img_path, folder_name='JPEGImages', width=img_w, height=img_h, depth=depth, objects=objects)
        out_xml_path = anno_dir / f'{img_path.stem}.xml'
        xml_tree.write(out_xml_path, encoding='utf-8', xml_declaration=True)
        n_images += 1
        n_objects += len(objects)
        print(f'[DONE] {img_path.name}: objects={len(objects)}, xml={out_xml_path.name}')
    return (n_images, n_objects, n_backgrounds, n_skipped)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Convert LabelMe rectangle JSON dataset to Pascal VOC XML dataset with JPEGImages/Annotations folders.')
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT_DIR, help='LabelMe JSON+图片输入目录')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT, help='VOC 输出根目录，其下生成 JPEGImages 和 Annotations')
    parser.add_argument('--classes', nargs='+', default=DEFAULT_CLASSES, help='允许转换的类别名列表')
    parser.add_argument('--no-copy-images', action='store_true', help='只生成 XML，不复制图片')
    parser.add_argument('--skip-images-without-json', action='store_true', help='没有 json 的图片跳过。默认作为背景图生成空 XML')
    parser.add_argument('--clear-output', action='store_true', help='转换前清空 output-root')
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_root = args.output_root.resolve()
    print('[INFO] input_dir:', input_dir)
    print('[INFO] output_root:', output_root)
    print('[INFO] classes:', list(args.classes))
    print('[INFO] 无 json 图片处理方式：', '跳过' if args.skip_images_without_json else '作为背景图生成空 XML')
    print('[INFO] 输出文件夹：JPEGImages + Annotations')
    if not input_dir.exists():
        raise FileNotFoundError(f'找不到输入目录：{input_dir}')
    if args.clear_output:
        clear_dir(output_root)
    else:
        output_root.mkdir(parents=True, exist_ok=True)
    n_img, n_obj, n_bg, n_skip = convert_dataset(input_dir=input_dir, output_root=output_root, allowed_classes=list(args.classes), copy_images=not args.no_copy_images, include_images_without_json=not args.skip_images_without_json)
    print('\n[SUMMARY]')
    print('  images:', n_img)
    print('  objects:', n_obj)
    print('  backgrounds:', n_bg)
    print('  skipped:', n_skip)
    print('[OUTPUT]', output_root)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
