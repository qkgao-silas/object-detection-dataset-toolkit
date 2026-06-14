#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple
DEFAULT_INPUT_ROOT = Path('data/voc')
DEFAULT_OUTPUT_ROOT = Path('outputs/voc_renamed')
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

def natural_key(path: Path):
    text = path.stem
    return [int(s) if s.isdigit() else s.lower() for s in re.split('(\\d+)', text)]

def find_images(images_dir: Path) -> List[Path]:
    if not images_dir.exists():
        return []
    return sorted([p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS], key=natural_key)

def build_xml_map(annotations_dir: Path) -> Dict[str, Path]:
    if not annotations_dir.exists():
        return {}
    return {p.stem: p for p in annotations_dir.glob('*.xml') if p.is_file()}

def ensure_empty_or_clear(path: Path, clear_output: bool) -> None:
    if path.exists():
        has_content = any(path.iterdir())
        if has_content:
            if clear_output:
                shutil.rmtree(path)
            else:
                raise RuntimeError(f'输出目录已存在且非空：{path}\n为了避免误覆盖，请加 --clear-output，或换一个 --output-root。')
    path.mkdir(parents=True, exist_ok=True)

def add_or_set_text(parent: ET.Element, tag: str, text: str) -> None:
    node = parent.find(tag)
    if node is None:
        node = ET.SubElement(parent, tag)
    node.text = text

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

def format_stem(index: int, prefix: str, digits: int) -> str:
    if digits > 0:
        number = f'{index:0{digits}d}'
    else:
        number = str(index)
    prefix = prefix.strip()
    if prefix:
        return f'{prefix}_{number}'
    return number

def update_xml_fields(src_xml: Path, dst_xml: Path, new_image_name: str) -> None:
    tree = ET.parse(src_xml)
    root = tree.getroot()
    add_or_set_text(root, 'folder', 'JPEGImages')
    add_or_set_text(root, 'filename', new_image_name)
    path_node = root.find('path')
    if path_node is not None:
        root.remove(path_node)
    indent_xml(root)
    tree.write(dst_xml, encoding='utf-8', xml_declaration=True)

def convert_dataset(input_root: Path, output_root: Path, prefix: str, start_index: int, digits: int, clear_output: bool, dry_run: bool) -> Tuple[int, int, int]:
    in_images_dir = input_root / 'JPEGImages'
    in_annotations_dir = input_root / 'Annotations'
    out_images_dir = output_root / 'JPEGImages'
    out_annotations_dir = output_root / 'Annotations'
    if not in_images_dir.exists():
        raise FileNotFoundError(f'找不到输入图片目录：{in_images_dir}')
    if not in_annotations_dir.exists():
        raise FileNotFoundError(f'找不到输入 XML 目录：{in_annotations_dir}')
    if not dry_run:
        ensure_empty_or_clear(out_images_dir, clear_output=clear_output)
        ensure_empty_or_clear(out_annotations_dir, clear_output=clear_output)
    images = find_images(in_images_dir)
    xml_map = build_xml_map(in_annotations_dir)
    renamed_count = 0
    missing_xml_count = 0
    used_xml_stems = set()
    for img_path in images:
        src_xml = xml_map.get(img_path.stem)
        if src_xml is None:
            missing_xml_count += 1
            print(f'[WARN] 图片没有对应 XML，已跳过：{img_path.name}')
            continue
        used_xml_stems.add(img_path.stem)
        new_index = start_index + renamed_count
        new_stem = format_stem(index=new_index, prefix=prefix, digits=digits)
        new_image_name = new_stem + img_path.suffix.lower()
        new_xml_name = new_stem + '.xml'
        dst_img = out_images_dir / new_image_name
        dst_xml = out_annotations_dir / new_xml_name
        print(f'[PAIR] {img_path.name} + {src_xml.name}  ->  {new_image_name} + {new_xml_name}')
        if not dry_run:
            shutil.copy2(img_path, dst_img)
            update_xml_fields(src_xml=src_xml, dst_xml=dst_xml, new_image_name=new_image_name)
        renamed_count += 1
    orphan_xml_count = 0
    for stem, xml_path in sorted(xml_map.items(), key=lambda item: natural_key(item[1])):
        if stem not in used_xml_stems:
            orphan_xml_count += 1
            print(f'[WARN] XML 没有对应图片，已跳过：{xml_path.name}')
    return (renamed_count, missing_xml_count, orphan_xml_count)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Rename paired JPEGImages and Annotations files sequentially.')
    parser.add_argument('--input-root', type=Path, default=DEFAULT_INPUT_ROOT, help='输入 VOC 根目录，其下应包含 JPEGImages 和 Annotations。')
    parser.add_argument('--output-root', type=Path, default=DEFAULT_OUTPUT_ROOT, help='输出 VOC 根目录，其下生成 JPEGImages 和 Annotations。')
    parser.add_argument('--prefix', type=str, default='', help='输出文件名前缀。默认空，即 1.jpg / 1.xml。使用 --prefix train 输出 train_1.jpg / train_1.xml。')
    parser.add_argument('--digits', type=int, default=0, help='编号补零位数。默认 0，即不补零。使用 --digits 4 输出 0001。')
    parser.add_argument('--start-index', type=int, default=1, help='起始编号。默认 1。')
    parser.add_argument('--clear-output', action='store_true', help='如果输出目录已存在且非空，先清空再生成。')
    parser.add_argument('--dry-run', action='store_true', help='只打印重命名关系，不实际复制或写文件。')
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    input_root = args.input_root.resolve()
    output_root = args.output_root.resolve()
    if input_root == output_root:
        raise RuntimeError('input-root 和 output-root 不能相同。\n为了避免破坏原始数据集，本脚本只支持复制到新目录后重命名。')
    if args.digits < 0:
        raise ValueError('--digits 不能小于 0')
    if args.start_index < 0:
        raise ValueError('--start-index 不能小于 0')
    print('[INFO] input_root:', input_root)
    print('[INFO] output_root:', output_root)
    print('[INFO] prefix:', args.prefix if args.prefix else '(none)')
    print('[INFO] digits:', args.digits if args.digits > 0 else '(no padding)')
    print('[INFO] start_index:', args.start_index)
    print('[INFO] dry_run:', args.dry_run)
    renamed, missing_xml, orphan_xml = convert_dataset(input_root=input_root, output_root=output_root, prefix=args.prefix, start_index=args.start_index, digits=args.digits, clear_output=args.clear_output, dry_run=args.dry_run)
    print('\n[SUMMARY]')
    print('  renamed:', renamed)
    print('  missing_xml:', missing_xml)
    print('  orphan_xml:', orphan_xml)
    if args.dry_run:
        print('[INFO] dry-run 模式：没有实际复制或写入文件。')
    else:
        print(f'[OUTPUT] 已输出到：{output_root}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
