#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import List
DEFAULT_PROJECT_ROOT = Path.cwd()
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

def get_project_root() -> Path:
    if DEFAULT_PROJECT_ROOT.exists():
        return DEFAULT_PROJECT_ROOT
    return Path(__file__).resolve().parents[1]

def natural_key(path: Path):
    text = path.stem
    return [int(s) if s.isdigit() else s.lower() for s in re.split('(\\d+)', text)]

def find_images(input_dir: Path, recursive: bool=False) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f'找不到输入图片目录：{input_dir}')
    if recursive:
        images = [p for p in input_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        images = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(images, key=natural_key)

def ensure_output_dir(output_dir: Path, clear_output: bool) -> None:
    if output_dir.exists():
        has_content = any(output_dir.iterdir())
        if has_content:
            if clear_output:
                shutil.rmtree(output_dir)
            else:
                raise RuntimeError(f'输出目录已存在且非空：{output_dir}\n为了避免误覆盖，请加 --clear-output，或换一个 --output-dir。')
    output_dir.mkdir(parents=True, exist_ok=True)

def format_stem(index: int, prefix: str, digits: int) -> str:
    number = f'{index:0{digits}d}' if digits > 0 else str(index)
    prefix = prefix.strip()
    return f'{prefix}_{number}' if prefix else number

def rename_images_copy(images: List[Path], output_dir: Path, prefix: str, digits: int, start_index: int, keep_ext: bool, output_ext: str, dry_run: bool) -> int:
    count = 0
    for i, src_img in enumerate(images, start=start_index):
        if keep_ext:
            ext = src_img.suffix.lower()
        else:
            ext = output_ext.lower()
            if not ext.startswith('.'):
                ext = '.' + ext
        new_name = format_stem(index=i, prefix=prefix, digits=digits) + ext
        dst_img = output_dir / new_name
        print(f'[RENAME] {src_img.name}  ->  {new_name}')
        if not dry_run:
            shutil.copy2(src_img, dst_img)
        count += 1
    return count

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Rename image files sequentially. Images only; no XML/JSON/TXT processing.')
    parser.add_argument('--project-root', type=Path, default=get_project_root(), help='工程根目录。默认使用当前工作目录。')
    parser.add_argument('--input-dir', type=Path, required=True, help='输入图片目录。可以是绝对路径，也可以是相对 project-root 的路径。')
    parser.add_argument('--output-dir', type=Path, required=True, help='输出图片目录。可以是绝对路径，也可以是相对 project-root 的路径。')
    parser.add_argument('--prefix', type=str, default='', help='输出文件名前缀。默认空，即 1.jpg。使用 --prefix train 输出 train_1.jpg。')
    parser.add_argument('--digits', type=int, default=0, help='编号补零位数。默认 0，即不补零。使用 --digits 4 输出 0001.jpg。')
    parser.add_argument('--start-index', type=int, default=1, help='起始编号。默认 1。')
    parser.add_argument('--recursive', action='store_true', help='递归读取 input-dir 下所有子文件夹中的图片。默认只读取当前文件夹。')
    parser.add_argument('--clear-output', action='store_true', help='如果输出目录非空，先清空再生成。')
    parser.add_argument('--dry-run', action='store_true', help='只打印重命名关系，不实际复制文件。')
    parser.add_argument('--not-keep-ext', action='store_true', help='不保留原图片后缀，统一使用 --output-ext 指定的后缀。')
    parser.add_argument('--output-ext', type=str, default='.jpg', help='当使用 --not-keep-ext 时，统一输出的后缀。注意：脚本只是改文件名后缀，不转换图片编码。')
    return parser.parse_args()

def resolve_path(project_root: Path, path: Path) -> Path:
    if path.is_absolute():
        return path.resolve()
    return (project_root / path).resolve()

def main() -> int:
    args = parse_args()
    project_root = args.project_root.resolve()
    input_dir = resolve_path(project_root, args.input_dir)
    output_dir = resolve_path(project_root, args.output_dir)
    if input_dir == output_dir:
        raise RuntimeError('input-dir 和 output-dir 不能相同。\n本脚本默认采用复制到新目录的方式，避免破坏原始图片。')
    if args.digits < 0:
        raise ValueError('--digits 不能小于 0')
    if args.start_index < 0:
        raise ValueError('--start-index 不能小于 0')
    print('[INFO] project_root:', project_root)
    print('[INFO] input_dir:', input_dir)
    print('[INFO] output_dir:', output_dir)
    print('[INFO] prefix:', args.prefix if args.prefix else '(none)')
    print('[INFO] digits:', args.digits if args.digits > 0 else '(no padding)')
    print('[INFO] start_index:', args.start_index)
    print('[INFO] recursive:', args.recursive)
    print('[INFO] dry_run:', args.dry_run)
    images = find_images(input_dir, recursive=args.recursive)
    if not images:
        print('[WARN] 输入目录中没有找到图片。')
        return 0
    print(f'[INFO] 找到图片数量：{len(images)}')
    if not args.dry_run:
        ensure_output_dir(output_dir, clear_output=args.clear_output)
    count = rename_images_copy(images=images, output_dir=output_dir, prefix=args.prefix, digits=args.digits, start_index=args.start_index, keep_ext=not args.not_keep_ext, output_ext=args.output_ext, dry_run=args.dry_run)
    print(f'[DONE] 已处理图片数量：{count}')
    if args.dry_run:
        print('[INFO] dry-run 模式：没有实际复制或写入文件。')
    else:
        print(f'[OUTPUT] 已输出到：{output_dir}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
