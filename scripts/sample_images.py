#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import re
import shutil
from pathlib import Path
from typing import List, Optional
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

def natural_key(path: Path):
    text = str(path)
    return [int(s) if s.isdigit() else s.lower() for s in re.split('(\\d+)', text)]

def find_images(input_dir: Path, recursive: bool) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f'找不到输入目录：{input_dir}')
    if not input_dir.is_dir():
        raise NotADirectoryError(f'输入路径不是文件夹：{input_dir}')
    if recursive:
        images = [p for p in input_dir.rglob('*') if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    else:
        images = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(images, key=natural_key)

def prepare_output_dir(output_dir: Path, clear_output: bool) -> None:
    if output_dir.exists():
        if clear_output:
            shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

def make_unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    parent = path.parent
    idx = 1
    while True:
        candidate = parent / f'{stem}_{idx:03d}{suffix}'
        if not candidate.exists():
            return candidate
        idx += 1

def copy_or_move_file(src: Path, dst: Path, move: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copy2(src, dst)

def sample_images(images: List[Path], count: int, seed: Optional[int]) -> List[Path]:
    if count <= 0:
        raise ValueError('--count 必须大于 0')
    if count > len(images):
        raise ValueError(f'要抽取的数量 count={count} 大于可用图片数量 {len(images)}。\n请减小 --count，或增加输入图片数量。')
    rng = random.Random(seed)
    return rng.sample(images, count)

def output_name_for_image(src: Path, index: int, rename: bool, prefix: str, digits: int, keep_ext: bool, output_ext: str) -> str:
    if not rename:
        return src.name
    if keep_ext:
        ext = src.suffix.lower()
    else:
        ext = output_ext.lower()
        if not ext.startswith('.'):
            ext = '.' + ext
    return f'{prefix}_{index:0{digits}d}{ext}'

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Randomly sample images from an input folder to an output folder.')
    parser.add_argument('--input-dir', type=Path, required=True, help='输入图片文件夹。')
    parser.add_argument('--output-dir', type=Path, required=True, help='输出图片文件夹。')
    parser.add_argument('--count', type=int, required=True, help='随机抽取图片数量。')
    parser.add_argument('--seed', type=int, default=None, help='随机种子，例如 --seed 42。')
    parser.add_argument('--recursive', action='store_true', help='递归读取 input-dir 下所有子文件夹中的图片。')
    parser.add_argument('--clear-output', action='store_true', help='抽样前清空输出目录。')
    parser.add_argument('--move', action='store_true', help='移动文件而不是复制文件。谨慎使用。')
    parser.add_argument('--rename', action='store_true', help='输出时按顺序重命名。默认保持原文件名。')
    parser.add_argument('--prefix', type=str, default='sample', help='使用 --rename 时的输出文件名前缀。')
    parser.add_argument('--digits', type=int, default=5, help='使用 --rename 时的编号位数。默认 5。')
    parser.add_argument('--start-index', type=int, default=1, help='使用 --rename 时的起始编号。默认 1。')
    parser.add_argument('--not-keep-ext', action='store_true', help='使用 --rename 时不保留原后缀，统一使用 --output-ext。')
    parser.add_argument('--output-ext', type=str, default='.jpg', help='统一输出后缀。注意：只改文件名后缀，不转换图片编码。')
    parser.add_argument('--dry-run', action='store_true', help='只打印抽样结果，不实际复制或移动文件。')
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if input_dir == output_dir:
        raise RuntimeError('input-dir 和 output-dir 不能相同，避免误操作。')
    if args.digits <= 0:
        raise ValueError('--digits 必须大于 0')
    if args.start_index < 0:
        raise ValueError('--start-index 不能小于 0')
    print('[INFO] input_dir:', input_dir)
    print('[INFO] output_dir:', output_dir)
    print('[INFO] count:', args.count)
    print('[INFO] seed:', args.seed)
    print('[INFO] recursive:', args.recursive)
    print('[INFO] move:', args.move)
    print('[INFO] rename:', args.rename)
    print('[INFO] dry_run:', args.dry_run)
    images = find_images(input_dir, recursive=args.recursive)
    if not images:
        print('[WARN] 输入目录中没有找到图片。支持后缀：', sorted(IMAGE_EXTS))
        return 0
    print(f'[INFO] 输入图片总数：{len(images)}')
    selected = sample_images(images, count=args.count, seed=args.seed)
    if not args.dry_run:
        prepare_output_dir(output_dir, clear_output=args.clear_output)
    for out_i, src in enumerate(selected, start=args.start_index):
        out_name = output_name_for_image(src=src, index=out_i, rename=args.rename, prefix=args.prefix, digits=args.digits, keep_ext=not args.not_keep_ext, output_ext=args.output_ext)
        dst = output_dir / out_name
        if not args.rename:
            dst = make_unique_path(dst)
        print(f'[SAMPLE] {src.name} -> {dst.name}')
        if not args.dry_run:
            copy_or_move_file(src, dst, move=args.move)
    print(f'[DONE] 已抽取图片数量：{len(selected)}')
    if args.dry_run:
        print('[INFO] dry-run 模式：没有实际复制或移动文件。')
    else:
        print(f'[OUTPUT] {output_dir}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
