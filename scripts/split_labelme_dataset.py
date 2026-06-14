#!/usr/bin/env python3
from __future__ import annotations

import argparse
import random
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple
IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}

@dataclass(frozen=True)
class Sample:
    image: Path
    json_path: Optional[Path]

def natural_key(path: Path):
    text = path.stem
    return [int(s) if s.isdigit() else s.lower() for s in re.split('(\\d+)', text)]

def find_images(input_dir: Path, recursive: bool=False) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f'找不到输入目录：{input_dir}')
    if not input_dir.is_dir():
        raise NotADirectoryError(f'输入路径不是文件夹：{input_dir}')
    iterator = input_dir.rglob('*') if recursive else input_dir.iterdir()
    images = [p for p in iterator if p.is_file() and p.suffix.lower() in IMAGE_EXTS]
    return sorted(images, key=natural_key)

def find_json_for_image(image_path: Path) -> Optional[Path]:
    p = image_path.with_suffix('.json')
    if p.exists():
        return p
    p = image_path.with_suffix('.JSON')
    if p.exists():
        return p
    return None

def collect_samples(input_dir: Path, recursive: bool, allow_missing_json: bool) -> Tuple[List[Sample], int, int]:
    images = find_images(input_dir, recursive=recursive)
    samples: List[Sample] = []
    missing_json = 0
    skipped = 0
    for image_path in images:
        json_path = find_json_for_image(image_path)
        if json_path is None:
            missing_json += 1
            if not allow_missing_json:
                skipped += 1
                print(f'[WARN] 图片没有同名 json，已跳过：{image_path.name}')
                continue
        samples.append(Sample(image=image_path, json_path=json_path))
    return (samples, missing_json, skipped)

def prepare_output_dir(path: Path, clear_output: bool) -> None:
    if path.exists() and any(path.iterdir()):
        if clear_output:
            shutil.rmtree(path)
        else:
            raise RuntimeError(f'输出目录已存在且非空：{path}\n为了避免误覆盖，请加 --clear-output，或换一个输出目录。')
    path.mkdir(parents=True, exist_ok=True)

def sample_subset(samples: List[Sample], count: Optional[int], seed: Optional[int]) -> List[Sample]:
    if count is None:
        return list(samples)
    if count <= 0:
        raise ValueError('--total-count 必须大于 0')
    if count > len(samples):
        raise ValueError(f'--total-count={count} 大于可用样本总数 {len(samples)}')
    rng = random.Random(seed)
    return rng.sample(samples, count)

def split_samples(samples: List[Sample], val_ratio: float, val_count: Optional[int], train_count: Optional[int], total_count: Optional[int], seed: Optional[int]) -> Tuple[List[Sample], List[Sample]]:
    if not samples:
        raise RuntimeError('没有可用样本，无法划分。')
    subset = sample_subset(samples, total_count, seed)
    total = len(subset)
    if total < 2:
        raise RuntimeError('抽样后样本少于 2，无法划分 train/val。')
    rng = random.Random(seed)
    if train_count is not None and train_count <= 0:
        raise ValueError('--train-count 必须大于 0')
    if val_count is not None and val_count <= 0:
        raise ValueError('--val-count 必须大于 0')
    if train_count is not None and val_count is not None:
        need = train_count + val_count
        if need > total:
            raise ValueError(f'train-count + val-count = {need} 大于可用样本数 {total}')
        selected = rng.sample(subset, need)
        val_samples = selected[:val_count]
        train_samples = selected[val_count:]
    elif val_count is not None:
        if val_count >= total:
            raise ValueError(f'--val-count={val_count} 不能大于或等于可用样本数 {total}')
        selected = list(subset)
        rng.shuffle(selected)
        val_samples = selected[:val_count]
        train_samples = selected[val_count:]
    elif train_count is not None:
        if not 0.0 < val_ratio < 1.0:
            raise ValueError('--val-ratio 必须在 0 和 1 之间，例如 0.2')
        approx_val = max(1, int(round(train_count * val_ratio / (1.0 - val_ratio))))
        need = train_count + approx_val
        if need > total:
            raise ValueError(f'按 train-count={train_count} 和 val-ratio={val_ratio} 推算需要 {need} 张，超过可用样本数 {total}。建议改用 --val-count 明确指定。')
        selected = rng.sample(subset, need)
        val_samples = selected[:approx_val]
        train_samples = selected[approx_val:]
    else:
        if not 0.0 < val_ratio < 1.0:
            raise ValueError('--val-ratio 必须在 0 和 1 之间，例如 0.2')
        n_val = max(1, min(total - 1, int(round(total * val_ratio))))
        selected = list(subset)
        rng.shuffle(selected)
        val_samples = selected[:n_val]
        train_samples = selected[n_val:]
    return (sorted(train_samples, key=lambda s: natural_key(s.image)), sorted(val_samples, key=lambda s: natural_key(s.image)))

def write_sample(sample: Sample, out_dir: Path, dry_run: bool, move: bool) -> Tuple[int, int]:
    dst_image = out_dir / sample.image.name
    if sample.json_path is not None:
        dst_json = out_dir / sample.json_path.name
        print(f"[{('MOVE' if move else 'COPY')}] {sample.image.name} + {sample.json_path.name} -> {out_dir}")
    else:
        dst_json = None
        print(f"[{('MOVE_BG' if move else 'COPY_BG')}] {sample.image.name} + no_json -> {out_dir}")
    if dry_run:
        return (1, 1 if sample.json_path is not None else 0)
    if move:
        shutil.move(str(sample.image), str(dst_image))
        if sample.json_path is not None:
            shutil.move(str(sample.json_path), str(dst_json))
    else:
        shutil.copy2(sample.image, dst_image)
        if sample.json_path is not None:
            shutil.copy2(sample.json_path, dst_json)
    return (1, 1 if sample.json_path is not None else 0)

def write_split(samples: List[Sample], out_dir: Path, dry_run: bool, move: bool) -> Tuple[int, int]:
    n_images = 0
    n_json = 0
    for sample in samples:
        image_count, json_count = write_sample(sample, out_dir, dry_run=dry_run, move=move)
        n_images += image_count
        n_json += json_count
    return (n_images, n_json)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Randomly sample and split LabelMe image+json dataset into train and val folders.')
    parser.add_argument('--input-dir', type=Path, required=True, help='输入总数据集目录。')
    parser.add_argument('--train-dir', type=Path, required=True, help='输出训练集目录。')
    parser.add_argument('--val-dir', type=Path, required=True, help='输出验证集目录。')
    parser.add_argument('--total-count', type=int, default=None, help='先从总数据中随机抽取指定数量，再划分 train/val。')
    parser.add_argument('--train-count', type=int, default=None, help='指定训练集图片数量。')
    parser.add_argument('--val-count', type=int, default=None, help='指定验证集图片数量。')
    parser.add_argument('--val-ratio', type=float, default=0.2, help='验证集比例。默认 0.2。')
    parser.add_argument('--seed', type=int, default=42, help='随机种子。默认 42。')
    parser.add_argument('--recursive', action='store_true', help='递归读取 input-dir 子文件夹。')
    parser.add_argument('--allow-missing-json', action='store_true', help='允许图片没有同名 json。')
    parser.add_argument('--clear-output', action='store_true', help='如果输出目录非空，先清空再输出。')
    parser.add_argument('--move', action='store_true', help='移动文件而不是复制文件。谨慎使用。')
    parser.add_argument('--dry-run', action='store_true', help='只打印划分结果，不实际复制或移动。')
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    train_dir = args.train_dir.resolve()
    val_dir = args.val_dir.resolve()
    if input_dir == train_dir or input_dir == val_dir:
        raise RuntimeError('input-dir 不能和 train-dir / val-dir 相同，避免破坏原始数据。')
    if train_dir == val_dir:
        raise RuntimeError('train-dir 和 val-dir 不能相同。')
    print('[INFO] input_dir:', input_dir)
    print('[INFO] train_dir:', train_dir)
    print('[INFO] val_dir:', val_dir)
    print('[INFO] total_count:', args.total_count)
    print('[INFO] train_count:', args.train_count)
    print('[INFO] val_count:', args.val_count)
    print('[INFO] val_ratio:', args.val_ratio)
    print('[INFO] seed:', args.seed)
    print('[INFO] allow_missing_json:', args.allow_missing_json)
    print('[INFO] dry_run:', args.dry_run)
    samples, missing_json, skipped = collect_samples(input_dir=input_dir, recursive=args.recursive, allow_missing_json=args.allow_missing_json)
    if not samples:
        raise RuntimeError('没有找到可用图片样本。')
    print('[INFO] 可用图片样本数:', len(samples))
    print('[INFO] 缺失 json 的图片数:', missing_json)
    print('[INFO] 因缺失 json 被跳过:', skipped)
    train_samples, val_samples = split_samples(samples=samples, val_ratio=args.val_ratio, val_count=args.val_count, train_count=args.train_count, total_count=args.total_count, seed=args.seed)
    print('[INFO] 实际 train 图片数:', len(train_samples))
    print('[INFO] 实际 val 图片数:', len(val_samples))
    print('[INFO] 实际总输出图片数:', len(train_samples) + len(val_samples))
    if not args.dry_run:
        prepare_output_dir(train_dir, clear_output=args.clear_output)
        prepare_output_dir(val_dir, clear_output=args.clear_output)
    train_images, train_json = write_split(train_samples, train_dir, dry_run=args.dry_run, move=args.move)
    val_images, val_json = write_split(val_samples, val_dir, dry_run=args.dry_run, move=args.move)
    print('\n[SUMMARY]')
    print('  available_samples:', len(samples))
    print('  missing_json:', missing_json)
    print('  skipped_missing_json:', skipped)
    print('  train_images:', train_images)
    print('  train_json:', train_json)
    print('  val_images:', val_images)
    print('  val_json:', val_json)
    print('  output_total_images:', train_images + val_images)
    if args.dry_run:
        print('[INFO] dry-run 模式：没有实际复制或移动文件。')
    else:
        print('[OUTPUT] train:', train_dir)
        print('[OUTPUT] val:', val_dir)
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
