#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample images from each leaf directory and flatten them into one output directory.")
    parser.add_argument("--input-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--count-per-leaf", type=int, default=None, help="Number sampled from each leaf directory. Omit to copy all images.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--on-duplicate", choices=["error", "skip", "suffix"], default="error")
    parser.add_argument("--clear-output", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def leaf_image_dirs(root: Path) -> list[Path]:
    candidates = [p for p in [root, *root.rglob("*")] if p.is_dir() and any(x.is_file() and x.suffix.lower() in IMAGE_EXTS for x in p.iterdir())]
    return sorted([p for p in candidates if not any(other != p and p in other.parents for other in candidates)], key=lambda p: str(p).lower())


def unique_path(path: Path) -> Path:
    index = 1
    while True:
        candidate = path.with_name(f"{path.stem}__dup{index:03d}{path.suffix}")
        if not candidate.exists():
            return candidate
        index += 1


def main() -> int:
    args = parse_args()
    source = args.input_root.resolve()
    output = args.output_dir.resolve()
    if not source.exists():
        raise FileNotFoundError(source)
    if source == output:
        raise ValueError("input-root and output-dir must be different")
    if args.count_per_leaf is not None and args.count_per_leaf <= 0:
        raise ValueError("count-per-leaf must be greater than zero")
    if output.exists() and any(output.iterdir()):
        if args.clear_output and not args.dry_run:
            shutil.rmtree(output)
        elif not args.dry_run:
            raise RuntimeError("output directory is not empty; use --clear-output")
    if not args.dry_run:
        output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)
    rows = []
    for folder in leaf_image_dirs(source):
        images = sorted([p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS])
        selected = images if args.count_per_leaf is None or len(images) <= args.count_per_leaf else rng.sample(images, args.count_per_leaf)
        for image in sorted(selected):
            destination = output / image.name
            if destination.exists():
                if args.on_duplicate == "skip":
                    continue
                if args.on_duplicate == "suffix":
                    destination = unique_path(destination)
                else:
                    raise FileExistsError(destination)
            print(f"[COPY] {image} -> {destination.name}")
            if not args.dry_run:
                shutil.copy2(image, destination)
            rows.append({"output_name": destination.name, "source_path": str(image), "leaf_dir": str(folder.relative_to(source))})
    if not args.dry_run:
        with (output / "sample_manifest.csv").open("w", newline="", encoding="utf-8-sig") as file:
            writer = csv.DictWriter(file, fieldnames=["output_name", "source_path", "leaf_dir"])
            writer.writeheader(); writer.writerows(rows)
    print(f"[DONE] selected={len(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
