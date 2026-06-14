#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
from pathlib import Path
from typing import List, Optional, Tuple
DEFAULT_INPUT_DIR = Path('data/videos')
DEFAULT_OUTPUT_DIR = Path('outputs/frames')
VIDEO_EXTS = {'.mp4', '.avi', '.mov', '.mkv', '.mjpeg', '.mjpg', '.mpeg', '.mpg'}

def natural_key(path: Path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split('(\\d+)', path.stem)]

def find_videos(input_dir: Path, recursive: bool=False) -> List[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f'找不到输入视频目录：{input_dir}')
    if recursive:
        videos = [p for p in input_dir.rglob('*') if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    else:
        videos = [p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS]
    return sorted(videos, key=natural_key)

def prepare_output_dir(output_dir: Path, clear_output: bool) -> None:
    if output_dir.exists() and any(output_dir.iterdir()):
        if clear_output:
            shutil.rmtree(output_dir)
        else:
            raise RuntimeError(f'输出目录已存在且非空：{output_dir}\n为了避免覆盖旧数据，请加 --clear-output，或换一个 --output-dir。')
    output_dir.mkdir(parents=True, exist_ok=True)

def calc_sample_interval(video_fps: float, every_n: int, target_fps: Optional[float]) -> int:
    if target_fps is not None and target_fps > 0 and video_fps and (video_fps > 0):
        return max(1, int(round(video_fps / target_fps)))
    return max(1, int(every_n))

def extract_from_one_video(video_path: Path, output_dir: Path, prefix: str, start_index: int, digits: int, every_n: int, target_fps: Optional[float], resize: Optional[Tuple[int, int]], jpg_quality: int, dry_run: bool) -> Tuple[int, int]:
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f'[WARN] OpenCV 无法打开视频，已跳过：{video_path}')
        return (0, start_index)
    video_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    interval = calc_sample_interval(video_fps, every_n=every_n, target_fps=target_fps)
    print(f'\n[VIDEO] {video_path.name}')
    print(f'        fps={video_fps:.3f}, total_frames={total_frames}, interval={interval}')
    frame_id = 0
    saved_count = 0
    out_index = start_index
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_id % interval == 0:
            if resize is not None:
                w, h = resize
                frame = cv2.resize(frame, (w, h), interpolation=cv2.INTER_AREA)
            out_name = f'{prefix}_{out_index:0{digits}d}.jpg'
            out_path = output_dir / out_name
            if dry_run:
                print(f'[DRY] frame={frame_id} -> {out_name}')
            else:
                params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpg_quality)]
                if not cv2.imwrite(str(out_path), frame, params):
                    print(f'[WARN] 保存失败：{out_path}')
                else:
                    print(f'[SAVE] frame={frame_id} -> {out_name}')
            saved_count += 1
            out_index += 1
        frame_id += 1
    cap.release()
    print(f'[DONE] {video_path.name}: saved={saved_count}')
    return (saved_count, out_index)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description='Extract image frames from videos for object detection dataset.')
    parser.add_argument('--input-dir', type=Path, default=DEFAULT_INPUT_DIR, help='输入视频目录。')
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT_DIR, help='抽帧图片输出目录。')
    parser.add_argument('--prefix', type=str, default='frame', help='输出图片名前缀。默认 frame。')
    parser.add_argument('--digits', type=int, default=6, help='编号位数。默认 6，即 000001。')
    parser.add_argument('--start-index', type=int, default=1, help='起始编号。默认 1。')
    parser.add_argument('--every-n', type=int, default=5, help='每隔 N 帧抽 1 帧。默认 5。')
    parser.add_argument('--target-fps', type=float, default=None, help='按目标抽帧帧率抽取，例如 2 表示每秒约 2 张。设置后优先于 --every-n。')
    parser.add_argument('--resize', nargs=2, type=int, metavar=('WIDTH', 'HEIGHT'), default=None, help='可选缩放尺寸，例如 --resize 320 240。默认不缩放。')
    parser.add_argument('--jpg-quality', type=int, default=95, help='JPG 保存质量，1~100。默认 95。')
    parser.add_argument('--recursive', action='store_true', help='递归读取输入目录下所有子文件夹的视频。')
    parser.add_argument('--clear-output', action='store_true', help='如果输出目录非空，先清空再生成。')
    parser.add_argument('--dry-run', action='store_true', help='只打印抽帧关系，不实际保存图片。')
    return parser.parse_args()

def main() -> int:
    args = parse_args()
    input_dir = args.input_dir.resolve()
    output_dir = args.output_dir.resolve()
    if args.digits <= 0:
        raise ValueError('--digits 必须大于 0')
    if args.start_index < 0:
        raise ValueError('--start-index 不能小于 0')
    if args.every_n <= 0:
        raise ValueError('--every-n 必须大于 0')
    if not 1 <= args.jpg_quality <= 100:
        raise ValueError('--jpg-quality 必须在 1~100 之间')
    resize = None
    if args.resize is not None:
        w, h = args.resize
        if w <= 0 or h <= 0:
            raise ValueError('--resize 的 WIDTH 和 HEIGHT 必须大于 0')
        resize = (w, h)
    print('[INFO] input_dir:', input_dir)
    print('[INFO] output_dir:', output_dir)
    print('[INFO] prefix:', args.prefix)
    print('[INFO] every_n:', args.every_n)
    print('[INFO] target_fps:', args.target_fps)
    print('[INFO] resize:', resize)
    print('[INFO] dry_run:', args.dry_run)
    videos = find_videos(input_dir, recursive=args.recursive)
    if not videos:
        print('[WARN] 输入目录中没有找到视频文件。')
        print('[WARN] 支持后缀：', sorted(VIDEO_EXTS))
        return 0
    print(f'[INFO] 找到视频数量：{len(videos)}')
    if not args.dry_run:
        prepare_output_dir(output_dir, clear_output=args.clear_output)
    next_index = args.start_index
    total_saved = 0
    for video_path in videos:
        saved, next_index = extract_from_one_video(video_path=video_path, output_dir=output_dir, prefix=args.prefix, start_index=next_index, digits=args.digits, every_n=args.every_n, target_fps=args.target_fps, resize=resize, jpg_quality=args.jpg_quality, dry_run=args.dry_run)
        total_saved += saved
    print('\n[SUMMARY]')
    print(f'  videos: {len(videos)}')
    print(f'  saved_images: {total_saved}')
    if args.dry_run:
        print('[INFO] dry-run 模式：没有实际保存图片。')
    else:
        print(f'[OUTPUT] {output_dir}')
    return 0
if __name__ == '__main__':
    raise SystemExit(main())
