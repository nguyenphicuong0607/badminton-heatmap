import argparse
import random
import shutil
from pathlib import Path
import cv2
import numpy as np


def compute_median_bg(video_path: Path, n_samples: int = 40) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(0, total - 1), num=min(n_samples, max(1, total)), dtype=int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if not frames:
        raise RuntimeError(f"Khong doc duoc frame tu {video_path}")
    return np.median(np.stack(frames, axis=0), axis=0).astype(np.uint8)


def extract_video(
    video_path: Path,
    tmp_dir: Path,
    bg_dir: Path,
    interval_sec: float,
    match_thresh: float,
    max_per_video: int,
):
    bg_full = compute_median_bg(video_path, n_samples=40)
    bg_path = bg_dir / f"{video_path.stem}_bg.png"
    cv2.imwrite(str(bg_path), bg_full)

    small_w = 320
    small_h = max(1, int(round(bg_full.shape[0] * (small_w / bg_full.shape[1]))))
    bg_small = cv2.resize(bg_full, (small_w, small_h)).astype(np.int16)

    cap = cv2.VideoCapture(str(video_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, int(round(fps * interval_sec)))

    print(f"\n==> {video_path.name} | {fps:.2f}fps | step={step} (~{interval_sec}s)")
    kept, scanned, rejected, idx = [], 0, 0, 0

    while True:
        if not cap.grab():
            break
        if idx % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                scanned += 1
                f_small = cv2.resize(frame, (small_w, small_h)).astype(np.int16)
                match_ratio = float((np.abs(f_small - bg_small).mean(axis=2) < 22).mean())
                if match_ratio >= match_thresh:
                    out_file = tmp_dir / f"{video_path.stem}_f{idx:06d}.jpg"
                    cv2.imwrite(str(out_file), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                    kept.append(out_file)
                else:
                    rejected += 1
        idx += 1
    cap.release()

    print(f"    Quet: {scanned} | Giu: {len(kept)} | Loai (can canh/replay): {rejected} | bg: {bg_path.name}")

    if len(kept) > max_per_video:
        chosen = set(np.linspace(0, len(kept) - 1, num=max_per_video, dtype=int).tolist())
        final_kept = []
        for i, p in enumerate(kept):
            if i in chosen:
                final_kept.append(p)
            else:
                p.unlink(missing_ok=True)
        kept = final_kept
        print(f"    Chon deu con: {len(kept)} frame")

    return kept


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("videos", nargs="+", help="Danh sach video TRAIN (KHONG truyen video test!)")
    parser.add_argument("--out-dir", default="data/dataset_v1")
    parser.add_argument("--interval-sec", type=float, default=1.5)
    parser.add_argument("--match-thresh", type=float, default=0.70)
    parser.add_argument("--max-per-video", type=int, default=250)
    args = parser.parse_args()

    out_root = Path(args.out_dir)
    tmp_dir = out_root / "_tmp"
    bg_dir = out_root / "bg_temp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    bg_dir.mkdir(parents=True, exist_ok=True)

    all_kept = []
    for vp in args.videos:
        p = Path(vp)
        if p.exists():
            all_kept.extend(
                extract_video(p, tmp_dir, bg_dir, args.interval_sec, args.match_thresh, args.max_per_video)
            )
        else:
            print(f"[SKIP] Khong tim thay: {p}")

    random.seed(42)
    random.shuffle(all_kept)
    batches_dir = out_root / "label_batches"
    for member in ["TV1", "TV2", "TV3", "TV4"]:
        (batches_dir / member).mkdir(parents=True, exist_ok=True)

    for i, p in enumerate(all_kept):
        member = f"TV{(i % 4) + 1}"
        shutil.move(str(p), str(batches_dir / member / p.name))

    shutil.rmtree(tmp_dir, ignore_errors=True)
    print(f"\nXONG! Tong {len(all_kept)} frame -> chia deu vao {batches_dir}/TV1..TV4")


if __name__ == "__main__":
    main()