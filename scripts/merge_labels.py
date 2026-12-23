import argparse
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

REQUIRED_COLS = {"image", "orig_w", "orig_h", "status", "near_x", "near_y"}
OUT_FIELDS = ["image", "rel_path", "member", "video_id", "orig_w", "orig_h", "near_x", "near_y"]
CSV_NAME_RE = re.compile(r"^labels_(TV\d+)\.csv$")
FRAME_RE = re.compile(r"^(.*)_f(\d+)\.[^.]+$")


def parse_video_frame(filename: str) -> tuple[str, int]:
    m = FRAME_RE.match(filename)
    if m:
        return m.group(1), int(m.group(2))
    return Path(filename).stem, -1


def write_csv(path: Path, rows: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=OUT_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description="Gop cac file labels_TVx.csv va chia train/val")
    parser.add_argument("--batches-dir", default="data/dataset_v1/label_batches")
    parser.add_argument("--out-dir", default="data/dataset_v1/merged")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    if not (0.0 <= args.val_ratio < 1.0):
        raise SystemExit("[LOI] --val-ratio phai nam trong khoang [0.0, 1.0)")

    batches_dir = Path(args.batches_dir)
    csv_files = sorted(p for p in batches_dir.rglob("labels_TV*.csv") if CSV_NAME_RE.match(p.name))
    if not csv_files:
        raise SystemExit(f"[LOI] Khong tim thay file labels_TVx.csv nao trong {batches_dir}")

    print("Tim thay cac file nhan:")
    seen_images: dict[str, str] = {}
    ok_rows: list[dict] = []
    skipped = 0
    bad_rows = 0
    leaks = []

    for csv_path in csv_files:
        member = CSV_NAME_RE.match(csv_path.name).group(1)
        print(f"  - {csv_path} ({member})")

        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            cols = set(reader.fieldnames or [])
            if not REQUIRED_COLS.issubset(cols):
                raise SystemExit(
                    f"[LOI SCHEMA] {csv_path} thieu cot {sorted(REQUIRED_COLS - cols)}. "
                    f"Hien co: {sorted(cols)} (kiem tra co phai file 2 diem cu khong?)"
                )

            for r in reader:
                name = (r.get("image") or "").strip()
                if not name:
                    continue
                if "denmark" in name.lower():
                    leaks.append((member, name))
                if name in seen_images:
                    print(f"  [WARN] Trung anh {name} ({seen_images[name]} vs {member}), giu ban dau tien.")
                    continue
                seen_images[name] = member

                status = (r.get("status") or "").strip().lower()
                if status != "ok":
                    skipped += 1
                    continue

                try:
                    ow, oh = int(r["orig_w"]), int(r["orig_h"])
                    nx, ny = int(r["near_x"]), int(r["near_y"])
                except (TypeError, ValueError):
                    bad_rows += 1
                    continue

                if not (0 <= nx < ow and 0 <= ny < oh):
                    bad_rows += 1
                    continue

                video_id, frame_idx = parse_video_frame(name)
                rel_path = (batches_dir / member / name).as_posix()
                ok_rows.append({
                    "image": name,
                    "rel_path": rel_path,
                    "member": member,
                    "video_id": video_id,
                    "orig_w": ow,
                    "orig_h": oh,
                    "near_x": nx,
                    "near_y": ny,
                    "_frame_idx": frame_idx,
                })

    if leaks:
        raise SystemExit(f"[CANH BAO LEAK] Phat hien {len(leaks)} anh test (denmark) trong tap train: {leaks[:3]}")

    # Chia train/val theo cum thoi gian cuoi trong tung video (giam ro ri frame ke nhau)
    by_video: dict[str, list[dict]] = defaultdict(list)
    for row in ok_rows:
        by_video[row["video_id"]].append(row)

    train_rows, val_rows = [], []
    for video_id in sorted(by_video):
        v_rows = sorted(by_video[video_id], key=lambda x: (x["_frame_idx"], x["image"]))
        if args.val_ratio > 0 and len(v_rows) >= 2:
            n_val = max(1, int(round(len(v_rows) * args.val_ratio)))
            n_val = min(n_val, len(v_rows) - 1)
            train_rows.extend(v_rows[:-n_val])
            val_rows.extend(v_rows[-n_val:])
        else:
            train_rows.extend(v_rows)

    for grp in (ok_rows, train_rows, val_rows):
        for r in grp:
            r.pop("_frame_idx", None)

    out_dir = Path(args.out_dir)
    write_csv(out_dir / "merged_all.csv", ok_rows)
    write_csv(out_dir / "train.csv", train_rows)
    write_csv(out_dir / "val.csv", val_rows)

    print(f"\nXONG! Hop le (ok): {len(ok_rows)} | Skip: {skipped} | Loi toa do: {bad_rows}")
    print(f"Theo thanh vien: {dict(sorted(Counter(r['member'] for r in ok_rows).items()))}")
    print(f"Theo video:      {dict(sorted(Counter(r['video_id'] for r in ok_rows).items()))}")
    print(f"Da xuat: {out_dir}/merged_all.csv ({len(ok_rows)}) | train.csv ({len(train_rows)}) | val.csv ({len(val_rows)})")


if __name__ == "__main__":
    main()