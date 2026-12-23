import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
import cv2
import numpy as np


def imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def detect_near_player(
    frame: np.ndarray,
    bg: np.ndarray,
    diff_thresh: int = 28,
    use_shadow_filter: bool = True,
    min_area_ratio: float = 0.0020,
    roi_xmin: float = 0.08,
    roi_xmax: float = 0.92,
    roi_ymin: float = 0.50,
    roi_ymax: float = 0.99,
):
    h, w = frame.shape[:2]

    # 1. Tru nen (max channel diff giua frame va anh nen median)
    diff = np.abs(frame.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    fg_bool = diff > diff_thresh

    # 2. Loc bong do bang he mau HSV (cung hue/sat, chi giam do sang vua phai)
    if use_shadow_filter:
        f_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        b_hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)

        hf = f_hsv[..., 0].astype(np.int16)
        hb = b_hsv[..., 0].astype(np.int16)
        dh = np.abs(hf - hb)
        dh = np.minimum(dh, 180 - dh)

        ds = np.abs(f_hsv[..., 1].astype(np.int16) - b_hsv[..., 1].astype(np.int16))
        vf = f_hsv[..., 2].astype(np.float32)
        vb = b_hsv[..., 2].astype(np.float32)
        v_ratio = vf / np.maximum(vb, 1.0)

        is_shadow = (v_ratio >= 0.48) & (v_ratio <= 0.96) & (ds <= 45) & (dh <= 20)
        fg_bool = fg_bool & (~is_shadow)

    fg = fg_bool.astype(np.uint8) * 255
    # Bo mep tren cung (tran nha / khan dai xa)
    fg[: int(0.30 * h), :] = 0

    # 3. Loc nhieu va noi than voi chan bi dut quang (vd: quan cung mau san)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 13))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)

    # 4. Gom vung lien thong va chon khoi VDV lon nhat o vung san gan
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    min_area = min_area_ratio * (w * h)

    best_cid = -1
    best_area = 0
    for cid in range(1, num):
        x, y, bw, bh, area = stats[cid]
        if area < min_area:
            continue
        cx = float(centroids[cid][0])
        bottom_y = y + bh - 1
        if not (roi_xmin * w <= cx <= roi_xmax * w):
            continue
        if not (roi_ymin * h <= bottom_y <= roi_ymax * h):
            continue
        if area > best_area:
            best_area = int(area)
            best_cid = cid

    if best_cid == -1:
        return None, fg

    x, y, bw, bh, _ = stats[best_cid]
    roi_lbl = labels[y : y + bh, x : x + bw]
    ys, xs = np.where(roi_lbl == best_cid)

    # 5. Lay trung vi ngang cua 15% hang thap nhat (giua 2 ban chan, tranh lech theo vot)
    bot_rows = max(3, int(round(0.15 * bh)))
    bot_thresh = max(0, bh - bot_rows)
    sel = ys >= bot_thresh
    pred_x = max(0, min(w - 1, int(round(x + float(np.median(xs[sel]))))))
    pred_y = max(0, min(h - 1, int(y + int(ys.max()))))

    bbox = (int(x), int(y), int(bw), int(bh))
    return (pred_x, pred_y, bbox, best_area), fg


def main():
    parser = argparse.ArgumentParser(description="Danh gia baseline detector (0% pretrained) tren CSV nhan")
    parser.add_argument("--csv", default="data/dataset_v1/merged/train.csv", help="File CSV (nen tinh chinh tren train.csv)")
    parser.add_argument("--bg-dir", default="data/dataset_v1/bg_temp")
    parser.add_argument("--diff-thresh", type=int, default=28)
    parser.add_argument("--no-shadow-filter", action="store_true")
    parser.add_argument("--save-vis", default=None, help="Thu muc xuat anh minh hoa de soi loi")
    args = parser.parse_args()

    csv_path = Path(args.csv)
    bg_dir = Path(args.bg_dir)
    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8", newline="")))
    if not rows:
        raise SystemExit(f"[LOI] File CSV rong: {csv_path}")

    bg_cache: dict[str, np.ndarray] = {}
    results = []
    missed = 0
    by_video = defaultdict(list)

    for r in rows:
        vid = r["video_id"]
        if vid not in bg_cache:
            bg_p = bg_dir / f"{vid}_bg.png"
            bg = imread_unicode(bg_p)
            if bg is None:
                raise SystemExit(f"[LOI] Khong tim thay anh nen: {bg_p}")
            bg_cache[vid] = bg

        img_p = Path(r["rel_path"])
        frame = imread_unicode(img_p)
        if frame is None:
            continue
        bg = bg_cache[vid]
        if frame.shape[:2] != bg.shape[:2]:
            bg = cv2.resize(bg, (frame.shape[1], frame.shape[0]))

        gt_x, gt_y = int(r["near_x"]), int(r["near_y"])
        oh = frame.shape[0]
        pred, _ = detect_near_player(
            frame,
            bg,
            diff_thresh=args.diff_thresh,
            use_shadow_filter=not args.no_shadow_filter,
        )

        if pred is None:
            missed += 1
            by_video[vid].append(None)
            results.append((math.inf, r, None, frame))
        else:
            px, py, bbox, _ = pred
            err = math.hypot(px - gt_x, py - gt_y)
            by_video[vid].append((err, err / oh * 100.0))
            results.append((err, r, (px, py, bbox), frame))

    total = len(results)
    errs = [e for e, _, pred, _ in results if pred is not None]
    errs_pct = [e / int(r["orig_h"]) * 100.0 for e, r, pred, _ in results if pred is not None]

    print(f"File: {csv_path} | Shadow filter: {not args.no_shadow_filter} | diff_thresh: {args.diff_thresh}")
    print(f"Tong: {total} | Detect duoc: {len(errs)} | Miss: {missed} ({missed / total * 100:.1f}%)")
    if errs:
        arr = np.array(errs)
        print(
            f"Sai so (px): Mean={arr.mean():.1f} | Median={np.median(arr):.1f} | P90={np.percentile(arr, 90):.1f}"
        )
        print(f"Sai so (% chieu cao anh): Mean={np.mean(errs_pct):.2f}%")
        for thr in (20, 35, 50):
            hit = int(np.sum(arr <= thr))
            print(f"  PCK@{thr}px (tren tong {total}): {hit}/{total} ({hit / total * 100:.1f}%)")

    print("\nTheo tung video:")
    for vid in sorted(by_video):
        items = by_video[vid]
        v_miss = sum(1 for x in items if x is None)
        v_errs = [x[0] for x in items if x is not None]
        if v_errs:
            print(
                f"  - {vid}: {len(v_errs)}/{len(items)} | miss={v_miss} | "
                f"mean={np.mean(v_errs):.1f}px | median={np.median(v_errs):.1f}px"
            )
        else:
            print(f"  - {vid}: 0/{len(items)} | miss={v_miss}")

    if args.save_vis:
        vis_dir = Path(args.save_vis)
        vis_dir.mkdir(parents=True, exist_ok=True)
        det_sorted = sorted([x for x in results if x[2] is not None], key=lambda t: t[0], reverse=True)
        miss_list = [x for x in results if x[2] is None][:2]
        worst = det_sorted[:6]
        best = det_sorted[-2:] if len(det_sorted) >= 8 else []

        for tag, group in [("MISS", miss_list), ("WORST", worst), ("BEST", best)]:
            for idx, (err, r, pred, frame) in enumerate(group, 1):
                vis = frame.copy()
                gx, gy = int(r["near_x"]), int(r["near_y"])
                cv2.circle(vis, (gx, gy), 7, (0, 255, 0), -1)
                cv2.putText(vis, "GT", (gx + 10, max(22, gy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                if pred is not None:
                    px, py, (bx, by, bw, bh) = pred
                    cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 255, 0), 2)
                    cv2.line(vis, (gx, gy), (px, py), (0, 200, 255), 2)
                    cv2.circle(vis, (px, py), 7, (0, 0, 255), -1)
                    cv2.putText(vis, f"PRED ({err:.0f}px)", (px + 10, min(vis.shape[0] - 10, py + 20)),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                cv2.imwrite(str(vis_dir / f"{tag}_{idx}_{r['image']}"), vis)
        print(f"\nDa xuat anh soi loi vao: {vis_dir}")


if __name__ == "__main__":
    main()