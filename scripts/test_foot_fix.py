import csv
import math
from pathlib import Path
import cv2
import numpy as np


def imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def find_player_blob(
    frame: np.ndarray,
    bg: np.ndarray,
    diff_thresh: int = 28,
    use_shadow_filter: bool = True,
    filter_banner: bool = True,
    min_area_ratio: float = 0.0020,
    roi_xmin: float = 0.08,
    roi_xmax: float = 0.92,
    roi_ymin: float = 0.50,
    roi_ymax: float = 0.99,
):
    h, w = frame.shape[:2]
    diff = np.abs(frame.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    fg_bool = diff > diff_thresh

    if use_shadow_filter:
        f_hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        b_hsv = cv2.cvtColor(bg, cv2.COLOR_BGR2HSV)
        dh = np.abs(f_hsv[..., 0].astype(np.int16) - b_hsv[..., 0].astype(np.int16))
        dh = np.minimum(dh, 180 - dh)
        ds = np.abs(f_hsv[..., 1].astype(np.int16) - b_hsv[..., 1].astype(np.int16))
        v_ratio = f_hsv[..., 2].astype(np.float32) / np.maximum(b_hsv[..., 2].astype(np.float32), 1.0)
        is_shadow = (v_ratio >= 0.48) & (v_ratio <= 0.96) & (ds <= 45) & (dh <= 20)
        fg_bool = fg_bool & (~is_shadow)

    fg = fg_bool.astype(np.uint8) * 255
    fg[: int(0.30 * h), :] = 0

    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 13))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k_open)
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, k_close)

    num, labels, stats, centroids = cv2.connectedComponentsWithStats(fg, connectivity=8)
    min_area = min_area_ratio * (w * h)

    best_cid, best_area = -1, 0
    rejected_banners = []
    for cid in range(1, num):
        x, y, bw, bh, area = stats[cid]
        if area < min_area:
            continue
        cx = float(centroids[cid][0])
        bottom_y = y + bh - 1
        if not (roi_xmin * w <= cx <= roi_xmax * w and roi_ymin * h <= bottom_y <= roi_ymax * h):
            continue

        bw_bh = bw / max(bh, 1)
        extent = area / max(bw * bh, 1)
        is_banner = (bw_bh > 1.75 and extent > 0.58) or (extent > 0.78)
        if filter_banner and is_banner:
            rejected_banners.append((int(bw), int(bh), round(bw_bh, 2), round(extent, 2)))
            continue

        if area > best_area:
            best_area = int(area)
            best_cid = cid

    if best_cid == -1:
        return None, rejected_banners

    x, y, bw, bh, area = stats[best_cid]
    ys, xs = np.where(labels[y : y + bh, x : x + bw] == best_cid)
    return (int(x), int(y), int(bw), int(bh), ys, xs), rejected_banners


def foot_cluster(xm: np.ndarray, ym: np.ndarray):
    y_cut = np.percentile(ym, 85)
    pick = ym >= y_cut
    return float(np.median(xm[pick])), float(np.median(ym[pick]))


def estimate_points(blob):
    x, y, bw, bh, ys, xs = blob

    # 1. Baseline cu (bam 15% hang thap nhat)
    bot_rows = max(3, int(round(0.15 * bh)))
    sel15 = ys >= max(0, bh - bot_rows)
    p_old = (int(round(x + float(np.median(xs[sel15])))), int(round(y + float(ys.max()))))

    # 2. Tam ngang bbox + day
    p_bbox = (int(round(x + 0.5 * (bw - 1))), int(round(y + float(ys.max()))))

    # 3 & 4. Tach nua trai / nua phai trong 45% vung chan thap nhat
    sel_b = ys >= 0.55 * bh
    xs_b, ys_b = (xs[sel_b], ys[sel_b]) if np.count_nonzero(sel_b) >= 10 else (xs, ys)
    mid_x = 0.5 * (float(xs_b.min()) + float(xs_b.max()))
    lm, rm = xs_b <= mid_x, xs_b > mid_x

    if np.count_nonzero(lm) >= 5 and np.count_nonzero(rm) >= 5:
        lx, ly = foot_cluster(xs_b[lm], ys_b[lm])
        rx, ry = foot_cluster(xs_b[rm], ys_b[rm])
        cx = x + 0.5 * (lx + rx)
        cy_avg = y + 0.5 * (ly + ry)
        cy_low = y + (0.70 * max(ly, ry) + 0.30 * min(ly, ry))
    else:
        fx, fy = foot_cluster(xs_b, ys_b)
        cx, cy_avg, cy_low = x + fx, y + fy, y + fy

    return {
        "old_bot15": p_old,
        "bbox_mid": p_bbox,
        "twofeet_avg": (int(round(cx)), int(round(cy_avg))),
        "twofeet_lowy": (int(round(cx)), int(round(cy_low))),
    }


def main():
    rows = list(csv.DictReader(Path("data/dataset_v1/merged/train.csv").open(encoding="utf-8")))
    bg_dir = Path("data/dataset_v1/bg_temp")
    bg_cache = {}
    methods = ["old_bot15", "bbox_mid", "twofeet_avg", "twofeet_lowy"]
    watch = {
        "match5_friend_f000045.jpg",
        "match4_friend_f003240.jpg",
        "match5_friend_f000225.jpg",
        "match4_friend_f004860.jpg",
        "match3_sen_f015255.jpg",
    }

    vis_dir = Path("data/dataset_v1/eval_fixed_vis")
    vis_dir.mkdir(parents=True, exist_ok=True)

    for use_sf in (True, False):
        print(f"\n=== Shadow filter: {use_sf} (banner filter: True) ===")
        stats = {m: {"errs": [], "pct": [], "dx": [], "dy": []} for m in methods}
        miss = 0
        saved_records = []

        for r in rows:
            vid = r["video_id"]
            if vid not in bg_cache:
                bg_cache[vid] = imread_unicode(bg_dir / f"{vid}_bg.png")
            frame = imread_unicode(Path(r["rel_path"]))
            if frame is None:
                continue
            bg = bg_cache[vid]
            if frame.shape[:2] != bg.shape[:2]:
                bg = cv2.resize(bg, (frame.shape[1], frame.shape[0]))

            blob, banners = find_player_blob(frame, bg, use_shadow_filter=use_sf, filter_banner=True)
            if use_sf and banners and r["image"] in watch:
                print(f"  [BANNER REJECTED] {r['image']}: {banners}")

            if blob is None:
                miss += 1
                continue

            gx, gy = int(r["near_x"]), int(r["near_y"])
            oh = frame.shape[0]
            preds = estimate_points(blob)
            for m in methods:
                px, py = preds[m]
                dx, dy = px - gx, py - gy
                e = math.hypot(dx, dy)
                stats[m]["errs"].append(e)
                stats[m]["pct"].append(e / oh * 100.0)
                stats[m]["dx"].append(dx)
                stats[m]["dy"].append(dy)

            if use_sf:
                e_tf = math.hypot(preds["twofeet_lowy"][0] - gx, preds["twofeet_lowy"][1] - gy)
                saved_records.append((e_tf, r, blob[:4], preds["twofeet_lowy"], frame))

        print(f"{'Method':14s} | {'Mean':>5s} | {'Med':>5s} | {'P90':>5s} | {'%H':>5s} | {'med_dx':>6s} | {'med_dy':>6s} | {'@20px':>6s} | {'@35px':>6s} | {'@50px':>6s}")
        print("-" * 92)
        total = len(rows)
        for m in methods:
            a = np.array(stats[m]["errs"])
            print(
                f"{m:14s} | {a.mean():5.1f} | {np.median(a):5.1f} | {np.percentile(a, 90):5.1f} | "
                f"{np.mean(stats[m]['pct']):4.2f}% | {np.median(stats[m]['dx']):+6.1f} | {np.median(stats[m]['dy']):+6.1f} | "
                f"{(a<=20).sum()/total*100:5.1f}% | {(a<=35).sum()/total*100:5.1f}% | {(a<=50).sum()/total*100:5.1f}%"
            )
        print(f"Miss: {miss}/{total}")

        if use_sf:
            print("\nTop 5 sai nhat (twofeet_lowy, shadow=True):")
            saved_records.sort(key=lambda t: t[0], reverse=True)
            for err, r, bbox, pred, _ in saved_records[:5]:
                print(f"  {r['image']:30s} | err={err:5.1f}px ({err/int(r['orig_h'])*100:.2f}% H)")
            to_save = {}
            for rec in saved_records[:5]:
                to_save[rec[1]["image"]] = ("WORST", rec)
            for rec in saved_records:
                if rec[1]["image"] in watch and rec[1]["image"] not in to_save:
                    to_save[rec[1]["image"]] = ("WATCH", rec)
            for tag, (err, r, (bx, by, bw, bh), (px, py), frame) in to_save.values():
                vis = frame.copy()
                gx, gy = int(r["near_x"]), int(r["near_y"])
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (255, 255, 0), 2)
                cv2.line(vis, (gx, gy), (px, py), (0, 200, 255), 2)
                cv2.circle(vis, (gx, gy), 7, (0, 255, 0), -1)
                cv2.circle(vis, (px, py), 7, (0, 0, 255), -1)
                cv2.putText(vis, "GT", (gx + 10, max(22, gy - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
                cv2.putText(vis, f"PRED ({err:.0f}px)", (px + 10, min(vis.shape[0] - 10, py + 22)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                cv2.imwrite(str(vis_dir / f"{tag}_{r['image']}"), vis)
            print(f"Da xuat anh doi chieu (gom 5 anh cu + top 5 loi moi) vao: {vis_dir}")


if __name__ == "__main__":
    main()