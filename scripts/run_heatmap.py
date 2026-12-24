import argparse
import csv
import json
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from test_foot_fix import find_player_blob, estimate_points
from train_foot_cnn import FootHeatmapCNN

# BWF standard dimensions (meters)
COURT_W = 6.10
COURT_L = 13.40
TRAM = 0.46
NET_Y = 6.70
SHORT_SRV_NEAR = 8.68
LONG_DBL_NEAR = 12.64
X_SGL_L = TRAM
X_SGL_R = COURT_W - TRAM
X_CENTER = COURT_W / 2.0


def read_image(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return img


def project_points(H: np.ndarray, pts: np.ndarray):
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ph = np.column_stack([pts, np.ones(len(pts))])
    out = (H @ ph.T).T
    den = out[:, 2]
    valid = np.abs(den) > 1e-8
    den_safe = np.where(valid, den, 1.0)
    xy = out[:, :2] / den_safe[:, None]
    return xy, valid


def build_input_tensor(frame: np.ndarray, bg: np.ndarray, blob, img_size: int,
                       pad_scale: float, input_mode: str):
    H, W = frame.shape[:2]
    bx, by, bw, bh, ys, xs = blob
    cx = bx + 0.5 * bw
    cy = by + 0.55 * bh
    side = max(32, int(round(max(32.0, max(bw, bh) * pad_scale))))
    cx1 = int(round(cx - 0.5 * side))
    cy1 = int(round(cy - 0.5 * side))

    crop_img = np.zeros((side, side, 3), dtype=np.uint8)
    crop_diff = np.zeros((side, side), dtype=np.uint8)
    crop_mask = np.zeros((side, side), dtype=np.uint8)

    ix1, iy1 = max(0, cx1), max(0, cy1)
    ix2, iy2 = min(W, cx1 + side), min(H, cy1 + side)
    if ix2 > ix1 and iy2 > iy1:
        f_sub = frame[iy1:iy2, ix1:ix2]
        b_sub = bg[iy1:iy2, ix1:ix2]
        dy1, dy2 = iy1 - cy1, iy2 - cy1
        dx1, dx2 = ix1 - cx1, ix2 - cx1
        crop_img[dy1:dy2, dx1:dx2] = f_sub
        crop_diff[dy1:dy2, dx1:dx2] = np.abs(f_sub.astype(np.int16) - b_sub.astype(np.int16)).max(axis=2).astype(np.uint8)

    abs_x = xs + bx - cx1
    abs_y = ys + by - cy1
    in_c = (abs_x >= 0) & (abs_x < side) & (abs_y >= 0) & (abs_y < side)
    crop_mask[abs_y[in_c], abs_x[in_c]] = 255

    interp = cv2.INTER_AREA if side > img_size else cv2.INTER_LINEAR
    crop_mask = cv2.resize(crop_mask, (img_size, img_size), interpolation=interp)
    mask_f = crop_mask.astype(np.float32) / 255.0

    if input_mode == "mask":
        inp = mask_f[None, ...]
    elif input_mode == "diff_mask":
        crop_diff = cv2.resize(crop_diff, (img_size, img_size), interpolation=interp)
        diff_f = crop_diff.astype(np.float32) / 255.0
        inp = np.stack([diff_f, mask_f], axis=0)
    elif input_mode == "rgb_mask":
        crop_img = cv2.resize(crop_img, (img_size, img_size), interpolation=interp)
        rgb = (cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - 0.5) / 0.5
        inp = np.concatenate([rgb, mask_f[..., None]], axis=2).transpose(2, 0, 1)
    else:
        raise ValueError(f"input_mode khong ho tro: {input_mode}")
    return inp, (cx1, cy1, side)


@torch.no_grad()
def infer_batch(model, batch_list, device, use_tta: bool = True):
    x = torch.from_numpy(np.stack(batch_list, axis=0)).to(device)
    uv, _ = model(x)
    if use_tta:
        uv_f, _ = model(torch.flip(x, dims=[3]))
        uv_f = uv_f.clone()
        uv_f[:, 0] = 1.0 - uv_f[:, 0]
        uv = 0.5 * (uv + uv_f)
    return uv.cpu().numpy()


def apply_cut_margin(records, margin_frames: int):
    if margin_frames <= 0:
        return
    n = len(records)
    cam_ok = np.array([r["cam_ok"] for r in records], dtype=bool)
    k = 2 * margin_frames + 1
    eroded = cv2.erode(cam_ok.astype(np.uint8).reshape(1, -1), np.ones((1, k), dtype=np.uint8),
                       borderType=cv2.BORDER_CONSTANT, borderValue=0).ravel().astype(bool)
    for i in range(n):
        if cam_ok[i] and not eroded[i] and records[i]["reject_reason"] == "":
            records[i]["reject_reason"] = "cut_margin"
            records[i]["is_valid"] = 0


def apply_jump_filter(records, max_speed_mps: float = 9.0, base_tol_m: float = 0.65):
    for _pass in range(2):
        valid_idx = [i for i, r in enumerate(records) if r["is_valid"] == 1]
        to_drop = []
        for k in range(1, len(valid_idx) - 1):
            p_i, c_i, n_i = valid_idx[k - 1], valid_idx[k], valid_idx[k + 1]
            rp, rc, rn = records[p_i], records[c_i], records[n_i]
            dt_p = rc["time_sec"] - rp["time_sec"]
            dt_n = rn["time_sec"] - rc["time_sec"]
            if dt_p <= 0 or dt_n <= 0 or dt_p > 1.0 or dt_n > 1.0:
                continue
            d_p = float(np.hypot(rc["court_x_m"] - rp["court_x_m"], rc["court_y_m"] - rp["court_y_m"]))
            d_n = float(np.hypot(rn["court_x_m"] - rc["court_x_m"], rn["court_y_m"] - rc["court_y_m"]))
            d_pn = float(np.hypot(rn["court_x_m"] - rp["court_x_m"], rn["court_y_m"] - rp["court_y_m"]))
            if (d_p > max(base_tol_m, max_speed_mps * dt_p)
                    and d_n > max(base_tol_m, max_speed_mps * dt_n)
                    and d_pn <= max(0.85, max_speed_mps * (dt_p + dt_n))):
                to_drop.append(c_i)
        if not to_drop:
            break
        for i in to_drop:
            records[i]["is_valid"] = 0
            records[i]["reject_reason"] = "jump_outlier"


def compute_zone_and_motion_stats(valid_recs, dt_sample_sec: float):
    if not valid_recs:
        return {}
    xs = np.array([r["court_x_m"] for r in valid_recs], dtype=np.float64)
    ys = np.array([r["court_y_m"] for r in valid_recs], dtype=np.float64)
    ts = np.array([r["time_sec"] for r in valid_recs], dtype=np.float64)

    # 3x3 tactical zones inside near half court (Y: 6.70 -> 13.40 m, equal thirds)
    # X columns split inside singles width (0.46 -> 5.64 m, equal thirds)
    y_b1 = NET_Y + (COURT_L - NET_Y) / 3.0        # 8.93 m (Front / Mid)
    y_b2 = NET_Y + 2.0 * (COURT_L - NET_Y) / 3.0  # 11.17 m (Mid / Back)
    x_b1 = X_SGL_L + (X_SGL_R - X_SGL_L) / 3.0    # 2.19 m (Left / Center)
    x_b2 = X_SGL_L + 2.0 * (X_SGL_R - X_SGL_L) / 3.0  # 3.91 m (Center / Right)

    row_idx = np.where(ys < y_b1, 0, np.where(ys < y_b2, 1, 2))
    col_idx = np.where(xs < x_b1, 0, np.where(xs < x_b2, 1, 2))
    grid_pct = np.zeros((3, 3), dtype=np.float64)
    for r_i in range(3):
        for c_i in range(3):
            grid_pct[r_i, c_i] = float(np.mean((row_idx == r_i) & (col_idx == c_i)) * 100.0)

    # Smoothed trajectory distance within continuous segments (gap <= 0.6s)
    total_dist = 0.0
    speeds = []
    segs = []
    cur = [0]
    for i in range(1, len(valid_recs)):
        if ts[i] - ts[i - 1] <= 0.60:
            cur.append(i)
        else:
            segs.append(cur)
            cur = [i]
    segs.append(cur)

    for seg in segs:
        if len(seg) < 5:
            continue
        sx = xs[seg].copy()
        sy = ys[seg].copy()
        st = ts[seg]
        # Simple 5-sample median smooth to suppress pixel jitter
        w = 2
        sm_x = np.array([np.median(sx[max(0, j - w):min(len(sx), j + w + 1)]) for j in range(len(sx))])
        sm_y = np.array([np.median(sy[max(0, j - w):min(len(sy), j + w + 1)]) for j in range(len(sy))])
        ds = np.hypot(np.diff(sm_x), np.diff(sm_y))
        dt = np.diff(st)
        good = dt > 1e-6
        total_dist += float(np.sum(ds[good]))
        speeds.extend((ds[good] / dt[good]).tolist())

    valid_dur_sec = float(len(valid_recs) * dt_sample_sec)
    return {
        "valid_frames": int(len(valid_recs)),
        "valid_duration_sec": round(valid_dur_sec, 2),
        "valid_duration_min": round(valid_dur_sec / 60.0, 2),
        "mean_pos_m": {"x": round(float(xs.mean()), 3), "y": round(float(ys.mean()), 3)},
        "std_pos_m": {"x": round(float(xs.std()), 3), "y": round(float(ys.std()), 3)},
        "y_bounds_m": [round(NET_Y, 2), round(y_b1, 2), round(y_b2, 2), round(COURT_L, 2)],
        "x_bounds_m": [round(X_SGL_L, 2), round(x_b1, 2), round(x_b2, 2), round(X_SGL_R, 2)],
        "zone_3x3_pct": [[round(float(v), 2) for v in row] for row in grid_pct],
        "depth_pct": {
            "front_net": round(float(grid_pct[0].sum()), 2),
            "mid": round(float(grid_pct[1].sum()), 2),
            "back_base": round(float(grid_pct[2].sum()), 2),
        },
        "width_pct": {
            "left": round(float(grid_pct[:, 0].sum()), 2),
            "center": round(float(grid_pct[:, 1].sum()), 2),
            "right": round(float(grid_pct[:, 2].sum()), 2),
        },
        "smoothed_est_distance_m": round(total_dist, 1),
        "smoothed_avg_speed_mps": round(float(np.mean(speeds)) if speeds else 0.0, 2),
    }


def make_heatmap_density(xs, ys, dt_sample_sec: float, res_px_per_m: int = 100, sigma_m: float = 0.28):
    # Near half court canvas with small runoff border: X [-0.4, 6.5], Y [6.4, 13.8]
    x_min, x_max = -0.4, COURT_W + 0.4
    y_min, y_max = NET_Y - 0.3, COURT_L + 0.4
    W = int(round((x_max - x_min) * res_px_per_m))
    H = int(round((y_max - y_min) * res_px_per_m))
    hist = np.zeros((H, W), dtype=np.float32)

    px = np.round((xs - x_min) * res_px_per_m).astype(np.int32)
    py = np.round((ys - y_min) * res_px_per_m).astype(np.int32)
    ok = (px >= 0) & (px < W) & (py >= 0) & (py < H)
    np.add.at(hist, (py[ok], px[ok]), dt_sample_sec)

    k_sigma = sigma_m * res_px_per_m
    dens = cv2.GaussianBlur(hist, (0, 0), sigmaX=k_sigma, sigmaY=k_sigma)
    # Convert from seconds/pixel to seconds/m^2
    dens_m2 = dens * (res_px_per_m * res_px_per_m)
    return dens_m2, (x_min, x_max, y_min, y_max)


def save_bwf_heatmap(valid_recs, stats, out_path: Path, video_id: str, reproj_cm: float,
                     dt_sample_sec: float, model_tag: str):
    xs = np.array([r["court_x_m"] for r in valid_recs], dtype=np.float64)
    ys = np.array([r["court_y_m"] for r in valid_recs], dtype=np.float64)
    dens_m2, (x_min, x_max, y_min, y_max) = make_heatmap_density(xs, ys, dt_sample_sec)
    dmax = max(float(dens_m2.max()), 1e-6)
    dnorm = dens_m2 / dmax

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 6.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel 1: BWF near-half court + smooth KDE heatmap overlay
    ax = axes[0]
    ax.set_facecolor("#145a32")
    ax.add_patch(plt.Rectangle((0.0, NET_Y), COURT_W, COURT_L - NET_Y, color="#1b8a4b", zorder=0))

    # Overlay density using alpha ramp so low noise stays green court
    cmap_rgba = plt.cm.turbo(dnorm)
    cmap_rgba[..., 3] = np.clip((dnorm - 0.06) / 0.55, 0.0, 0.88)
    ax.imshow(cmap_rgba, extent=[x_min, x_max, y_max, y_min], origin="upper", zorder=2, aspect="equal")

    # Crisp BWF lines
    lw = 1.9
    ax.plot([0, COURT_W], [COURT_L, COURT_L], color="white", lw=lw, zorder=3)
    ax.plot([0, 0], [NET_Y, COURT_L], color="white", lw=lw, zorder=3)
    ax.plot([COURT_W, COURT_W], [NET_Y, COURT_L], color="white", lw=lw, zorder=3)
    ax.plot([X_SGL_L, X_SGL_L], [NET_Y, COURT_L], color="white", lw=lw, zorder=3)
    ax.plot([X_SGL_R, X_SGL_R], [NET_Y, COURT_L], color="white", lw=lw, zorder=3)
    ax.plot([0, COURT_W], [SHORT_SRV_NEAR, SHORT_SRV_NEAR], color="white", lw=lw, zorder=3)
    ax.plot([0, COURT_W], [LONG_DBL_NEAR, LONG_DBL_NEAR], color="#e8f5e9", lw=1.2, ls="--", zorder=3)
    ax.plot([X_CENTER, X_CENTER], [SHORT_SRV_NEAR, COURT_L], color="white", lw=lw, zorder=3)
    ax.plot([-0.15, COURT_W + 0.15], [NET_Y, NET_Y], color="#ff5252", lw=3.0, zorder=4)
    ax.text(COURT_W / 2.0, NET_Y - 0.10, "NET (Y = 6.70 m)", color="#ffcdd2",
            ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Mean position marker
    mx, my = stats["mean_pos_m"]["x"], stats["mean_pos_m"]["y"]
    ax.scatter([mx], [my], s=110, marker="X", color="white", edgecolors="black", linewidths=1.0, zorder=5,
               label=f"Mean ({mx:.2f}, {my:.2f}) m")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_max, y_min)
    ax.set_xlabel("Court Width X (m) — doubles 0 to 6.10 m")
    ax.set_ylabel("Court Length Y (m) — net 6.70 to baseline 13.40 m")
    ax.set_title(f"Near-Player Foot Heatmap (BWF Scale)\n{video_id} | {stats['valid_duration_min']:.2f} min valid ({stats['valid_frames']} pts)")
    ax.legend(loc="lower right", fontsize=8.5, framealpha=0.85)

    sm = plt.cm.ScalarMappable(cmap=plt.cm.turbo, norm=plt.Normalize(vmin=0.0, vmax=dmax))
    sm.set_array([])
    cb = fig.colorbar(sm, ax=ax, fraction=0.046, pad=0.035)
    cb.set_label("Occupancy density (sec / m^2)")

    # Panel 2: 3x3 Tactical Zone Occupancy Grid (%)
    ax2 = axes[1]
    z = np.array(stats["zone_3x3_pct"])
    im2 = ax2.imshow(z, cmap="YlOrRd", vmin=0, vmax=max(25.0, float(z.max()) * 1.15), aspect="auto")
    row_labels = [
        f"Front\n{stats['y_bounds_m'][0]:.2f}-{stats['y_bounds_m'][1]:.2f}m",
        f"Mid\n{stats['y_bounds_m'][1]:.2f}-{stats['y_bounds_m'][2]:.2f}m",
        f"Back\n{stats['y_bounds_m'][2]:.2f}-{stats['y_bounds_m'][3]:.2f}m",
    ]
    col_labels = [
        f"Left\n{stats['x_bounds_m'][0]:.2f}-{stats['x_bounds_m'][1]:.2f}m",
        f"Center\n{stats['x_bounds_m'][1]:.2f}-{stats['x_bounds_m'][2]:.2f}m",
        f"Right\n{stats['x_bounds_m'][2]:.2f}-{stats['x_bounds_m'][3]:.2f}m",
    ]
    ax2.set_xticks([0, 1, 2], labels=col_labels, fontsize=9)
    ax2.set_yticks([0, 1, 2], labels=row_labels, fontsize=9)
    for r_i in range(3):
        for c_i in range(3):
            v = z[r_i, c_i]
            tc = "white" if v > z.max() * 0.60 else "#1a1a1a"
            ax2.text(c_i, r_i, f"{v:.1f}%\n({v * stats['valid_duration_sec'] / 100.0:.1f}s)",
                     ha="center", va="center", fontsize=11, fontweight="bold", color=tc)
    ax2.set_title(
        f"3x3 Tactical Zone Occupancy (near half court)\n"
        f"Front {stats['depth_pct']['front_net']:.1f}% | Mid {stats['depth_pct']['mid']:.1f}% | Back {stats['depth_pct']['back_base']:.1f}%  •  "
        f"L {stats['width_pct']['left']:.1f}% | C {stats['width_pct']['center']:.1f}% | R {stats['width_pct']['right']:.1f}%",
        fontsize=10,
    )
    info = (
        f"Model: {model_tag} (0% pretrained) | Flip-TTA\n"
        f"Homography DLT reproj err: {reproj_cm:.2f} cm\n"
        f"Est. smoothed distance: {stats['smoothed_est_distance_m']:.1f} m  "
        f"(avg speed: {stats['smoothed_avg_speed_mps']:.2f} m/s)"
    )
    ax2.text(0.5, -0.22, info, transform=ax2.transAxes, ha="center", va="top",
             fontsize=9, bbox=dict(boxstyle="round,pad=0.45", facecolor="#f4f6f7", edgecolor="#bdc3c7"))

    fig.suptitle("Badminton Singles Movement Analysis — PyTorch FootHeatmapCNN + Homography DLT",
                 fontsize=12.5, fontweight="bold", y=0.985)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def save_qa_samples(video_path: Path, valid_recs, out_path: Path):
    if not valid_recs:
        return
    idxs = np.linspace(0, len(valid_recs) - 1, min(8, len(valid_recs))).astype(int)
    picks = [valid_recs[i] for i in idxs]
    cap = cv2.VideoCapture(str(video_path))
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.2))
    for ax, r in zip(axes.flat, picks):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(r["frame_idx"]))
        ok, frame = cap.read()
        if not ok:
            ax.axis("off")
            continue
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        bx, by, bw, bh = int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"])
        # Zoom slightly around player bbox for crystal-clear inspection
        H, W = frame.shape[:2]
        pad = int(max(bw, bh) * 0.65)
        x1, y1 = max(0, bx - pad), max(0, by - pad)
        x2, y2 = min(W, bx + bw + pad), min(H, by + bh + pad)
        crop = rgb[y1:y2, x1:x2]
        ax.imshow(crop)
        ax.add_patch(plt.Rectangle((bx - x1, by - y1), bw, bh, fill=False, edgecolor="#00ff88", lw=1.4))
        ax.scatter([r["lowy_px_x"] - x1], [r["lowy_px_y"] - y1], c="yellow", marker="^", s=45, label="lowy")
        ax.scatter([r["foot_px_x"] - x1], [r["foot_px_y"] - y1], c="cyan", marker="*", s=80, label="CNN")
        ax.set_title(f"f={r['frame_idx']} ({r['time_sec']:.1f}s)\n({r['court_x_m']:.2f}m, {r['court_y_m']:.2f}m)", fontsize=8.5)
        ax.axis("off")
    cap.release()
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Blind-Test Visual QA — Detected Foot Points (CNN cyan ★ vs lowy yellow ▲)", y=0.985, fontsize=11.5, fontweight="bold")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.94), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=135)
    plt.close(fig)


def draw_mini_court(H_mini: int = 230):
    pad = 12
    scale = (H_mini - 2 * pad) / (COURT_L - NET_Y)
    W_mini = int(round(COURT_W * scale)) + 2 * pad
    canvas = np.full((H_mini, W_mini, 3), (38, 118, 52), dtype=np.uint8)

    def to_pt(xm, ym):
        return (int(round(pad + xm * scale)), int(round(pad + (ym - NET_Y) * scale)))

    cv2.rectangle(canvas, to_pt(0, NET_Y), to_pt(COURT_W, COURT_L), (255, 255, 255), 1)
    cv2.line(canvas, to_pt(X_SGL_L, NET_Y), to_pt(X_SGL_L, COURT_L), (255, 255, 255), 1)
    cv2.line(canvas, to_pt(X_SGL_R, NET_Y), to_pt(X_SGL_R, COURT_L), (255, 255, 255), 1)
    cv2.line(canvas, to_pt(0, SHORT_SRV_NEAR), to_pt(COURT_W, SHORT_SRV_NEAR), (255, 255, 255), 1)
    cv2.line(canvas, to_pt(X_CENTER, SHORT_SRV_NEAR), to_pt(X_CENTER, COURT_L), (255, 255, 255), 1)
    cv2.line(canvas, to_pt(0, NET_Y), to_pt(COURT_W, NET_Y), (80, 80, 255), 2)
    return canvas, to_pt


def write_demo_video(video_path: Path, records, out_path: Path, demo_sec: float, video_fps: float, stride: int):
    if demo_sec <= 0 or not records:
        return None
    sample_fps = video_fps / stride
    win_len = max(1, int(round(demo_sec * sample_fps)))
    valid_arr = np.array([r["is_valid"] for r in records], dtype=np.int32)
    if len(valid_arr) <= win_len:
        best_s = 0
    else:
        cs = np.concatenate([[0], np.cumsum(valid_arr)])
        sums = cs[win_len:] - cs[:-win_len]
        best_s = int(np.argmax(sums))
    best_e = min(len(records) - 1, best_s + win_len - 1)
    f_start = int(records[best_s]["frame_idx"])
    f_end = int(records[best_e]["frame_idx"])

    rec_by_frame = {int(r["frame_idx"]): r for r in records[best_s:best_e + 1]}
    mini_base, to_pt = draw_mini_court(220)
    mh, mw = mini_base.shape[:2]
    acc_heat = np.zeros((mh, mw), dtype=np.float32)

    cap = cv2.VideoCapture(str(video_path))
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_fps = min(30.0, sample_fps)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (W, H))

    cap.set(cv2.CAP_PROP_POS_FRAMES, f_start)
    trail = []
    written = 0
    for f_idx in range(f_start, f_end + 1):
        if not cap.grab():
            break
        if f_idx not in rec_by_frame:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            continue
        r = rec_by_frame[f_idx]
        if r["is_valid"] == 1:
            fx, fy = int(round(r["foot_px_x"])), int(round(r["foot_px_y"]))
            bx, by, bw, bh = int(r["bbox_x"]), int(r["bbox_y"]), int(r["bbox_w"]), int(r["bbox_h"])
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), (0, 230, 120), 2)
            trail.append((fx, fy))
            if len(trail) > 35:
                trail.pop(0)
            for ti in range(1, len(trail)):
                alpha = ti / len(trail)
                cv2.line(frame, trail[ti - 1], trail[ti], (0, int(255 * alpha), 255), max(1, int(3 * alpha)))
            cv2.circle(frame, (fx, fy), 7, (255, 255, 0), -1)
            cv2.circle(frame, (fx, fy), 9, (0, 0, 0), 2)

            mx, my = to_pt(r["court_x_m"], r["court_y_m"])
            if 0 <= mx < mw and 0 <= my < mh:
                cv2.circle(acc_heat, (mx, my), 6, 1.0, -1)
            status_txt = f"t={r['time_sec']:.1f}s | X={r['court_x_m']:.2f}m Y={r['court_y_m']:.2f}m"
            status_col = (0, 255, 160)
        else:
            trail.clear()
            status_txt = f"t={r['time_sec']:.1f}s | FILTERED ({r['reject_reason']})"
            status_col = (80, 140, 255)

        cv2.rectangle(frame, (10, 10), (500, 46), (0, 0, 0), -1)
        cv2.putText(frame, status_txt, (18, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.72, status_col, 2, cv2.LINE_AA)

        # Mini-court radar with live accumulating heatmap
        mini = mini_base.copy()
        if acc_heat.max() > 0:
            hb = cv2.GaussianBlur(acc_heat, (0, 0), 5.0)
            hn = np.clip(hb / max(1e-5, hb.max()), 0.0, 1.0)
            hc = cv2.applyColorMap((hn * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
            mask_h = (hn > 0.08)[..., None].astype(np.float32) * 0.72
            mini = np.clip(mini * (1.0 - mask_h) + hc * mask_h, 0, 255).astype(np.uint8)
        if r["is_valid"] == 1:
            mx, my = to_pt(r["court_x_m"], r["court_y_m"])
            if 0 <= mx < mw and 0 <= my < mh:
                cv2.circle(mini, (mx, my), 5, (255, 255, 0), -1)
                cv2.circle(mini, (mx, my), 6, (0, 0, 0), 1)
        frame[14 : 14 + mh, W - mw - 14 : W - 14] = mini

        writer.write(frame)
        written += 1

    cap.release()
    writer.release()
    print(f"[DEMO] Da luu {out_path} ({written} frames, {f_start/video_fps:.1f}s -> {f_end/video_fps:.1f}s)")
    return {"start_sec": round(f_start / video_fps, 1), "end_sec": round(f_end / video_fps, 1), "frames": written}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-id", type=str, default="match1_denmark_test")
    ap.add_argument("--video", type=str, default="")
    ap.add_argument("--bg", type=str, default="")
    ap.add_argument("--homography", type=str, default="")
    ap.add_argument("--ckpt", type=str, default=str(ROOT / "models" / "foot_cnn_best.pt"))
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--end-sec", type=float, default=0.0, help="0 = chay het video")
    ap.add_argument("--stride", type=int, default=2, help="Lay 1 moi N frame (stride=2 -> 15fps; stride=1 -> 30fps)")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cam-p70-thresh", type=float, default=20.0)
    ap.add_argument("--court-diff-thresh", type=float, default=0.25)
    ap.add_argument("--cut-margin-sec", type=float, default=0.35)
    ap.add_argument("--demo-sec", type=float, default=60.0, help="0 = bo qua xuat demo mp4")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--out-dir", type=str, default="")
    args = ap.parse_args()

    t_start = time.time()
    video_path = Path(args.video) if args.video else ROOT / "data" / "raw_videos" / f"{args.video_id}.mp4"
    bg_path = Path(args.bg) if args.bg else ROOT / "data" / "dataset_v1" / "bg_temp" / f"{args.video_id}_bg.png"
    homog_path = Path(args.homography) if args.homography else ROOT / "data" / "calibration" / f"{args.video_id}_homography.json"
    out_dir = Path(args.out_dir) if args.out_dir else ROOT / "outputs" / args.video_id
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=device, weights_only=True)
    input_mode = ckpt.get("input_mode", "diff_mask")
    norm_type = ckpt.get("norm_type", "gn")
    in_ch = int(ckpt.get("in_channels", 2))
    base_c = int(ckpt.get("base_c", 16))
    img_size = int(ckpt.get("img_size", 96))
    pad_scale = float(ckpt.get("pad_scale", 1.50))
    model_tag = ckpt.get("run_tag", f"{input_mode}_{norm_type}")
    use_tta = not args.no_tta

    model = FootHeatmapCNN(in_channels=in_ch, base_c=base_c, norm_type=norm_type).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    bg = read_image(bg_path)
    H_img, W_img = bg.shape[:2]
    bg_small = cv2.resize(bg, (320, 180)).astype(np.float32)

    homog = json.loads(homog_path.read_text(encoding="utf-8"))
    H_i2c = np.asarray(homog["H_img_to_court"], dtype=np.float64)
    H_c2i = np.asarray(homog["H_court_to_img"], dtype=np.float64)
    reproj_cm = float(homog["reproj_err_cm_dlt"]["mean"])

    # Polygon mask of outer doubles court (at 320x180) for overlay/replay-wipe rejection
    corners_m = np.array([[0.0, 0.0], [COURT_W, 0.0], [COURT_W, COURT_L], [0.0, COURT_L]], dtype=np.float64)
    corners_px, _ = project_points(H_c2i, corners_m)
    corners_sm = np.round(corners_px * np.array([320.0 / W_img, 180.0 / H_img])).astype(np.int32)
    court_poly_mask = np.zeros((180, 320), dtype=np.uint8)
    cv2.fillPoly(court_poly_mask, [corners_sm], 255)
    court_mask_bool = court_poly_mask > 0

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    start_f = max(0, int(round(args.start_sec * fps)))
    end_f = total_frames if args.end_sec <= 0 else min(total_frames, int(round(args.end_sec * fps)))
    dt_sample_sec = args.stride / fps

    print(f"=== RUN HEATMAP: {args.video_id} ===")
    print(f"  Model : {args.ckpt} ({model_tag}, in={in_ch}, img={img_size}, TTA={use_tta}, dev={device})")
    print(f"  Homog : {homog_path} (reproj mean={reproj_cm:.2f} cm)")
    print(f"  Range : f={start_f}->{end_f} ({start_f/fps:.1f}s -> {end_f/fps:.1f}s) | stride={args.stride} ({fps/args.stride:.1f} fps)")

    records = []
    pending_tensors, pending_meta = [], []

    def flush_batch():
        if not pending_tensors:
            return
        uvs = infer_batch(model, pending_tensors, device, use_tta=use_tta)
        pxs = np.array([[m["cx1"] + u * m["side"] - 0.5, m["cy1"] + v * m["side"] - 0.5]
                        for (u, v), m in zip(uvs, pending_meta)], dtype=np.float64)
        cxy, ok_h = project_points(H_i2c, pxs)
        for (px, py), (xm, ym), ok_p, m in zip(pxs, cxy, ok_h, pending_meta):
            rec = records[m["rec_i"]]
            rec["foot_px_x"] = round(float(px), 2)
            rec["foot_px_y"] = round(float(py), 2)
            if not ok_p:
                rec["is_valid"] = 0
                rec["reject_reason"] = "homography_invalid"
            elif not (-0.80 <= xm <= COURT_W + 0.80 and 6.20 <= ym <= COURT_L + 1.20):
                rec["court_x_m"] = round(float(xm), 4)
                rec["court_y_m"] = round(float(ym), 4)
                rec["is_valid"] = 0
                rec["reject_reason"] = "out_of_near_court"
            else:
                rec["court_x_m"] = round(float(xm), 4)
                rec["court_y_m"] = round(float(ym), 4)
                rec["is_valid"] = 1
                rec["reject_reason"] = ""
        pending_tensors.clear()
        pending_meta.clear()

    if start_f > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)

    f_idx = start_f
    sampled = 0
    while f_idx < end_f:
        if not cap.grab():
            break
        if (f_idx - start_f) % args.stride == 0:
            ok, frame = cap.retrieve()
            if not ok:
                f_idx += 1
                continue
            sampled += 1
            if frame.shape[:2] != (H_img, W_img):
                frame = cv2.resize(frame, (W_img, H_img))

            fs = cv2.resize(frame, (320, 180)).astype(np.float32)
            d_sm = np.abs(fs - bg_small).max(axis=2)
            cam_p70 = float(np.percentile(d_sm, 70))
            court_diff_pct = float((d_sm[court_mask_bool] > 28.0).mean())

            rec = {
                "frame_idx": f_idx,
                "time_sec": round(f_idx / fps, 3),
                "is_valid": 0,
                "reject_reason": "",
                "cam_ok": False,
                "cam_p70": round(cam_p70, 2),
                "court_diff_pct": round(court_diff_pct, 4),
                "foot_px_x": "",
                "foot_px_y": "",
                "court_x_m": "",
                "court_y_m": "",
                "lowy_px_x": "",
                "lowy_px_y": "",
                "bbox_x": "",
                "bbox_y": "",
                "bbox_w": "",
                "bbox_h": "",
            }

            if cam_p70 >= args.cam_p70_thresh:
                rec["reject_reason"] = "camera_cut"
            elif court_diff_pct > args.court_diff_thresh:
                rec["reject_reason"] = "scene_overlay"
            else:
                rec["cam_ok"] = True
                blob, _ = find_player_blob(frame, bg, use_shadow_filter=True, filter_banner=True)
                if blob is None:
                    rec["reject_reason"] = "no_blob"
                else:
                    bx, by, bw, bh, _, _ = blob
                    lx, ly = estimate_points(blob)["twofeet_lowy"]
                    rec["lowy_px_x"] = round(float(lx), 2)
                    rec["lowy_px_y"] = round(float(ly), 2)
                    rec["bbox_x"] = int(bx)
                    rec["bbox_y"] = int(by)
                    rec["bbox_w"] = int(bw)
                    rec["bbox_h"] = int(bh)
                    inp, (cx1, cy1, side) = build_input_tensor(frame, bg, blob, img_size, pad_scale, input_mode)
                    pending_tensors.append(inp)
                    pending_meta.append({"rec_i": len(records), "cx1": cx1, "cy1": cy1, "side": side})

            records.append(rec)
            if len(pending_tensors) >= args.batch_size:
                flush_batch()
            if sampled % 1000 == 0:
                print(f"  Tien do: f={f_idx}/{end_f} ({f_idx/fps:.0f}s) | {time.time()-t_start:.0f}s")
        f_idx += 1

    flush_batch()
    cap.release()

    # Post-processing filters
    margin_frames = int(round(args.cut_margin_sec * (fps / args.stride)))
    apply_cut_margin(records, margin_frames)
    apply_jump_filter(records, max_speed_mps=9.0, base_tol_m=0.65)

    valid_recs = [r for r in records if r["is_valid"] == 1]
    reject_counts = dict(Counter(r["reject_reason"] for r in records if r["is_valid"] == 0))

    # Export CSVs for TV3
    cols = [
        "frame_idx", "time_sec", "is_valid", "reject_reason",
        "cam_p70", "court_diff_pct",
        "foot_px_x", "foot_px_y", "court_x_m", "court_y_m",
        "lowy_px_x", "lowy_px_y", "bbox_x", "bbox_y", "bbox_w", "bbox_h",
    ]
    all_csv = out_dir / "coords_all.csv"
    val_csv = out_dir / "coords_valid.csv"
    for p, subset in [(all_csv, records), (val_csv, valid_recs)]:
        with open(p, "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
            w.writeheader()
            w.writerows(subset)

    stats = compute_zone_and_motion_stats(valid_recs, dt_sample_sec)
    heatmap_path = out_dir / "heatmap_bwf.png"
    qa_path = out_dir / "qa_samples.jpg"
    if valid_recs:
        save_bwf_heatmap(valid_recs, stats, heatmap_path, args.video_id, reproj_cm, dt_sample_sec, model_tag)
        save_qa_samples(video_path, valid_recs, qa_path)

    demo_info = None
    if args.demo_sec > 0 and valid_recs:
        demo_path = out_dir / "demo_overlay.mp4"
        demo_info = write_demo_video(video_path, records, demo_path, args.demo_sec, fps, args.stride)

    elapsed = time.time() - t_start
    summary = {
        "video_id": args.video_id,
        "video_path": str(video_path),
        "video_fps": round(fps, 3),
        "stride": args.stride,
        "sample_fps": round(fps / args.stride, 3),
        "range_sec": [round(start_f / fps, 2), round(end_f / fps, 2)],
        "sampled_frames": len(records),
        "valid_frames": len(valid_recs),
        "valid_pct": round(len(valid_recs) / max(1, len(records)) * 100.0, 2),
        "reject_counts": reject_counts,
        "homography_reproj_cm_mean": round(reproj_cm, 3),
        "model_tag": model_tag,
        "use_tta": use_tta,
        "stats": stats,
        "demo": demo_info,
        "runtime_sec": round(elapsed, 1),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n==================== KET QUA RUN HEATMAP ====================")
    print(f"  Video      : {args.video_id} ({len(records)} mau | {stats.get('valid_duration_min', 0):.2f} phut hop le)")
    print(f"  Hop le     : {len(valid_recs)}/{len(records)} ({summary['valid_pct']:.1f}%)")
    print(f"  Bi loai    : {reject_counts}")
    if stats:
        print(f"  Trung binh : X={stats['mean_pos_m']['x']:.2f}m, Y={stats['mean_pos_m']['y']:.2f}m")
        print(f"  Vung doc   : Net={stats['depth_pct']['front_net']:.1f}% | Mid={stats['depth_pct']['mid']:.1f}% | Back={stats['depth_pct']['back_base']:.1f}%")
        print(f"  Vung ngang : Left={stats['width_pct']['left']:.1f}% | Center={stats['width_pct']['center']:.1f}% | Right={stats['width_pct']['right']:.1f}%")
        print(f"  Quang duong: ~{stats['smoothed_est_distance_m']:.1f} m (lam muot, toc do TB {stats['smoothed_avg_speed_mps']:.2f} m/s)")
    print(f"  Thoi gian  : {elapsed:.1f}s")
    print(f"  File xuat  : {out_dir}/coords_all.csv | coords_valid.csv | heatmap_bwf.png | qa_samples.jpg | summary.json")
    print("=============================================================")


if __name__ == "__main__":
    main()