import argparse
import json
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

# Standard BWF badminton court dimensions (meters)
# Origin (0, 0) = Far-Left doubles outer corner
# X: 0 -> 6.10 m (left to right) | Y: 0 -> 13.40 m (far baseline to near baseline)
COURT_W = 6.10
COURT_L = 13.40
TRAM = 0.46          # Singles sideline inset from doubles sideline
NET_Y = 6.70
SHORT_SRV = 1.98     # Distance from net to short service line
LONG_DBL = 0.76      # Distance from baseline to doubles long service line

Y_FAR_SHORT = NET_Y - SHORT_SRV    # 4.72 m
Y_NEAR_SHORT = NET_Y + SHORT_SRV   # 8.68 m
Y_FAR_DBL_LONG = LONG_DBL          # 0.76 m
Y_NEAR_DBL_LONG = COURT_L - LONG_DBL  # 12.64 m
X_SGL_L = TRAM                     # 0.46 m
X_SGL_R = COURT_W - TRAM           # 5.64 m
X_CENTER = COURT_W / 2.0           # 3.05 m

PRESETS = {
    "doubles6": [
        ("1. Tren-Trai (bien ngoai DOI x cuoi san XA)", (0.0, 0.0)),
        ("2. Tren-Phai (bien ngoai DOI x cuoi san XA)", (COURT_W, 0.0)),
        ("3. Giua-Trai (bien ngoai DOI x vach giao cau ngan GAN)", (0.0, Y_NEAR_SHORT)),
        ("4. Giua-Phai (bien ngoai DOI x vach giao cau ngan GAN)", (COURT_W, Y_NEAR_SHORT)),
        ("5. Duoi-Trai (bien ngoai DOI x cuoi san GAN)", (0.0, COURT_L)),
        ("6. Duoi-Phai (bien ngoai DOI x cuoi san GAN)", (COURT_W, COURT_L)),
    ],
    "singles6": [
        ("1. Tren-Trai (bien trong DON x cuoi san XA)", (X_SGL_L, 0.0)),
        ("2. Tren-Phai (bien trong DON x cuoi san XA)", (X_SGL_R, 0.0)),
        ("3. Giua-Trai (bien trong DON x vach giao cau ngan GAN)", (X_SGL_L, Y_NEAR_SHORT)),
        ("4. Giua-Phai (bien trong DON x vach giao cau ngan GAN)", (X_SGL_R, Y_NEAR_SHORT)),
        ("5. Duoi-Trai (bien trong DON x cuoi san GAN)", (X_SGL_L, COURT_L)),
        ("6. Duoi-Phai (bien trong DON x cuoi san GAN)", (X_SGL_R, COURT_L)),
    ],
    "doubles4": [
        ("1. Tren-Trai (bien ngoai DOI x cuoi san XA)", (0.0, 0.0)),
        ("2. Tren-Phai (bien ngoai DOI x cuoi san XA)", (COURT_W, 0.0)),
        ("3. Duoi-Phai (bien ngoai DOI x cuoi san GAN)", (COURT_W, COURT_L)),
        ("4. Duoi-Trai (bien ngoai DOI x cuoi san GAN)", (0.0, COURT_L)),
    ],
}

# Line segments of full BWF court for visual verification
COURT_LINES = [
    ((0.0, 0.0), (COURT_W, 0.0), (0, 255, 0), 2),               # Far baseline
    ((0.0, COURT_L), (COURT_W, COURT_L), (0, 255, 0), 2),       # Near baseline
    ((0.0, 0.0), (0.0, COURT_L), (0, 255, 0), 2),               # Left doubles sideline
    ((COURT_W, 0.0), (COURT_W, COURT_L), (0, 255, 0), 2),       # Right doubles sideline
    ((X_SGL_L, 0.0), (X_SGL_L, COURT_L), (255, 255, 0), 2),     # Left singles sideline
    ((X_SGL_R, 0.0), (X_SGL_R, COURT_L), (255, 255, 0), 2),     # Right singles sideline
    ((0.0, Y_FAR_DBL_LONG), (COURT_W, Y_FAR_DBL_LONG), (0, 220, 255), 1),
    ((0.0, Y_NEAR_DBL_LONG), (COURT_W, Y_NEAR_DBL_LONG), (0, 220, 255), 1),
    ((0.0, Y_FAR_SHORT), (COURT_W, Y_FAR_SHORT), (0, 200, 255), 2),
    ((0.0, Y_NEAR_SHORT), (COURT_W, Y_NEAR_SHORT), (0, 200, 255), 2),
    ((X_CENTER, 0.0), (X_CENTER, Y_FAR_SHORT), (255, 200, 0), 1),
    ((X_CENTER, Y_NEAR_SHORT), (X_CENTER, COURT_L), (255, 200, 0), 2),
    ((0.0, NET_Y), (COURT_W, NET_Y), (0, 0, 255), 2),           # Floor projection of net
]


def read_image(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return img


def write_image(path: Path, img: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(path.suffix, img)
    if not ok:
        raise RuntimeError(f"Khong ghi duoc anh: {path}")
    buf.tofile(str(path))


def normalize_points(pts: np.ndarray):
    pts = np.asarray(pts, dtype=np.float64)
    mean = pts.mean(axis=0)
    shifted = pts - mean
    mean_dist = float(np.mean(np.hypot(shifted[:, 0], shifted[:, 1])))
    scale = np.sqrt(2.0) / max(mean_dist, 1e-12)
    T = np.array([
        [scale, 0.0, -scale * mean[0]],
        [0.0, scale, -scale * mean[1]],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)
    ph = np.column_stack([pts, np.ones(len(pts))])
    pn = (T @ ph.T).T[:, :2]
    return pn, T


def compute_homography_dlt(src_pts: np.ndarray, dst_pts: np.ndarray) -> np.ndarray:
    """Normalized Direct Linear Transform (DLT) via SVD (pure NumPy)."""
    assert len(src_pts) >= 4 and len(src_pts) == len(dst_pts)
    sn, Ts = normalize_points(src_pts)
    dn, Td = normalize_points(dst_pts)
    rows = []
    for (x, y), (u, v) in zip(sn, dn):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    A = np.asarray(rows, dtype=np.float64)
    _, _, vt = np.linalg.svd(A)
    H_n = vt[-1].reshape(3, 3)
    H = np.linalg.inv(Td) @ H_n @ Ts
    if abs(H[2, 2]) > 1e-12:
        H = H / H[2, 2]
    return H


def project_points(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    ph = np.column_stack([pts, np.ones(len(pts))])
    out = (H @ ph.T).T
    w = np.where(np.abs(out[:, 2:3]) < 1e-12, 1e-12, out[:, 2:3])
    return out[:, :2] / w


def build_background(video_path: Path, out_path: Path, start_sec: float, end_sec: float, num_samples: int):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Khong mo duoc video: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    dur = total_frames / fps

    t0 = max(0.0, start_sec)
    t1 = dur if end_sec <= 0 else min(dur, end_sec)
    if t1 <= t0:
        raise ValueError(f"Khoang thoi gian khong hop le: {t0} -> {t1} (video dai {dur:.1f}s)")

    secs = np.linspace(t0 + 0.5, max(t0 + 0.5, t1 - 0.5), num_samples)
    frames = []
    for s in secs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(s * fps)))
        ok, frame = cap.read()
        if ok:
            frames.append(frame)
    cap.release()
    if len(frames) < 5:
        raise RuntimeError(f"Chi doc duoc {len(frames)} frame tu {video_path}")

    stack = np.stack(frames, axis=0)
    med1 = np.median(stack, axis=0).astype(np.uint8)

    # Pass 2: drop replay / cut / close-up outlier frames far from dominant court median
    small_med = cv2.resize(med1, (320, 180)).astype(np.float32)
    maes = np.array([
        float(np.mean(np.abs(cv2.resize(f, (320, 180)).astype(np.float32) - small_med)))
        for f in frames
    ])
    thresh = max(1.8 * float(np.median(maes)), float(np.percentile(maes, 20)) + 5.0)
    keep_idx = np.where(maes <= thresh)[0]
    if len(keep_idx) < max(8, int(0.45 * len(frames))):
        keep_idx = np.argsort(maes)[: max(8, int(0.60 * len(frames)))]

    clean_bg = np.median(stack[keep_idx], axis=0).astype(np.uint8)
    write_image(out_path, clean_bg)
    print(f"[BG] Lay {len(frames)} frame ({t0:.0f}s -> {t1:.0f}s), giu {len(keep_idx)} frame san tinh (loai {len(frames)-len(keep_idx)} frame replay/khac)")
    print(f"[BG] Da luu anh nen: {out_path}")
    return clean_bg


def draw_court_overlay(img: np.ndarray, H_court_to_img: np.ndarray, img_pts: np.ndarray, mean_cm: float):
    vis = img.copy()
    for p1, p2, color, thick in COURT_LINES:
        q = project_points(H_court_to_img, np.array([p1, p2]))
        pt1 = (int(round(q[0, 0])), int(round(q[0, 1])))
        pt2 = (int(round(q[1, 0])), int(round(q[1, 1])))
        cv2.line(vis, pt1, pt2, color, thick, cv2.LINE_AA)
    for idx, (px, py) in enumerate(img_pts, 1):
        c = (int(round(px)), int(round(py)))
        cv2.circle(vis, c, 6, (255, 0, 255), -1)
        cv2.circle(vis, c, 8, (255, 255, 255), 1)
        cv2.putText(vis, str(idx), (c[0] + 10, c[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, f"Reproj err mean = {mean_cm:.2f} cm | [S] Luu  [R] Click lai  [Q] Thoat",
                (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
    return vis


def local_cm_per_px(H_img_to_court: np.ndarray, H_court_to_img: np.ndarray, court_xy):
    p0 = project_points(H_court_to_img, np.array([court_xy]))[0]
    p_dx = project_points(H_img_to_court, np.array([p0, [p0[0] + 1.0, p0[1]]]))
    p_dy = project_points(H_img_to_court, np.array([p0, [p0[0], p0[1] + 1.0]]))
    cm_x = float(np.hypot(*(p_dx[1] - p_dx[0])) * 100.0)
    cm_y = float(np.hypot(*(p_dy[1] - p_dy[0])) * 100.0)
    return cm_x, cm_y


def evaluate_and_save(bg: np.ndarray, img_pts: np.ndarray, court_pts: np.ndarray,
                      video_id: str, bg_path: Path, preset: str, out_json: Path, out_vis: Path):
    H_i2c = compute_homography_dlt(img_pts, court_pts)
    H_c2i = np.linalg.inv(H_i2c)
    H_c2i = H_c2i / H_c2i[2, 2]

    proj_court = project_points(H_i2c, img_pts)
    errs_cm = np.hypot(*(proj_court - court_pts).T) * 100.0
    proj_img = project_points(H_c2i, court_pts)
    errs_px = np.hypot(*(proj_img - img_pts).T)

    # Sanity check against OpenCV findHomography
    H_cv2, _ = cv2.findHomography(img_pts.astype(np.float64), court_pts.astype(np.float64), method=0)
    proj_cv2 = project_points(H_cv2, img_pts)
    errs_cm_cv2 = np.hypot(*(proj_cv2 - court_pts).T) * 100.0

    scale_near = local_cm_per_px(H_i2c, H_c2i, (X_CENTER, 10.80))
    scale_base = local_cm_per_px(H_i2c, H_c2i, (X_CENTER, 13.00))

    print("\n=== KET QUA HOMOGRAPHY (NORMALIZED DLT) ===")
    print(f"  Preset      : {preset} ({len(img_pts)} diem)")
    print(f"  Reproj DLT  : mean={errs_cm.mean():.2f} cm | max={errs_cm.max():.2f} cm | px_mean={errs_px.mean():.2f} px")
    print(f"  Reproj CV2  : mean={errs_cm_cv2.mean():.2f} cm (doi chieu sanity check)")
    print(f"  Ti le gan Y=10.8m (giua san gan): {scale_near[0]:.2f} cm/px (ngang), {scale_near[1]:.2f} cm/px (doc)")
    print(f"  Ti le gan Y=13.0m (cuoi san gan): {scale_base[0]:.2f} cm/px (ngang), {scale_base[1]:.2f} cm/px (doc)")

    vis = draw_court_overlay(bg, H_c2i, img_pts, float(errs_cm.mean()))
    out_json.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "video_id": video_id,
        "bg_path": str(bg_path.relative_to(ROOT)) if bg_path.is_relative_to(ROOT) else str(bg_path),
        "img_w": int(bg.shape[1]),
        "img_h": int(bg.shape[0]),
        "preset": preset,
        "court_dims_m": {
            "width_doubles": COURT_W,
            "length": COURT_L,
            "tramline": TRAM,
            "width_singles": round(COURT_W - 2 * TRAM, 2),
            "net_y": NET_Y,
            "short_service_from_net": SHORT_SRV,
            "doubles_long_from_baseline": LONG_DBL,
        },
        "image_points_px": img_pts.tolist(),
        "court_points_m": court_pts.tolist(),
        "H_img_to_court": H_i2c.tolist(),
        "H_court_to_img": H_c2i.tolist(),
        "reproj_err_cm_dlt": {
            "mean": float(errs_cm.mean()),
            "max": float(errs_cm.max()),
            "per_point": [round(float(v), 3) for v in errs_cm],
        },
        "reproj_err_px_dlt": {
            "mean": float(errs_px.mean()),
            "max": float(errs_px.max()),
        },
        "reproj_err_cm_cv2_mean": float(errs_cm_cv2.mean()),
        "cm_per_px_near_mid": {"x": round(scale_near[0], 4), "y": round(scale_near[1], 4)},
        "cm_per_px_near_base": {"x": round(scale_base[0], 4), "y": round(scale_base[1], 4)},
    }
    out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    write_image(out_vis, vis)
    print(f"[LUU] JSON : {out_json}")
    print(f"[LUU] Anh  : {out_vis}")
    return vis


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-id", type=str, default="match1_denmark_test")
    ap.add_argument("--video", type=str, default="", help="Duong dan mp4 (mac dinh: data/raw_videos/<video_id>.mp4)")
    ap.add_argument("--bg", type=str, default="", help="Duong dan anh nen co san (bo qua buoc tao bg)")
    ap.add_argument("--make-bg", action="store_true", help="Tao lai anh nen tu video bang median 2 luot")
    ap.add_argument("--start-sec", type=float, default=0.0)
    ap.add_argument("--end-sec", type=float, default=0.0)
    ap.add_argument("--bg-samples", type=int, default=45)
    ap.add_argument("--preset", choices=list(PRESETS.keys()), default="doubles6")
    ap.add_argument("--points", type=str, default="", help="Bo qua click tay: 'x1,y1;x2,y2;...'")
    args = ap.parse_args()

    bg_path = Path(args.bg) if args.bg else ROOT / "data" / "dataset_v1" / "bg_temp" / f"{args.video_id}_bg.png"
    video_path = Path(args.video) if args.video else ROOT / "data" / "raw_videos" / f"{args.video_id}.mp4"
    out_json = ROOT / "data" / "calibration" / f"{args.video_id}_homography.json"
    out_vis = ROOT / "models" / f"check_homography_{args.video_id}.jpg"

    if args.make_bg or not bg_path.exists():
        bg = build_background(video_path, bg_path, args.start_sec, args.end_sec, args.bg_samples)
    else:
        bg = read_image(bg_path)
        print(f"[BG] Dung anh nen co san: {bg_path} ({bg.shape[1]}x{bg.shape[0]})")

    spec = PRESETS[args.preset]
    court_pts = np.array([p[1] for p in spec], dtype=np.float64)

    if args.points:
        img_pts = np.array([[float(v) for v in pair.split(",")] for pair in args.points.split(";")], dtype=np.float64)
        if len(img_pts) != len(court_pts):
            raise ValueError(f"--points can dung {len(court_pts)} diem cho preset {args.preset}")
        evaluate_and_save(bg, img_pts, court_pts, args.video_id, bg_path, args.preset, out_json, out_vis)
        return

    H_img, W_img = bg.shape[:2]
    disp_scale = min(1.0, 1280.0 / W_img, 800.0 / H_img)
    dw, dh = int(round(W_img * disp_scale)), int(round(H_img * disp_scale))

    clicked = []
    cursor = [W_img // 2, H_img // 2]
    win = f"Calibrate Court: {args.video_id} ({args.preset})"
    print("\n=== HUONG DAN CLICK ===")
    for label, xy in spec:
        print(f"  {label} -> ({xy[0]:.2f}m, {xy[1]:.2f}m)")
    print("Phim: Left-click=them | [Z]=hoan tac | [R]=lam lai | [Enter/Space]=tinh thu | [Q]=thoat\n")

    def on_mouse(event, x, y, flags, param):
        ox = np.clip(x / disp_scale, 0, W_img - 1)
        oy = np.clip(y / disp_scale, 0, H_img - 1)
        cursor[0], cursor[1] = int(round(ox)), int(round(oy))
        if event == cv2.EVENT_LBUTTONDOWN and len(clicked) < len(spec):
            clicked.append((float(ox), float(oy)))
            print(f"  Da chon {len(clicked)}/{len(spec)}: ({ox:.1f}, {oy:.1f}) <- {spec[len(clicked)-1][0]}")

    cv2.namedWindow(win, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win, on_mouse)

    while True:
        canvas = bg.copy()
        for i, (px, py) in enumerate(clicked, 1):
            c = (int(round(px)), int(round(py)))
            cv2.circle(canvas, c, 5, (255, 0, 255), -1)
            cv2.putText(canvas, str(i), (c[0] + 8, c[1] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if len(clicked) < len(spec):
            msg = f"Click {spec[len(clicked)][0]}  [{len(clicked)}/{len(spec)}]  (Z=undo R=reset)"
            col = (0, 255, 255)
        else:
            msg = "Du diem! Nhan [Enter/Space] de ve luoi san kiem tra | [Z]=sua diem cuoi | [R]=lam lai"
            col = (0, 255, 0)
        cv2.putText(canvas, msg, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(canvas, msg, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, col, 2, cv2.LINE_AA)

        disp = cv2.resize(canvas, (dw, dh)) if disp_scale < 1.0 else canvas

        # 3x loupe magnifier around cursor (drawn in top-right or top-left corner away from cursor)
        rad = 28
        cx, cy = cursor
        x1, y1 = max(0, cx - rad), max(0, cy - rad)
        x2, y2 = min(W_img, cx + rad), min(H_img, cy + rad)
        patch = bg[y1:y2, x1:x2]
        if patch.size > 0:
            loupe_sz = 168
            pad = np.zeros((2 * rad, 2 * rad, 3), dtype=np.uint8)
            pad[y1 - (cy - rad) : y2 - (cy - rad), x1 - (cx - rad) : x2 - (cx - rad)] = patch
            loupe = cv2.resize(pad, (loupe_sz, loupe_sz), interpolation=cv2.INTER_NEAREST)
            m = loupe_sz // 2
            cv2.line(loupe, (m - 12, m), (m + 12, m), (0, 255, 0), 1)
            cv2.line(loupe, (m, m - 12), (m, m + 12), (0, 255, 0), 1)
            cv2.rectangle(loupe, (0, 0), (loupe_sz - 1, loupe_sz - 1), (0, 255, 255), 2)
            ox_l = 12 if cx > W_img // 2 else dw - loupe_sz - 12
            oy_l = 46
            if oy_l + loupe_sz < dh:
                disp[oy_l : oy_l + loupe_sz, ox_l : ox_l + loupe_sz] = loupe

        cv2.imshow(win, disp)
        k = cv2.waitKey(20) & 0xFF
        if k in (ord("q"), 27):
            cv2.destroyAllWindows()
            return
        if k == ord("z") and clicked:
            clicked.pop()
        if k == ord("r"):
            clicked.clear()
        if k in (13, 32) and len(clicked) == len(spec):
            pts_arr = np.array(clicked, dtype=np.float64)
            H_i2c = compute_homography_dlt(pts_arr, court_pts)
            H_c2i = np.linalg.inv(H_i2c)
            H_c2i = H_c2i / H_c2i[2, 2]
            errs_cm = np.hypot(*(project_points(H_i2c, pts_arr) - court_pts).T) * 100.0
            prev = draw_court_overlay(bg, H_c2i, pts_arr, float(errs_cm.mean()))
            prev_disp = cv2.resize(prev, (dw, dh)) if disp_scale < 1.0 else prev
            cv2.imshow(win, prev_disp)
            while True:
                k2 = cv2.waitKey(20) & 0xFF
                if k2 == ord("s"):
                    evaluate_and_save(bg, pts_arr, court_pts, args.video_id, bg_path, args.preset, out_json, out_vis)
                    cv2.destroyAllWindows()
                    return
                if k2 == ord("r"):
                    clicked.clear()
                    break
                if k2 in (ord("q"), 27):
                    cv2.destroyAllWindows()
                    return


if __name__ == "__main__":
    main()