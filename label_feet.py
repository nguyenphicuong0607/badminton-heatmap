import argparse
import csv
from pathlib import Path
import cv2
import numpy as np

BAR_H = 66
MAX_W = 1280
MAX_H = 720
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
FIELDS = ["image", "orig_w", "orig_h", "status", "near_x", "near_y"]


def imread_unicode(path: Path):
    data = np.fromfile(str(path), dtype=np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size > 0 else None


def load_labels(csv_path: Path) -> dict[str, dict[str, str]]:
    labels: dict[str, dict[str, str]] = {}
    if not csv_path.exists():
        return labels
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            name = row.get("image", "").strip()
            if name:
                labels[name] = row
    return labels


def save_labels(csv_path: Path, images: list[Path], labels: dict[str, dict[str, str]]):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        for p in images:
            if p.name in labels:
                writer.writerow({k: labels[p.name].get(k, "") for k in FIELDS})


def main():
    parser = argparse.ArgumentParser(description="Cham 1 diem giua 2 ban chan VDV GAN CAMERA (orig_px)")
    parser.add_argument("batch_dir", help="Thu muc anh duoc giao, vd: data/dataset_v1/label_batches/TV1")
    parser.add_argument("--out", default=None, help="File CSV dau ra (mac dinh: <batch_dir>/labels_<ten>.csv)")
    args = parser.parse_args()

    batch_dir = Path(args.batch_dir)
    if not batch_dir.is_dir():
        raise SystemExit(f"[LOI] Khong tim thay thu muc: {batch_dir}")

    images = sorted(p for p in batch_dir.iterdir() if p.is_file() and p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"[LOI] Khong co anh trong {batch_dir}")

    csv_path = Path(args.out) if args.out else batch_dir / f"labels_{batch_dir.name}.csv"
    labels = load_labels(csv_path)
    idx = next((i for i, p in enumerate(images) if p.name not in labels), 0)

    state = {
        "point": None,     # (ox, oy) in orig_px
        "mouse_xy": None,
        "scale": 1.0,
        "orig_w": 1,
        "orig_h": 1,
        "notice": "",
    }

    win_name = f"Label NEAR Player - {batch_dir.name}"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_MOUSEMOVE:
            state["mouse_xy"] = (x, y - BAR_H) if y >= BAR_H else None
        elif event == cv2.EVENT_LBUTTONDOWN and y >= BAR_H:
            ox = max(0, min(state["orig_w"] - 1, int(round(x / state["scale"]))))
            oy = max(0, min(state["orig_h"] - 1, int(round((y - BAR_H) / state["scale"]))))
            state["point"] = (ox, oy)  # click lai se doi diem luon
            state["notice"] = ""
        elif event == cv2.EVENT_RBUTTONDOWN:
            state["point"] = None
            state["notice"] = ""

    cv2.setMouseCallback(win_name, on_mouse)

    current_idx = -1
    disp_base = None

    def load_current(i: int):
        nonlocal current_idx, disp_base
        p = images[i]
        img = imread_unicode(p)
        if img is None:
            raise RuntimeError(f"Khong doc duoc anh: {p}")
        oh, ow = img.shape[:2]
        scale = min(1.0, MAX_W / ow, MAX_H / oh)
        dw, dh = max(1, int(round(ow * scale))), max(1, int(round(oh * scale)))
        disp_base = cv2.resize(img, (dw, dh)) if scale < 1.0 else img.copy()

        state["orig_w"] = ow
        state["orig_h"] = oh
        state["scale"] = scale
        state["notice"] = ""
        state["point"] = None

        row = labels.get(p.name)
        if row and row.get("status") == "ok":
            try:
                state["point"] = (int(row["near_x"]), int(row["near_y"]))
            except (KeyError, ValueError):
                state["point"] = None
        current_idx = i

    while True:
        if current_idx != idx:
            load_current(idx)

        img_path = images[idx]
        dw = disp_base.shape[1]
        canvas = np.zeros((BAR_H + disp_base.shape[0], dw, 3), dtype=np.uint8)
        canvas[:BAR_H] = (32, 32, 32)
        view = disp_base.copy()

        if state["mouse_xy"] is not None:
            mx, my = state["mouse_xy"]
            if 0 <= mx < dw and 0 <= my < view.shape[0]:
                cv2.line(view, (mx, 0), (mx, view.shape[0] - 1), (180, 180, 180), 1)
                cv2.line(view, (0, my), (dw - 1, my), (180, 180, 180), 1)

        pt = state["point"]
        if pt is not None:
            dx = int(round(pt[0] * state["scale"]))
            dy = int(round(pt[1] * state["scale"]))
            cv2.circle(view, (dx, dy), 6, (0, 255, 0), -1)
            cv2.circle(view, (dx, dy), 8, (0, 0, 0), 2)
            cv2.putText(view, "NEAR", (dx + 10, max(20, dy - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2, cv2.LINE_AA)

        canvas[BAR_H:] = view

        saved_row = labels.get(img_path.name)
        status_txt = saved_row["status"].upper() if saved_row else "CHUA CHAM"
        line1 = f"[{idx + 1}/{len(images)}] {img_path.name} | Xong: {len(labels)}/{len(images)} | {status_txt}"
        line2 = state["notice"] or "1 CLICK vao GIUA 2 CHAN VDV GAN CAMERA (nua san duoi) | SPACE: Luu&Tiep | S: Bo qua | R/Phai: Xoa | B: Lui | Q: Thoat"
        line2_color = (0, 180, 255) if state["notice"] else (220, 220, 220)

        cv2.putText(canvas, line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(canvas, line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.44, line2_color, 1, cv2.LINE_AA)

        cv2.imshow(win_name, canvas)
        key = cv2.waitKey(20) & 0xFF

        if cv2.getWindowProperty(win_name, cv2.WND_PROP_VISIBLE) < 1:
            break
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (32, 13, 10):
            if pt is not None:
                labels[img_path.name] = {
                    "image": img_path.name,
                    "orig_w": str(state["orig_w"]),
                    "orig_h": str(state["orig_h"]),
                    "status": "ok",
                    "near_x": str(pt[0]),
                    "near_y": str(pt[1]),
                }
                save_labels(csv_path, images, labels)
                if idx < len(images) - 1:
                    idx += 1
                else:
                    state["notice"] = "DA XONG ANH CUOI! Bam Q de thoat (hoac B de xem lai)."
            else:
                state["notice"] = "Chua click vi tri VDV gan camera (hoac bam S de bo qua)."
        elif key in (ord("s"), ord("S")):
            labels[img_path.name] = {
                "image": img_path.name,
                "orig_w": str(state["orig_w"]),
                "orig_h": str(state["orig_h"]),
                "status": "skip",
                "near_x": "",
                "near_y": "",
            }
            save_labels(csv_path, images, labels)
            if idx < len(images) - 1:
                idx += 1
            else:
                state["notice"] = "DA XONG ANH CUOI! Bam Q de thoat (hoac B de xem lai)."
        elif key in (ord("r"), ord("R"), ord("u"), ord("U"), ord("z"), ord("Z")):
            state["point"] = None
            state["notice"] = ""
        elif key in (ord("b"), ord("B"), 8):
            idx = max(0, idx - 1)
        elif key in (ord("n"), ord("N")):
            idx = min(len(images) - 1, idx + 1)

    save_labels(csv_path, images, labels)
    cv2.destroyAllWindows()
    print(f"Da luu {len(labels)}/{len(images)} dong vao {csv_path}")


if __name__ == "__main__":
    main()