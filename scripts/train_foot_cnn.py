import argparse
import csv
import json
import random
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from test_foot_fix import find_player_blob, estimate_points

REQUIRED_COLS = ("image", "rel_path", "member", "video_id", "orig_w", "orig_h", "near_x", "near_y")
MODE_CHANNELS = {"mask": 1, "diff_mask": 2, "gray_mask": 2, "rgb_mask": 4}


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_image(path: Path) -> np.ndarray:
    buf = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Khong doc duoc anh: {path}")
    return img


def read_csv_rows(csv_path: Path):
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fields = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLS if c not in fields]
        if missing:
            raise KeyError(f"CSV {csv_path} thieu cot: {missing}. Hien co: {fields}")
        return list(reader)


def extract_samples_from_rows(rows, bg_dir: Path, pad_scale: float, tag: str):
    """Run find_player_blob once per image; cache native-res RGB, abs-diff, and exact fg_mask."""
    bg_cache = {}
    samples = []
    missed_blobs = []
    warned_resize = set()

    for row in rows:
        video_id = row["video_id"].strip()
        img_name = row["image"].strip()
        img_path = ROOT / row["rel_path"].strip()
        if not img_path.exists():
            raise FileNotFoundError(f"Khong tim thay anh: {img_path}")

        gx, gy = float(row["near_x"]), float(row["near_y"])
        frame = read_image(img_path)
        H, W = frame.shape[:2]

        bg_key = (video_id, H, W)
        if bg_key not in bg_cache:
            bg_path = bg_dir / f"{video_id}_bg.png"
            if not bg_path.exists():
                raise FileNotFoundError(f"Khong thay anh nen: {bg_path}")
            bg = read_image(bg_path)
            if bg.shape[:2] != (H, W):
                if bg_key not in warned_resize:
                    print(f"  [CANH BAO] Resize bg {bg_path.name} -> {W}x{H}")
                    warned_resize.add(bg_key)
                bg = cv2.resize(bg, (W, H), interpolation=cv2.INTER_LINEAR)
            bg_cache[bg_key] = bg
        bg = bg_cache[bg_key]

        blob, _rejected_banners = find_player_blob(
            frame, bg, use_shadow_filter=True, filter_banner=True
        )
        if blob is None:
            missed_blobs.append({"image": img_name, "video_id": video_id})
            continue

        bx, by, bw, bh, ys, xs = blob
        hx, hy = estimate_points(blob)["twofeet_lowy"]

        cx = bx + 0.5 * bw
        cy = by + 0.55 * bh
        base_side = max(32.0, max(bw, bh) * pad_scale)

        max_side = int(np.ceil(base_side * 1.56)) + 4
        rx1 = max(0, int(np.floor(cx - 0.5 * max_side)))
        ry1 = max(0, int(np.floor(cy - 0.5 * max_side)))
        rx2 = min(W, int(np.ceil(cx + 0.5 * max_side)))
        ry2 = min(H, int(np.ceil(cy + 0.5 * max_side)))

        roi_img = frame[ry1:ry2, rx1:rx2].copy()
        roi_bg = bg[ry1:ry2, rx1:rx2]
        roi_diff = np.abs(roi_img.astype(np.int16) - roi_bg.astype(np.int16)).max(axis=2).astype(np.uint8)

        roi_mask = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
        abs_x = xs + bx
        abs_y = ys + by
        in_r = (abs_x >= rx1) & (abs_x < rx2) & (abs_y >= ry1) & (abs_y < ry2)
        roi_mask[abs_y[in_r] - ry1, abs_x[in_r] - rx1] = 255

        side0 = max(32, int(round(base_side)))
        cx1_0 = int(round(cx - 0.5 * side0))
        cy1_0 = int(round(cy - 0.5 * side0))
        u0 = (gx + 0.5 - cx1_0) / float(side0)
        v0 = (gy + 0.5 - cy1_0) / float(side0)
        in_base_crop = (0.02 <= u0 <= 0.98) and (0.02 <= v0 <= 0.98)

        samples.append({
            "image": img_name,
            "video_id": video_id,
            "member": row["member"].strip(),
            "H": float(H),
            "W": float(W),
            "gt_x": gx,
            "gt_y": gy,
            "heur_x": float(hx),
            "heur_y": float(hy),
            "bbox": (bx, by, bw, bh),
            "cx": float(cx),
            "cy": float(cy),
            "base_side": float(base_side),
            "cx1_0": cx1_0,
            "cy1_0": cy1_0,
            "side0": side0,
            "in_base_crop": bool(in_base_crop),
            "rx1": rx1,
            "ry1": ry1,
            "roi_img": roi_img,
            "roi_diff": roi_diff,
            "roi_mask": roi_mask,
        })

    dist_counts = dict(sorted(Counter(s["video_id"] for s in samples).items()))
    print(f"  [{tag}] {len(samples)} mau hop le | miss_blob={len(missed_blobs)} | theo tran: {dist_counts}")
    oob = [s for s in samples if not s["in_base_crop"]]
    for s in oob:
        he = np.hypot(s["heur_x"] - s["gt_x"], s["heur_y"] - s["gt_y"])
        print(f"    [OOB] {s['image']} ({s['video_id']}, {s['member']}) | lowy err={he:.1f}px (loai khoi train loss, giu trong eval)")
    return samples, missed_blobs


def crop_from_native_roi(s, cx1: int, cy1: int, side: int, out_size: int):
    side = max(16, int(side))
    crop_img = np.zeros((side, side, 3), dtype=np.uint8)
    crop_diff = np.zeros((side, side), dtype=np.uint8)
    crop_mask = np.zeros((side, side), dtype=np.uint8)

    rx1, ry1 = s["rx1"], s["ry1"]
    rh, rw = s["roi_mask"].shape
    rx2, ry2 = rx1 + rw, ry1 + rh

    ix1, iy1 = max(cx1, rx1), max(cy1, ry1)
    ix2, iy2 = min(cx1 + side, rx2), min(cy1 + side, ry2)
    if ix2 > ix1 and iy2 > iy1:
        dy1, dy2 = iy1 - cy1, iy2 - cy1
        dx1, dx2 = ix1 - cx1, ix2 - cx1
        sy1, sy2 = iy1 - ry1, iy2 - ry1
        sx1, sx2 = ix1 - rx1, ix2 - rx1
        crop_img[dy1:dy2, dx1:dx2] = s["roi_img"][sy1:sy2, sx1:sx2]
        crop_diff[dy1:dy2, dx1:dx2] = s["roi_diff"][sy1:sy2, sx1:sx2]
        crop_mask[dy1:dy2, dx1:dx2] = s["roi_mask"][sy1:sy2, sx1:sx2]

    interp = cv2.INTER_AREA if side > out_size else cv2.INTER_LINEAR
    crop_img = cv2.resize(crop_img, (out_size, out_size), interpolation=interp)
    crop_diff = cv2.resize(crop_diff, (out_size, out_size), interpolation=interp)
    crop_mask = cv2.resize(crop_mask, (out_size, out_size), interpolation=interp)
    return crop_img, crop_diff, crop_mask


def apply_color_aug(crop_img: np.ndarray) -> np.ndarray:
    """Heavy court-color-breaking aug: full HSV hue rotation, channel shuffle, grayscale."""
    out = crop_img
    if random.random() < 0.85:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV)
        shift = random.randint(0, 179)
        hsv[..., 0] = ((hsv[..., 0].astype(np.int16) + shift) % 180).astype(np.uint8)
        s_mul = random.uniform(0.55, 1.45)
        v_mul = random.uniform(0.70, 1.30)
        hsv[..., 1] = np.clip(hsv[..., 1].astype(np.float32) * s_mul, 0, 255).astype(np.uint8)
        hsv[..., 2] = np.clip(hsv[..., 2].astype(np.float32) * v_mul, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    if random.random() < 0.35:
        perm = np.random.permutation(3)
        out = np.ascontiguousarray(out[..., perm])
    if random.random() < 0.15:
        g = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        out = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    return out


class FootCropDataset(Dataset):
    def __init__(self, samples, img_size: int = 96, is_train: bool = True,
                 input_mode: str = "diff_mask", color_aug: bool = True):
        self.img_size = img_size
        self.is_train = is_train
        self.input_mode = input_mode
        self.color_aug = color_aug
        self.samples = [s for s in samples if s["in_base_crop"]] if is_train else samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        s = self.samples[idx]
        if self.is_train:
            base_s = s["base_side"]
            chosen = None
            for _ in range(8):
                side = max(24, int(round(base_s * random.uniform(0.84, 1.22))))
                cx = s["cx"] + random.uniform(-0.12, 0.12) * base_s
                cy = s["cy"] + random.uniform(-0.12, 0.12) * base_s
                cx1 = int(round(cx - 0.5 * side))
                cy1 = int(round(cy - 0.5 * side))
                u = (s["gt_x"] + 0.5 - cx1) / float(side)
                v = (s["gt_y"] + 0.5 - cy1) / float(side)
                if 0.04 <= u <= 0.96 and 0.04 <= v <= 0.96:
                    chosen = (cx1, cy1, side, u, v)
                    break
            if chosen is None:
                cx1, cy1, side = s["cx1_0"], s["cy1_0"], s["side0"]
                u = (s["gt_x"] + 0.5 - cx1) / float(side)
                v = (s["gt_y"] + 0.5 - cy1) / float(side)
            else:
                cx1, cy1, side, u, v = chosen

            crop_img, crop_diff, crop_mask = crop_from_native_roi(s, cx1, cy1, side, self.img_size)

            if random.random() < 0.5:
                crop_img = np.ascontiguousarray(crop_img[:, ::-1, :])
                crop_diff = np.ascontiguousarray(crop_diff[:, ::-1])
                crop_mask = np.ascontiguousarray(crop_mask[:, ::-1])
                u = 1.0 - u

            if random.random() < 0.30:
                k = np.ones((3, 3), np.uint8)
                crop_mask = cv2.dilate(crop_mask, k, 1) if random.random() < 0.5 else cv2.erode(crop_mask, k, 1)
            mask_f = crop_mask.astype(np.float32) / 255.0
            if self.input_mode != "mask" and random.random() < 0.12:
                mask_f *= random.uniform(0.0, 0.4)
        else:
            cx1, cy1, side = s["cx1_0"], s["cy1_0"], s["side0"]
            u = (s["gt_x"] + 0.5 - cx1) / float(side)
            v = (s["gt_y"] + 0.5 - cy1) / float(side)
            crop_img, crop_diff, crop_mask = crop_from_native_roi(s, cx1, cy1, side, self.img_size)
            mask_f = crop_mask.astype(np.float32) / 255.0

        if self.input_mode == "mask":
            inp = mask_f[None, ...]
        elif self.input_mode == "diff_mask":
            diff_f = crop_diff.astype(np.float32) / 255.0
            if self.is_train:
                diff_f = np.power(np.clip(diff_f, 1e-6, 1.0), random.uniform(0.80, 1.25))
                diff_f = diff_f * random.uniform(0.65, 1.40)
                if random.random() < 0.35:
                    diff_f = diff_f + np.random.normal(0.0, 0.02, size=diff_f.shape).astype(np.float32)
                diff_f = np.clip(diff_f, 0.0, 1.0)
            inp = np.stack([diff_f, mask_f], axis=0)
        elif self.input_mode == "gray_mask":
            if self.is_train:
                img_f = crop_img.astype(np.float32) * random.uniform(0.80, 1.20) + random.uniform(-20.0, 20.0)
                if random.random() < 0.35:
                    img_f = img_f + np.random.normal(0.0, 4.0, size=img_f.shape).astype(np.float32)
                crop_img = np.clip(img_f, 0.0, 255.0).astype(np.uint8)
            g = cv2.cvtColor(crop_img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            g = np.clip((g - g.mean()) / (g.std() + 1e-4), -3.0, 3.0) / 3.0
            inp = np.stack([g, mask_f], axis=0)
        elif self.input_mode == "rgb_mask":
            if self.is_train:
                if self.color_aug:
                    crop_img = apply_color_aug(crop_img)
                img_f = crop_img.astype(np.float32) * random.uniform(0.80, 1.20) + random.uniform(-20.0, 20.0)
                if random.random() < 0.35:
                    img_f = img_f + np.random.normal(0.0, 4.0, size=img_f.shape).astype(np.float32)
                crop_img = np.clip(img_f, 0.0, 255.0).astype(np.uint8)
            rgb = (cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 - 0.5) / 0.5
            inp = np.concatenate([rgb, mask_f[..., None]], axis=2).transpose(2, 0, 1)
        else:
            raise ValueError(f"Unknown input_mode: {self.input_mode}")

        return {
            "x": torch.from_numpy(inp.copy()),
            "uv": torch.tensor([u, v], dtype=torch.float32),
            "crop": torch.tensor([float(cx1), float(cy1), float(side)], dtype=torch.float32),
            "gt_xy": torch.tensor([s["gt_x"], s["gt_y"]], dtype=torch.float32),
            "H": torch.tensor(s["H"], dtype=torch.float32),
            "idx": idx,
        }


def make_norm(out_c: int, norm_type: str):
    if norm_type == "gn":
        g = 8 if out_c % 8 == 0 else (4 if out_c % 4 == 0 else 1)
        return nn.GroupNorm(g, out_c)
    return nn.BatchNorm2d(out_c)


def conv_block(in_c: int, out_c: int, norm_type: str):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
        make_norm(out_c, norm_type),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
        make_norm(out_c, norm_type),
        nn.ReLU(inplace=True),
    )


class FootHeatmapCNN(nn.Module):
    """U-Net-lite -> H/2 x W/2 heatmap + Spatial Soft-Argmax (0% pretrained)."""
    def __init__(self, in_channels: int = 2, base_c: int = 16, norm_type: str = "gn"):
        super().__init__()
        c1, c2, c3, c4 = base_c, base_c * 2, base_c * 4, base_c * 6
        self.enc1 = conv_block(in_channels, c1, norm_type)
        self.enc2 = conv_block(c1, c2, norm_type)
        self.enc3 = conv_block(c2, c3, norm_type)
        self.bot = conv_block(c3, c4, norm_type)
        self.pool = nn.MaxPool2d(2)

        self.dec3 = nn.Sequential(
            nn.Conv2d(c4 + c3, c3, 3, padding=1, bias=False),
            make_norm(c3, norm_type),
            nn.ReLU(inplace=True),
            nn.Dropout2d(0.10),
            nn.Conv2d(c3, c2, 3, padding=1, bias=False),
            make_norm(c2, norm_type),
            nn.ReLU(inplace=True),
        )
        self.dec2 = nn.Sequential(
            nn.Conv2d(c2 + c2, c2, 3, padding=1, bias=False),
            make_norm(c2, norm_type),
            nn.ReLU(inplace=True),
            nn.Conv2d(c2, c1, 3, padding=1, bias=False),
            make_norm(c1, norm_type),
            nn.ReLU(inplace=True),
            nn.Conv2d(c1, 1, 1),
        )

    def forward(self, x, return_probs: bool = False):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b = self.bot(self.pool(e3))

        u3 = F.interpolate(b, size=e3.shape[2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, e3], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[2:], mode="bilinear", align_corners=False)
        logits = self.dec2(torch.cat([u2, e2], dim=1)).squeeze(1)

        B, hh, hw = logits.shape
        probs = torch.softmax(logits.view(B, -1), dim=1).view(B, hh, hw)
        xs = (torch.arange(hw, device=logits.device, dtype=logits.dtype) + 0.5) / hw
        ys = (torch.arange(hh, device=logits.device, dtype=logits.dtype) + 0.5) / hh
        u = (probs.sum(dim=1) * xs).sum(dim=1)
        v = (probs.sum(dim=2) * ys).sum(dim=1)
        uv = torch.stack([u, v], dim=1)
        if return_probs:
            return uv, logits, probs
        return uv, logits


def compute_loss(uv_pred, logits, uv_gt, sigma_cells: float = 2.0):
    in_crop = ((uv_gt >= 0.0) & (uv_gt <= 1.0)).all(dim=1)
    if in_crop.any():
        uv_p, uv_t, lg = uv_pred[in_crop], uv_gt[in_crop], logits[in_crop]
        coord_loss = F.smooth_l1_loss(uv_p, uv_t, beta=0.02)

        B, hh, hw = lg.shape
        xs = (torch.arange(hw, device=lg.device, dtype=lg.dtype) + 0.5) / hw
        ys = (torch.arange(hh, device=lg.device, dtype=lg.dtype) + 0.5) / hh
        gx, gy = xs.view(1, 1, hw), ys.view(1, hh, 1)
        tu, tv = uv_t[:, 0].view(B, 1, 1), uv_t[:, 1].view(B, 1, 1)
        sigma = sigma_cells / hw
        target = torch.exp(-((gx - tu) ** 2 + (gy - tv) ** 2) / (2.0 * sigma * sigma))
        target = target / target.sum(dim=(1, 2), keepdim=True).clamp_min(1e-8)

        log_probs = F.log_softmax(lg.view(B, -1), dim=1).view(B, hh, hw)
        kl_loss = (target * (torch.log(target.clamp_min(1e-8)) - log_probs)).sum(dim=(1, 2)).mean()
        return 10.0 * coord_loss + 0.5 * kl_loss
    return 10.0 * F.smooth_l1_loss(uv_pred, uv_gt, beta=0.02)


def compute_metrics(preds: np.ndarray, gts: np.ndarray, heights: np.ndarray):
    errs = np.hypot(preds[:, 0] - gts[:, 0], preds[:, 1] - gts[:, 1])
    pct_h = errs / heights * 100.0
    return {
        "n": int(len(errs)),
        "mean_px": float(np.mean(errs)),
        "median_px": float(np.median(errs)),
        "median_pct_h": float(np.median(pct_h)),
        "p90_px": float(np.percentile(errs, 90)),
        "at20": float(np.mean(errs <= 20.0) * 100.0),
        "at35": float(np.mean(errs <= 35.0) * 100.0),
        "at50": float(np.mean(errs <= 50.0) * 100.0),
        "max_px": float(np.max(errs)),
    }


def eval_heuristic(samples):
    preds = np.array([[s["heur_x"], s["heur_y"]] for s in samples], dtype=np.float32)
    gts = np.array([[s["gt_x"], s["gt_y"]] for s in samples], dtype=np.float32)
    hs = np.array([s["H"] for s in samples], dtype=np.float32)
    return compute_metrics(preds, gts, hs)


def fmt_row(tag: str, m: dict) -> str:
    return (
        f"{tag:26s} | n={m['n']:3d} | Mean={m['mean_px']:5.1f}px | "
        f"Med={m['median_px']:4.1f}px ({m['median_pct_h']:.2f}%H) | "
        f"P90={m['p90_px']:5.1f} | @20={m['at20']:5.1f}% | @35={m['at35']:5.1f}% | @50={m['at50']:5.1f}%"
    )


@torch.no_grad()
def evaluate_model(model, loader, device, use_tta: bool = False):
    model.eval()
    preds_all, gts_all, hs_all, probs_all = [], [], [], []
    loss_sum, count = 0.0, 0
    for batch in loader:
        x = batch["x"].to(device)
        uv_gt = batch["uv"].to(device)
        uv_pred, logits, probs = model(x, return_probs=True)
        loss = compute_loss(uv_pred, logits, uv_gt)
        loss_sum += float(loss.item()) * x.size(0)
        count += x.size(0)

        if use_tta:
            x_flip = torch.flip(x, dims=[3])
            uv_f, _, probs_f = model(x_flip, return_probs=True)
            uv_unflip = uv_f.clone()
            uv_unflip[:, 0] = 1.0 - uv_unflip[:, 0]
            uv_pred = 0.5 * (uv_pred + uv_unflip)
            probs = 0.5 * (probs + torch.flip(probs_f, dims=[2]))

        crop = batch["crop"].numpy()
        uv_np = uv_pred.cpu().numpy()
        px = crop[:, 0] + uv_np[:, 0] * crop[:, 2] - 0.5
        py = crop[:, 1] + uv_np[:, 1] * crop[:, 2] - 0.5
        preds_all.append(np.stack([px, py], axis=1))
        gts_all.append(batch["gt_xy"].numpy())
        hs_all.append(batch["H"].numpy())
        probs_all.append(probs.cpu().numpy())

    preds_all = np.concatenate(preds_all, axis=0)
    gts_all = np.concatenate(gts_all, axis=0)
    hs_all = np.concatenate(hs_all, axis=0)
    probs_all = np.concatenate(probs_all, axis=0)
    metrics = compute_metrics(preds_all, gts_all, hs_all)
    metrics["loss"] = loss_sum / max(1, count)
    return metrics, preds_all, gts_all, probs_all


def save_curves(history, base_val, out_path: Path, title_suffix: str):
    ep = history["epoch"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    axes[0].plot(ep, history["train_loss"], label="Train Loss (SmoothL1+KL)")
    if history["val_loss"]:
        axes[0].plot(ep, history["val_loss"], label="Val Loss (SmoothL1+KL)")
    axes[0].set_title(f"Train/Val Loss {title_suffix}")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    if history["val_mean"] and base_val is not None:
        axes[1].plot(ep, history["val_mean"], label="CNN Val Mean (px)")
        axes[1].plot(ep, history["val_med"], label="CNN Val Med (px)")
        axes[1].axhline(base_val["mean_px"], color="tab:blue", ls="--", alpha=0.65,
                        label=f"twofeet_lowy Mean ({base_val['mean_px']:.1f})")
        axes[1].axhline(base_val["median_px"], color="tab:orange", ls="--", alpha=0.65,
                        label=f"twofeet_lowy Med ({base_val['median_px']:.1f})")
        axes[1].set_title(f"Val Error vs Baseline {title_suffix}")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Error (px)")
        axes[1].grid(alpha=0.3)
        axes[1].legend(fontsize=8)
    else:
        axes[1].axis("off")

    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def save_vis(samples, preds, gts, probs, out_path: Path, img_size: int, title: str):
    errs = np.hypot(preds[:, 0] - gts[:, 0], preds[:, 1] - gts[:, 1])
    order = np.argsort(errs)
    mid = len(order) // 2
    pick = list(order[max(0, mid - 2) : mid + 2]) + list(order[-4:][::-1])
    pick = pick[:8]

    fig, axes = plt.subplots(2, 4, figsize=(13, 7.2))
    for ax, i in zip(axes.flat, pick):
        s = samples[i]
        crop_bgr, _, _ = crop_from_native_roi(s, s["cx1_0"], s["cy1_0"], s["side0"], img_size)
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        hm = cv2.resize(probs[i], (img_size, img_size), interpolation=cv2.INTER_LINEAR)
        hm = hm / max(1e-8, hm.max())
        cmap = plt.cm.inferno(hm)[..., :3]
        overlay = np.clip(rgb * 0.68 + cmap * 0.35, 0.0, 1.0)

        def to_crop(xy):
            ux = (xy[0] + 0.5 - s["cx1_0"]) / float(s["side0"])
            vy = (xy[1] + 0.5 - s["cy1_0"]) / float(s["side0"])
            return ux * img_size - 0.5, vy * img_size - 0.5

        gx, gy = to_crop((s["gt_x"], s["gt_y"]))
        hx, hy = to_crop((s["heur_x"], s["heur_y"]))
        cx, cy = to_crop(preds[i])
        he = np.hypot(s["heur_x"] - s["gt_x"], s["heur_y"] - s["gt_y"])

        ax.imshow(overlay)
        ax.scatter([gx], [gy], c="lime", s=45, label="GT")
        ax.scatter([hx], [hy], c="yellow", marker="^", s=40, label="lowy")
        ax.scatter([cx], [cy], c="cyan", marker="*", s=65, label="CNN")
        ax.set_title(f"{s['image'][:20]}\nCNN {errs[i]:.1f}px | lowy {he:.1f}px", fontsize=8)
        ax.axis("off")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.suptitle(title, y=0.985, fontsize=11, fontweight="bold")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.945), ncol=3, frameon=False, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_path, dpi=140)
    plt.close(fig)


def train_one_run(train_samples, val_samples, args, device, ckpt_path: Path, run_tag: str,
                  input_mode: str, norm_type: str, color_aug: bool):
    seed_everything(args.seed)
    in_ch = MODE_CHANNELS[input_mode]
    train_ds = FootCropDataset(train_samples, args.img_size, True, input_mode, color_aug)
    train_eval_ds = FootCropDataset(train_samples, args.img_size, False, input_mode, False)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              drop_last=(len(train_ds) >= args.batch_size), num_workers=0)
    train_eval_loader = DataLoader(train_eval_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    val_loader = None
    if val_samples is not None:
        val_ds = FootCropDataset(val_samples, args.img_size, False, input_mode, False)
        val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = FootHeatmapCNN(in_channels=in_ch, base_c=args.base_c, norm_type=norm_type).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)

    history = {"epoch": [], "train_loss": [], "val_loss": [], "val_mean": [], "val_med": []}
    best_val_loss = float("inf")
    best_epoch = args.epochs
    trained_videos = sorted(set(s["video_id"] for s in train_samples))

    def save_ckpt(epoch_num: int):
        torch.save({
            "state_dict": model.state_dict(),
            "arch": "FootHeatmapCNN",
            "input_mode": input_mode,
            "norm_type": norm_type,
            "color_aug": color_aug,
            "in_channels": in_ch,
            "base_c": args.base_c,
            "img_size": args.img_size,
            "pad_scale": args.pad_scale,
            "run_tag": run_tag,
            "epoch": epoch_num,
            "n_params": n_params,
            "trained_videos": trained_videos,
        }, ckpt_path)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, cnt = 0.0, 0
        for batch in train_loader:
            x = batch["x"].to(device)
            uv_gt = batch["uv"].to(device)
            optimizer.zero_grad()
            uv_pred, logits = model(x)
            loss = compute_loss(uv_pred, logits, uv_gt)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            loss_sum += float(loss.item()) * x.size(0)
            cnt += x.size(0)
        scheduler.step()

        tr_loss = loss_sum / max(1, cnt)
        history["epoch"].append(epoch)
        history["train_loss"].append(tr_loss)

        mark = ""
        if val_loader is not None:
            val_m, _, _, _ = evaluate_model(model, val_loader, device, False)
            history["val_loss"].append(val_m["loss"])
            history["val_mean"].append(val_m["mean_px"])
            history["val_med"].append(val_m["median_px"])
            if val_m["loss"] < best_val_loss:
                best_val_loss = val_m["loss"]
                best_epoch = epoch
                save_ckpt(epoch)
                mark = " *"
            if epoch == 1 or epoch == args.epochs or (epoch % 25 == 0):
                print(f"    [{run_tag}] Ep {epoch:2d}/{args.epochs} | tr={tr_loss:.3f} val={val_m['loss']:.3f} "
                      f"Mean={val_m['mean_px']:.1f} Med={val_m['median_px']:.1f} | {time.time()-t0:.0f}s{mark}")
        else:
            if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
                print(f"    [{run_tag}] Ep {epoch:2d}/{args.epochs} | tr={tr_loss:.3f} | {time.time()-t0:.0f}s")

    if val_loader is None:
        save_ckpt(args.epochs)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["state_dict"])
    tr_m, _, _, _ = evaluate_model(model, train_eval_loader, device, False)
    va_pack = None
    if val_loader is not None:
        va_m, va_preds, va_gts, va_probs = evaluate_model(model, val_loader, device, False)
        va_m_tta, va_preds_tta, _, va_probs_tta = evaluate_model(model, val_loader, device, True)
        va_pack = (va_m, va_m_tta, va_preds, va_preds_tta, va_gts, va_probs, va_probs_tta)
    return history, best_epoch, n_params, tr_m, va_pack


def run_logo_for_config(all_s, args, device, out_dir: Path, tag: str,
                        input_mode: str, norm_type: str, color_aug: bool):
    vids = sorted(set(s["video_id"] for s in all_s))
    print(f"\n>>> CONFIG [{tag}] mode={input_mode} norm={norm_type} color_aug={color_aug}")
    oof_samples, oof_preds, oof_preds_tta, oof_gts, oof_hs = [], [], [], [], []
    folds = {}
    tmp_ckpt = out_dir / "_tmp_logo_fold.pt"
    n_params = 0
    for vid in vids:
        tr_s = [s for s in all_s if s["video_id"] != vid]
        va_s = [s for s in all_s if s["video_id"] == vid]
        _, best_ep, n_params, _, va_pack = train_one_run(
            tr_s, va_s, args, device, tmp_ckpt, f"{tag}:{vid}", input_mode, norm_type, color_aug
        )
        va_m, va_m_tta, va_preds, va_preds_tta, va_gts, _, va_probs_tta = va_pack
        base_va = eval_heuristic(va_s)
        folds[vid] = {"best_epoch": best_ep, "twofeet_lowy": base_va, "cnn": va_m, "cnn_tta": va_m_tta}
        print(f"  -> {vid:16s} | lowy Med={base_va['median_px']:4.1f} Mean={base_va['mean_px']:5.1f} | "
              f"CNN Med={va_m['median_px']:4.1f} Mean={va_m['mean_px']:5.1f} | "
              f"TTA Med={va_m_tta['median_px']:4.1f} Mean={va_m_tta['mean_px']:5.1f} (ep{best_ep})")
        if vid == "match4_friend":
            save_vis(va_s, va_preds_tta, va_gts, va_probs_tta,
                     out_dir / f"vis_match4_{tag}.jpg", args.img_size,
                     f"LOGO match4_friend (Red Court) - {tag} + TTA")
        oof_samples.extend(va_s)
        oof_preds.append(va_preds)
        oof_preds_tta.append(va_preds_tta)
        oof_gts.append(va_gts)
        oof_hs.append(np.array([s["H"] for s in va_s], dtype=np.float32))
    if tmp_ckpt.exists():
        tmp_ckpt.unlink()

    oof_preds = np.concatenate(oof_preds, axis=0)
    oof_preds_tta = np.concatenate(oof_preds_tta, axis=0)
    oof_gts = np.concatenate(oof_gts, axis=0)
    oof_hs = np.concatenate(oof_hs, axis=0)
    base_oof = eval_heuristic(oof_samples)
    cnn_oof = compute_metrics(oof_preds, oof_gts, oof_hs)
    tta_oof = compute_metrics(oof_preds_tta, oof_gts, oof_hs)
    print(fmt_row(f"  OOF {tag}", cnn_oof))
    print(fmt_row(f"  OOF {tag}+TTA", tta_oof))
    return {"tag": tag, "input_mode": input_mode, "norm_type": norm_type, "color_aug": color_aug,
            "n_params": n_params, "oof_cnn": cnn_oof, "oof_tta": tta_oof, "oof_lowy": base_oof, "folds": folds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["ablation_logo", "logo", "random", "all"], default="ablation_logo")
    ap.add_argument("--input-mode", choices=list(MODE_CHANNELS.keys()), default="diff_mask")
    ap.add_argument("--norm", choices=["gn", "bn"], default="gn")
    ap.add_argument("--color-aug", action="store_true")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--img-size", type=int, default=96)
    ap.add_argument("--pad-scale", type=float, default=1.50)
    ap.add_argument("--base-c", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    assert args.img_size % 8 == 0, "--img-size phai chia het cho 8"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset_dir = ROOT / "data" / "dataset_v1"
    bg_dir = dataset_dir / "bg_temp"
    merged_dir = dataset_dir / "merged"
    out_dir = ROOT / "models"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== FootHeatmapCNN (0% pretrained) | split={args.split} | device={device} | img={args.img_size} | ep={args.epochs} ===")
    t0 = time.time()

    if args.split == "ablation_logo":
        rows = read_csv_rows(merged_dir / "merged_all.csv")
        all_s, miss = extract_samples_from_rows(rows, bg_dir, args.pad_scale, "merged_all.csv")
        print(f"Xong trich xuat ROI (RGB + diff + mask) trong {time.time() - t0:.1f}s")
        configs = [
            ("mask_gn", "mask", "gn", False),
            ("diff_mask_gn", "diff_mask", "gn", False),
            ("rgb_mask_gn_hue", "rgb_mask", "gn", True),
        ]
        results = [run_logo_for_config(all_s, args, device, out_dir, *c) for c in configs]
        base_oof = eval_heuristic(all_s)

        print("\n==================== TONG KET ABLATION LOGO (4 SAN LA) ====================")
        print(fmt_row("twofeet_lowy (baseline)", base_oof))
        for r in results:
            m4 = r["folds"]["match4_friend"]["cnn_tta"]
            print(fmt_row(r["tag"] + "+TTA", r["oof_tta"]) + f" | m4 Med={m4['median_px']:.1f}/Mean={m4['mean_px']:.1f}")
        print("===========================================================================")
        (out_dir / "report_ablation_logo.json").write_text(
            json.dumps({"baseline_oof": base_oof, "missed_blobs": len(miss), "configs": results}, indent=2),
            encoding="utf-8",
        )
        print("Da luu: models/report_ablation_logo.json va models/vis_match4_*.jpg")

    elif args.split == "logo":
        rows = read_csv_rows(merged_dir / "merged_all.csv")
        all_s, miss = extract_samples_from_rows(rows, bg_dir, args.pad_scale, "merged_all.csv")
        tag = f"{args.input_mode}_{args.norm}" + ("_hue" if args.color_aug and args.input_mode == "rgb_mask" else "")
        res = run_logo_for_config(all_s, args, device, out_dir, tag, args.input_mode, args.norm, args.color_aug)
        (out_dir / f"report_logo_{tag}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Da luu: models/report_logo_{tag}.json")

    elif args.split == "random":
        tr_s, _ = extract_samples_from_rows(read_csv_rows(merged_dir / "train.csv"), bg_dir, args.pad_scale, "train.csv")
        va_s, _ = extract_samples_from_rows(read_csv_rows(merged_dir / "val.csv"), bg_dir, args.pad_scale, "val.csv")
        tag = f"{args.input_mode}_{args.norm}" + ("_hue" if args.color_aug and args.input_mode == "rgb_mask" else "")
        ckpt_path = out_dir / f"foot_cnn_random_{tag}.pt"
        hist, best_ep, n_params, tr_m, va_pack = train_one_run(
            tr_s, va_s, args, device, ckpt_path, f"rand_{tag}", args.input_mode, args.norm, args.color_aug
        )
        va_m, va_m_tta, _, _, va_gts, _, va_probs_tta = va_pack
        base_va = eval_heuristic(va_s)
        print(fmt_row("VAL twofeet_lowy", base_va))
        print(fmt_row(f"VAL {tag}", va_m))
        print(fmt_row(f"VAL {tag}+TTA", va_m_tta))
        save_curves(hist, base_va, out_dir / f"curves_random_{tag}.png", f"({tag})")
        save_vis(va_s, va_pack[3], va_gts, va_probs_tta, out_dir / f"vis_random_{tag}.jpg", args.img_size, f"Random Val - {tag} + TTA")

    elif args.split == "all":
        all_s, miss = extract_samples_from_rows(read_csv_rows(merged_dir / "merged_all.csv"), bg_dir, args.pad_scale, "merged_all.csv")
        ckpt_path = out_dir / "foot_cnn_best.pt"
        tag = f"{args.input_mode}_{args.norm}" + ("_hue" if args.color_aug and args.input_mode == "rgb_mask" else "")
        hist, ep, n_params, tr_m, _ = train_one_run(
            all_s, None, args, device, ckpt_path, f"final_{tag}", args.input_mode, args.norm, args.color_aug
        )
        base_all = eval_heuristic(all_s)
        print("\n================ FINAL MODEL (ALL 657 DEV LABELS) ================")
        print(fmt_row("DEV twofeet_lowy", base_all))
        print(fmt_row(f"DEV {tag} (train)", tr_m))
        print("==================================================================")
        save_curves(hist, None, out_dir / "curves_final_all.png", f"(final {tag}, 657 dev labels)")
        (out_dir / "report_final_all.json").write_text(json.dumps({
            "tag": tag, "input_mode": args.input_mode, "norm_type": args.norm,
            "color_aug": args.color_aug, "epochs": ep, "n_params": n_params,
            "missed_blobs": len(miss), "dev_lowy": base_all, "dev_cnn_train": tr_m,
            "ckpt_mb": round(ckpt_path.stat().st_size / 1e6, 3),
        }, indent=2), encoding="utf-8")
        print(f"Da luu model deploy: {ckpt_path} ({ckpt_path.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
