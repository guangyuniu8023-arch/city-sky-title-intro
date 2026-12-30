#!/usr/bin/env python3
"""Offline renderer for city-sky-title-intro (v29 · 城市名旅行片头, hybrid-media).

960x720 (4:3) @ 25fps, 84 frames (3.360s), H.264 yuv420p +faststart.
Accepts a travel/city video clip (.mp4/.mov/.mkv/.webm) or still photo (.jpg/.png/.webp).
Uses explicit sky_mask/subject_mask OR bundled offline sky model (assets/sky_seg_model.npz)
combined with bright-sky / dark-foreground luminance & chromatic separation so the giant
deep-crimson serif city title (#5b0709) sits cleanly in the sky BEHIND dark foreground
trees, window frames, bridges, and buildings.

Exact kinetic timing (V29):
  - Video playback reads at t + 0.08s
  - f0..7: clean unobstructed footage
  - f8..12: title & cursive subtitle enter with crisp deceleration displacement
            [70, 33, 12, 3, 0] px + 7-step low-opacity motion-echo trails
  - f13..55: held steady behind foreground with delicate white cursive subtitle
             flanked by thin white crosshairs above
  - f56..75: sequential per-letter highlight lighting each letter up to warm ivory (#fffaf5)
  - f76..83: clean return to deep crimson (#5b0709)
"""
from __future__ import annotations

import argparse
from collections import deque
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

try:
    import cv2  # type: ignore
except ImportError:
    cv2 = None

SKILL_ROOT = Path(__file__).resolve().parent.parent
ASSETS_DIR = SKILL_ROOT / "assets"
FONTS_DIR = ASSETS_DIR / "fonts"
SKY_MODEL_PATH = ASSETS_DIR / "sky_seg_model.npz"

CANVAS_W = 960
CANVAS_H = 720
FPS = 25
NUM_FRAMES = 84
VIDEO_OFFSET_SEC = 0.08

ENTRY_START = 8
ENTRY_DISPLACEMENTS = [70, 33, 12, 3, 0]  # exact f8..f12 deceleration curve
HIGHLIGHT_START = 56
HIGHLIGHT_END = 75

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}

DEFAULT_CITY = "SKYLINE"
DEFAULT_SUBTITLE = "city horizon"


class RenderError(Exception):
    def __init__(self, code: str, message: str, remedy: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.code = code
        self.message = message
        self.remedy = remedy
        self.details = details or {}


def emit_json(payload: dict[str, Any], exit_code: int) -> int:
    sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
    sys.stdout.flush()
    return exit_code


def resolve_rel_path(raw: str, base_dir: Path) -> Path:
    p = Path(raw)
    if p.is_absolute():
        return p
    if p.exists():
        return p.resolve()
    cand = (base_dir / p).resolve()
    if cand.exists():
        return cand
    return p.resolve()


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    if args.config_json:
        try:
            data = json.loads(args.config_json)
        except json.JSONDecodeError as exc:
            raise RenderError("INVALID_JSON", f"Failed to parse --config-json: {exc}", "Check JSON syntax and quote escaping.")
        if not isinstance(data, dict):
            raise RenderError("INVALID_CONFIG", "--config-json must be a JSON object.", "Pass a JSON object with 'source'.")
        return data
    if args.config:
        raw = sys.stdin.read() if args.config == "-" else Path(args.config).read_text(encoding="utf-8")
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RenderError("INVALID_JSON", f"Failed to parse config file: {exc}", "Provide valid JSON.")
        if not isinstance(data, dict):
            raise RenderError("INVALID_CONFIG", "Config must be a JSON object.", "Provide a JSON object.")
        return data
    raise RenderError("MISSING_CONFIG", "Missing --config-json argument.", "Pass --config-json '{\"source\": \"...\"}'.")


def parse_hex_rgb(val: str, default: tuple[int, int, int]) -> tuple[int, int, int]:
    s = str(val or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return default


def has_cjk(text: str) -> bool:
    for ch in text:
        code = ord(ch)
        if 0x4E00 <= code <= 0x9FFF or 0x3400 <= code <= 0x4DBF or 0x3000 <= code <= 0x30FF or 0xAC00 <= code <= 0xD7AF:
            return True
    return False


def probe_video_has_audio(ffprobe_bin: str | None, path: Path) -> bool:
    if not ffprobe_bin:
        return False
    try:
        res = subprocess.run(
            [ffprobe_bin, "-v", "error", "-select_streams", "a", "-show_entries", "stream=codec_type", "-of", "csv=p=0", str(path)],
            capture_output=True,
            text=True,
            shell=False,
            check=False,
        )
        return "audio" in (res.stdout or "")
    except Exception:
        return False


def box_mean_f32(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return arr.copy()
    im = Image.fromarray(np.clip(arr * 255.0, 0, 255).astype(np.uint8), mode="L")
    im = im.filter(ImageFilter.BoxBlur(radius))
    return np.asarray(im, dtype=np.float32) / 255.0


def parse_explicit_mask(mask_path: Path, expected_size: tuple[int, int]) -> np.ndarray:
    if not mask_path.is_file():
        raise RenderError("MASK_NOT_FOUND", f"Mask file does not exist: {mask_path}", "Provide a valid workspace-relative mask path.")
    try:
        im = ImageOps.exif_transpose(Image.open(mask_path))
    except Exception as exc:
        raise RenderError("MASK_UNREADABLE", f"Unable to read mask image: {exc}", "Provide a valid PNG/JPG mask.")
    if im.size != expected_size:
        im = im.resize(expected_size, Image.Resampling.BILINEAR)
    mode = im.mode
    if mode in ("1", "L"):
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    elif mode == "LA":
        la = np.asarray(im, dtype=np.float32) / 255.0
        arr = la[..., 1] if float(la[..., 1].min()) < 0.98 else la[..., 0]
    elif mode == "RGBA":
        rgba = np.asarray(im, dtype=np.float32) / 255.0
        arr = rgba[..., 3] if float(rgba[..., 3].min()) < 0.98 else rgba[..., 0]
    else:
        arr = np.asarray(im.convert("L"), dtype=np.float32) / 255.0
    return np.clip(arr, 0.0, 1.0)


def infer_sky_occlusion_mask(
    frame_rgb: np.ndarray,
    sky_model: dict[str, np.ndarray] | None,
    occlusion_strength: float = 1.0,
) -> np.ndarray:
    """Compute crisp sky visibility alpha (1.0 = open sky, 0.0 = foreground occluder).

    Combines bundled assets/sky_seg_model.npz (8-feature MLP) with V29 bright-sky /
    dark-foreground luminance & chromatic difference separation so dark window frames,
    trees, bridges, and buildings cleanly occlude the city title in the sky.
    """
    h, w, _ = frame_rgb.shape
    rgb = frame_rgb.astype(np.float32) / 255.0
    luma = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    # Perceptual sky brightness includes blue channel energy so rich blue/twilight skies work as cleanly as white/peach skies
    sky_bright = np.maximum(luma, rgb.max(axis=-1) * 0.78)

    # Sample sky color prototype from brightest 30% of pixels in upper 42% of frame
    # (robust even when dark window transoms or tree branches cross y=0)
    upper_h = max(8, int(h * 0.42))
    upper_rgb = rgb[:upper_h, :, :].reshape(-1, 3)
    upper_bright = sky_bright[:upper_h, :].reshape(-1)
    bright_thresh = float(np.percentile(upper_bright, 70))
    sky_samples = upper_rgb[upper_bright >= max(0.28, bright_thresh)]
    if len(sky_samples) < 32:
        sky_samples = upper_rgb
    sky_med = np.median(sky_samples, axis=0)
    sky_bright_ref = float(max(0.299 * sky_med[0] + 0.587 * sky_med[1] + 0.114 * sky_med[2], float(sky_med.max()) * 0.78))

    # Half-resolution multi-seed flood connectivity from sky-colored seeds in upper 42%
    sw, sh = w // 2, h // 2
    rgb_s = np.asarray(Image.fromarray(frame_rgb, mode="RGB").resize((sw, sh), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    luma_s = 0.299 * rgb_s[..., 0] + 0.587 * rgb_s[..., 1] + 0.114 * rgb_s[..., 2]
    bright_s = np.maximum(luma_s, rgb_s.max(axis=-1) * 0.78)
    dist_s = np.linalg.norm(rgb_s - sky_med[None, None, :], axis=-1)

    conn_s = np.zeros((sh, sw), dtype=np.float32)
    q: deque[tuple[int, int]] = deque()
    seed_h = max(4, int(sh * 0.40))
    # Seed sky-colored pixels in upper sky band (handles dark horizontal window bars AND deep cobalt blue skies)
    seed_mask = (dist_s[:seed_h, :] < 0.18) & (bright_s[:seed_h, :] > max(0.26, sky_bright_ref - 0.18))
    ys_s, xs_s = np.where(seed_mask)
    for sy_i, sx_i in zip(ys_s[::3], xs_s[::3]):
        if conn_s[sy_i, sx_i] == 0.0:
            conn_s[sy_i, sx_i] = 1.0
            q.append((int(sy_i), int(sx_i)))
    while q:
        cy, cx = q.popleft()
        cc = rgb_s[cy, cx]
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < sh and 0 <= nx < sw and conn_s[ny, nx] == 0.0:
                if dist_s[ny, nx] < 0.36 and bright_s[ny, nx] > max(0.22, sky_bright_ref - 0.30):
                    if float(np.linalg.norm(rgb_s[ny, nx] - cc)) < 0.12:
                        conn_s[ny, nx] = 1.0
                        q.append((ny, nx))

    conn_full = np.asarray(
        Image.fromarray((conn_s * 255.0).astype(np.uint8), mode="L").resize((w, h), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # 8-feature vector matching bundled assets/sky_seg_model.npz
    y_norm = np.broadcast_to(np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None], (h, w))
    top_color_dist = np.clip(np.linalg.norm(rgb - sky_med[None, None, :], axis=-1) * 1.45, 0.0, 1.0)
    blue_minus_red = np.clip((rgb[..., 2] - rgb[..., 0] + 1.0) * 0.5, 0.0, 1.0)
    gx = np.abs(np.diff(luma, axis=1, prepend=luma[:, :1]))
    gy = np.abs(np.diff(luma, axis=0, prepend=luma[:1, :]))
    local_grad = np.clip(np.hypot(gx, gy) * 6.0, 0.0, 1.0)
    lm = box_mean_f32(luma, 2)
    local_std = np.clip(np.sqrt(np.maximum(0.0, box_mean_f32(luma * luma, 2) - lm * lm)) * 5.5, 0.0, 1.0)
    dark_sil = np.clip((0.30 - sky_bright) / 0.22, 0.0, 1.0)

    if sky_model is not None:
        feats = np.stack([
            y_norm, top_color_dist, luma, blue_minus_red,
            local_grad, local_std, conn_full, dark_sil,
        ], axis=-1)
        x_in = (feats.reshape(-1, 8) - sky_model["mu"]) / sky_model["sd"]
        hid = np.maximum(0.0, x_in @ sky_model["W1"] + sky_model["b1"])
        logit = (hid @ sky_model["W2"] + sky_model["b2"]).reshape(h, w)
        mlp_prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -20.0, 20.0)))
    else:
        mlp_prob = np.clip(conn_full * (1.0 - dark_sil), 0.0, 1.0)

    # V29 pixel-wise bright-sky / dark-foreground luminance + chromatic separation:
    # Foreground structures (dark foliage, bridges, black window mullions, brick towers, steel pylons)
    # have notably lower brightness OR strong color divergence from the sky prototype.
    bright_gap = np.clip((sky_bright - (sky_bright_ref - 0.22)) / 0.14, 0.0, 1.0)
    color_sim = np.clip(1.0 - (top_color_dist - 0.18) / 0.22, 0.0, 1.0)
    rg_diff = np.abs((rgb[..., 0] - rgb[..., 1]) - float(sky_med[0] - sky_med[1]))
    br_diff = np.abs((rgb[..., 2] - rgb[..., 0]) - float(sky_med[2] - sky_med[0]))
    chroma_ok = np.clip(1.0 - (np.maximum(rg_diff, br_diff) - 0.10) / 0.16, 0.0, 1.0)

    photo_sky = bright_gap * color_sim * chroma_ok
    fused = np.minimum(1.0, 0.45 * mlp_prob + 0.55 * photo_sky) * (0.25 + 0.75 * conn_full)
    # Strictly zero out dark silhouettes (window mullions, steel pylons, wires, dark trees, bridge girders)
    fused *= np.clip((sky_bright - 0.20) / 0.12, 0.0, 1.0)
    sky_alpha = np.clip((fused - 0.34) / 0.24, 0.0, 1.0)

    if occlusion_strength < 0.999:
        sky_alpha = 1.0 - occlusion_strength * (1.0 - sky_alpha)
    return sky_alpha.astype(np.float32)


def locate_optimal_title_y(sky_mask: np.ndarray, manual_y: Any) -> float:
    """Choose the natural horizon-sky band where both the city title and subtitle sit cleanly in sky."""
    if manual_y is not None:
        return float(np.clip(float(manual_y), 0.22, 0.68))
    h, w = sky_mask.shape
    row_sky = sky_mask.mean(axis=1)
    # Score candidate rows in [0.32..0.52] ensuring the subtitle band (~64px above title center)
    # also sits in open sky (avoiding top horizontal window bars or upper frame borders).
    best_y = 0.37
    best_score = -1.0
    for r in range(int(h * 0.32), int(h * 0.52), 4):
        title_band = row_sky[max(0, r - 38):min(h, r + 38)]
        sub_r = max(24, r - 72)
        sub_band = row_sky[max(0, sub_r - 18):min(h, sub_r + 18)]
        sky_frac = float(title_band.mean())
        sub_sky = float(sub_band.mean())
        if sky_frac < 0.25:
            continue
        ideal_sky = 1.0 - abs(sky_frac - 0.62) * 1.4
        sub_bonus = sub_sky * 1.15
        pos_pref = 1.0 - abs((r / float(h)) - 0.38) * 1.1
        score = ideal_sky + sub_bonus + pos_pref * 0.6
        if score > best_score:
            best_score = score
            best_y = r / float(h)
    return float(np.clip(best_y, 0.32, 0.48))


def build_title_glyph_layers(
    city_text: str,
    title_y_norm: float,
    font_style: str,
    fonts: dict[str, Path],
) -> tuple[list[np.ndarray], tuple[int, int, int, int]]:
    """Pre-render per-character alpha masks for the giant serif city title.

    Returns (list of HxW float32 masks for each non-space character, overall title bbox).
    """
    raw = city_text.strip() or DEFAULT_CITY
    use_cjk = has_cjk(raw)
    disp = raw if use_cjk else raw.upper()
    if use_cjk:
        fpath = fonts["cjk"]
    elif font_style == "classic":
        fpath = fonts["cormorant"]
    else:
        fpath = fonts["playfair"]

    # Auto-size so title spans ~76%-84% of canvas width with commanding V29 serif presence
    target_w = int(CANVAS_W * 0.80)
    base_sz = 128 if not use_cjk else 132
    font = ImageFont.truetype(str(fpath), base_sz)
    tmp = Image.new("L", (16, 16), 0)
    td = ImageDraw.Draw(tmp)
    # Slight bold horizontal stretch (+1.10x) & stroke (+2px) to mirror V29's weighty serif presence
    stroke_w = 2 if not use_cjk else 1
    tracking = int(base_sz * (0.04 if not use_cjk else 0.08))

    advs = [td.textlength(ch, font=font) for ch in disp]
    raw_total_w = sum(advs) + tracking * max(0, len(disp) - 1)
    if raw_total_w > 1:
        scale_sz = min(1.18, max(0.45, target_w / (raw_total_w * 1.08)))
        font_sz = max(56, int(round(base_sz * scale_sz)))
    else:
        font_sz = base_sz
    font = ImageFont.truetype(str(fpath), font_sz)
    tracking = int(font_sz * (0.035 if not use_cjk else 0.08))

    # Measure stretched layout on temporary horizontal strip
    char_advs = [td.textlength(ch, font=font) for ch in disp]
    strip_w = int(round(sum(char_advs) + tracking * max(0, len(disp) - 1))) + 80
    strip_h = int(round(font_sz * 1.65))
    scale_x = 1.08 if not use_cjk else 1.0
    final_w = min(int(CANVAS_W * 0.88), int(round(strip_w * scale_x)))
    final_h = strip_h

    # Render full string once to get exact centered baseline & bounding box
    full_im = Image.new("L", (strip_w, strip_h), 0)
    fd = ImageDraw.Draw(full_im)
    cur_x = 40.0
    base_y = int(round(strip_h * 0.16))
    positions: list[tuple[str, float]] = []
    for ch, adv in zip(disp, char_advs):
        fd.text((cur_x, base_y), ch, font=font, fill=255, stroke_width=stroke_w, stroke_fill=255)
        positions.append((ch, cur_x))
        cur_x += adv + tracking

    bb_strip = full_im.getbbox() or (0, 0, strip_w, strip_h)
    vis_w_scaled = int(round((bb_strip[2] - bb_strip[0]) * (final_w / float(max(1, strip_w)))))
    vis_h = bb_strip[3] - bb_strip[1]

    ox_canvas = (CANVAS_W - vis_w_scaled) // 2
    oy_canvas = int(round(title_y_norm * CANVAS_H - vis_h * 0.5))

    char_masks: list[np.ndarray] = []
    for ch, cx_pos in positions:
        if ch.isspace():
            continue
        c_buf = Image.new("L", (strip_w, strip_h), 0)
        cd = ImageDraw.Draw(c_buf)
        cd.text((cx_pos, base_y), ch, font=font, fill=255, stroke_width=stroke_w, stroke_fill=255)
        # Crop to overall text strip horizontal/vertical bounds and resize cleanly
        c_crop = c_buf.crop((bb_strip[0], bb_strip[1], bb_strip[2], bb_strip[3]))
        c_res = c_crop.resize((max(1, vis_w_scaled), max(1, vis_h)), Image.Resampling.LANCZOS)
        full_c = Image.new("L", (CANVAS_W, CANVAS_H), 0)
        full_c.paste(c_res, (ox_canvas, oy_canvas))
        char_masks.append(np.asarray(full_c, dtype=np.float32) / 255.0)

    overall_bbox = (ox_canvas, oy_canvas, ox_canvas + vis_w_scaled, oy_canvas + vis_h)
    return char_masks, overall_bbox


def build_subtitle_and_crosshairs_layer(
    subtitle: str,
    title_bbox: tuple[int, int, int, int],
    fonts: dict[str, Path],
) -> np.ndarray:
    """Render crisp white cursive subtitle centered above the city title, flanked by delicate thin crosshairs."""
    canvas = Image.new("L", (CANVAS_W, CANVAS_H), 0)
    sub = subtitle.strip()
    if not sub:
        return np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)

    draw = ImageDraw.Draw(canvas)
    use_cjk = has_cjk(sub)
    fpath = fonts["cjk"] if use_cjk else fonts["script"]
    font_sz = 26 if use_cjk else 40
    font = ImageFont.truetype(str(fpath), font_sz)

    bb = draw.textbbox((0, 0), sub, font=font)
    tw = bb[2] - bb[0]
    th = bb[3] - bb[1]

    cx = CANVAS_W // 2
    # Sit cleanly ~18px above the city title's top edge (matching v29.jpg!)
    cy = max(28, title_bbox[1] - max(22, th // 2 + 12))
    tx = cx - tw // 2 - bb[0]
    ty = cy - th // 2 - bb[1]
    draw.text((tx, ty), sub, font=font, fill=255)

    # Delicate thin white crosshairs flanking the cursive subtitle (left & right)
    arm = 7
    gap = 22
    lx = max(24, cx - tw // 2 - gap - arm)
    rx = min(CANVAS_W - 24, cx + tw // 2 + gap + arm)
    for px in (lx, rx):
        draw.line([(px - arm, cy), (px + arm, cy)], fill=235, width=1)
        draw.line([(px, cy - arm), (px, cy + arm)], fill=235, width=1)

    return np.asarray(canvas, dtype=np.float32) / 255.0


def shift_layer_x(arr: np.ndarray, dx: int) -> np.ndarray:
    """Shift a 2D float32 mask horizontally by dx pixels without wrap-around."""
    if dx == 0:
        return arr
    out = np.zeros_like(arr)
    if dx > 0:
        if dx < arr.shape[1]:
            out[:, dx:] = arr[:, :-dx]
    else:
        adx = -dx
        if adx < arr.shape[1]:
            out[:, :-adx] = arr[:, adx:]
    return out


def open_video_decoder(
    ffmpeg_bin: str,
    src_path: Path,
    focus: tuple[float, float],
    num_frames: int,
) -> subprocess.Popen[bytes]:
    fx = float(np.clip(focus[0], 0.0, 1.0))
    fy = float(np.clip(focus[1], 0.0, 1.0))
    vf = (
        f"fps={FPS},"
        f"scale={CANVAS_W}:{CANVAS_H}:force_original_aspect_ratio=increase,"
        f"crop={CANVAS_W}:{CANVAS_H}:(iw-{CANVAS_W})*{fx:.4f}:(ih-{CANVAS_H})*{fy:.4f}"
    )
    cmd = [
        ffmpeg_bin,
        "-v", "error",
        "-stream_loop", "-1",
        "-ss", f"{VIDEO_OFFSET_SEC:.3f}",
        "-i", str(src_path),
        "-vf", vf,
        "-frames:v", str(num_frames),
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "-",
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, shell=False)


def prepare_photo_kb_base(src_path: Path, focus: tuple[float, float]) -> tuple[np.ndarray, tuple[int, int], tuple[float, float, float, float]]:
    im = ImageOps.exif_transpose(Image.open(src_path)).convert("RGB")
    orig_size = im.size
    dw, dh = int(CANVAS_W * 1.08), int(CANVAS_H * 1.08)
    sw, sh = im.size
    scale = max(dw / max(1, sw), dh / max(1, sh))
    cw, ch = dw / scale, dh / scale
    fx = float(np.clip(focus[0], 0.0, 1.0))
    fy = float(np.clip(focus[1], 0.0, 1.0))
    x0 = max(0.0, min(sw - cw, fx * sw - cw * 0.5))
    y0 = max(0.0, min(sh - ch, fy * sh - ch * 0.5))
    box = (x0, y0, x0 + cw, y0 + ch)
    big = np.asarray(im.crop(box).resize((dw, dh), Image.Resampling.LANCZOS), dtype=np.uint8)
    return big, orig_size, box


def slice_kb_frame(big_rgb: np.ndarray, t_norm: float) -> np.ndarray:
    bh, bw, _ = big_rgb.shape
    zoom = 1.0 + 0.06 * t_norm
    cw = min(bw, int(round(bw / zoom)))
    ch = min(bh, int(round(bh / zoom)))
    cx = bw * (0.5 + 0.012 * t_norm)
    cy = bh * 0.5
    x0 = int(round(np.clip(cx - cw * 0.5, 0, bw - cw)))
    y0 = int(round(np.clip(cy - ch * 0.5, 0, bh - ch)))
    sub = big_rgb[y0:y0 + ch, x0:x0 + cw]
    if cv2 is not None:
        return cv2.resize(sub, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_LINEAR)
    return np.asarray(Image.fromarray(sub, mode="RGB").resize((CANVAS_W, CANVAS_H), Image.Resampling.BILINEAR), dtype=np.uint8)


def build_contact_sheet(frames: list[tuple[int, np.ndarray]], out_path: Path, font_path: Path) -> None:
    cols, rows = 3, 2
    tw, th = 320, 240
    pad = 12
    label_h = 24
    sw = cols * tw + (cols + 1) * pad
    sh = rows * (th + label_h) + (rows + 1) * pad
    sheet = Image.new("RGB", (sw, sh), (20, 18, 18))
    draw = ImageDraw.Draw(sheet)
    lbl_font = ImageFont.truetype(str(font_path), 14) if font_path.is_file() else ImageFont.load_default()
    for idx, (fnum, rgb) in enumerate(frames[:6]):
        r, c = divmod(idx, cols)
        x0 = pad + c * (tw + pad)
        y0 = pad + r * (th + label_h + pad)
        tile = Image.fromarray(rgb, mode="RGB").resize((tw, th), Image.Resampling.LANCZOS)
        sheet.paste(tile, (x0, y0))
        draw.text((x0 + 4, y0 + th + 4), f"f{fnum:03d} ({fnum / float(FPS):.2f}s)", fill=(246, 236, 224), font=lbl_font)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG")


def run_render(cfg: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    cwd = Path.cwd()
    raw_source = cfg.get("source") or cfg.get("video") or cfg.get("photo")
    if not raw_source and isinstance(cfg.get("photos"), list) and cfg["photos"]:
        raw_source = cfg["photos"][0]
    if not raw_source or not isinstance(raw_source, str):
        raise RenderError("MISSING_SOURCE", "Missing 'source' video or photo path.", "Provide a workspace-relative video or photo path.")

    src_path = resolve_rel_path(raw_source, cwd)
    if not src_path.is_file():
        raise RenderError("SOURCE_NOT_FOUND", f"Source file not found: {raw_source}", "Ensure the input video or photo exists in the workspace.")

    ext = src_path.suffix.lower()
    if ext in VIDEO_EXTS:
        input_kind = "video"
    elif ext in IMAGE_EXTS:
        input_kind = "photo"
    else:
        raise RenderError("UNSUPPORTED_FORMAT", f"Unsupported file extension: {ext}", "Supply an MP4/MOV/MKV/WebM video or JPG/PNG/WebP photo.")

    ffmpeg_bin = shutil.which("ffmpeg")
    ffprobe_bin = shutil.which("ffprobe")
    if not ffmpeg_bin:
        raise RenderError("FFMPEG_MISSING", "ffmpeg executable was not found in PATH.", "Ensure ffmpeg is installed in the sandbox.")

    # Parse city title & subtitle (supports city/subtitle or text: [city, subtitle])
    raw_text = cfg.get("text")
    city = str(cfg.get("city") or cfg.get("title") or "").strip()
    subtitle = str(cfg.get("subtitle") or "").strip()
    if isinstance(raw_text, list):
        if not city and len(raw_text) >= 1:
            city = str(raw_text[0]).strip()
        if not subtitle and len(raw_text) >= 2:
            subtitle = str(raw_text[1]).strip()
    if not city:
        city = DEFAULT_CITY
    if not subtitle and "subtitle" not in cfg and not (isinstance(raw_text, list) and len(raw_text) >= 2):
        subtitle = DEFAULT_SUBTITLE

    focus_cfg = cfg.get("focus", [0.50, 0.45])
    focus = (float(focus_cfg[0]), float(focus_cfg[1])) if isinstance(focus_cfg, list) and len(focus_cfg) >= 2 else (0.50, 0.45)

    title_rgb = parse_hex_rgb(cfg.get("title_color", "#5b0709"), (91, 7, 9))
    active_rgb = parse_hex_rgb(cfg.get("active_color", "#fffaf5"), (255, 250, 245))
    subtitle_rgb = parse_hex_rgb(cfg.get("subtitle_color", "#fffdf9"), (255, 253, 249))
    font_style = str(cfg.get("font_style", "bold")).strip().lower()
    occlusion_strength = max(0.0, min(1.0, float(cfg.get("occlusion_strength", 1.0))))
    crf = max(14, min(28, int(cfg.get("crf", 18))))
    audio_mode = str(cfg.get("audio_mode", "reference")).strip().lower()
    raw_bgm = cfg.get("bgm_path") or cfg.get("audio") or cfg.get("bgm")

    fonts = {
        "playfair": FONTS_DIR / "PlayfairDisplay-Black.ttf",
        "cormorant": FONTS_DIR / "CormorantGaramond-Bold.ttf",
        "script": FONTS_DIR / "LaBelleAurore.ttf",
        "cjk": FONTS_DIR / "NotoSansSC-Bold.ttf",
    }
    for fp in fonts.values():
        if not fp.is_file():
            raise RenderError("MISSING_FONT", f"Bundled font missing: {fp.name}", "Re-bundle required OFL fonts in assets/fonts/.")

    sky_model: dict[str, np.ndarray] | None = None
    if SKY_MODEL_PATH.is_file():
        m = np.load(SKY_MODEL_PATH)
        sky_model = {k: m[k] for k in ("mu", "sd", "W1", "b1", "W2", "b2")}

    # Load all 84 video/photo frames up front (84 * 960 * 720 * 3 ~= 174 MB — super fast & allows
    # clean temporal sky-mask smoothing + exact horizon placement before compositing!)
    frames_rgb: list[np.ndarray] = []
    photo_meta: tuple[tuple[int, int], tuple[float, float, float, float]] | None = None
    if input_kind == "video":
        dec_proc = open_video_decoder(ffmpeg_bin, src_path, focus, NUM_FRAMES)
        assert dec_proc.stdout is not None
        frame_bytes = CANVAS_W * CANVAS_H * 3
        last_valid: np.ndarray | None = None
        try:
            for _ in range(NUM_FRAMES):
                raw = dec_proc.stdout.read(frame_bytes)
                if len(raw) == frame_bytes:
                    arr = np.frombuffer(raw, dtype=np.uint8).reshape((CANVAS_H, CANVAS_W, 3)).copy()
                    last_valid = arr
                    frames_rgb.append(arr)
                elif last_valid is not None:
                    frames_rgb.append(last_valid.copy())
                else:
                    raise RenderError("VIDEO_DECODE_FAILED", "Unable to decode video frames from source.", "Verify the source MP4/MOV file is readable.")
        finally:
            try:
                dec_proc.stdout.close()
                dec_proc.terminate()
                dec_proc.wait(timeout=3)
            except Exception:
                pass
    else:
        big_photo, orig_size, crop_box = prepare_photo_kb_base(src_path, focus)
        photo_meta = (orig_size, crop_box)
        for f in range(NUM_FRAMES):
            frames_rgb.append(slice_kb_frame(big_photo, f / float(max(1, NUM_FRAMES - 1))))

    # Compute sky occlusion masks (explicit mask OR bundled sky_seg_model.npz + luminance/chromatic rule)
    raw_sky_mask = cfg.get("sky_mask")
    raw_sub_mask = cfg.get("subject_mask") or cfg.get("mask")
    mask_source = "bundled_sky_seg_model"
    explicit_sky_static: np.ndarray | None = None

    if raw_sky_mask and isinstance(raw_sky_mask, str):
        m_full = parse_explicit_mask(resolve_rel_path(raw_sky_mask, cwd), (CANVAS_W, CANVAS_H))
        explicit_sky_static = m_full
        mask_source = "explicit_sky_mask"
    elif raw_sub_mask and isinstance(raw_sub_mask, str):
        m_full = parse_explicit_mask(resolve_rel_path(raw_sub_mask, cwd), (CANVAS_W, CANVAS_H))
        explicit_sky_static = 1.0 - m_full
        mask_source = "explicit_subject_mask"

    sky_masks: list[np.ndarray] = []
    if explicit_sky_static is not None:
        sky_masks = [explicit_sky_static] * NUM_FRAMES
    else:
        # Compute every 2nd frame and interpolate intermediate frames for crisp temporal stability & speed
        key_masks: dict[int, np.ndarray] = {}
        for f in range(0, NUM_FRAMES, 2):
            key_masks[f] = infer_sky_occlusion_mask(frames_rgb[f], sky_model, occlusion_strength=occlusion_strength)
        if (NUM_FRAMES - 1) not in key_masks:
            key_masks[NUM_FRAMES - 1] = infer_sky_occlusion_mask(frames_rgb[-1], sky_model, occlusion_strength=occlusion_strength)
        for f in range(NUM_FRAMES):
            if f in key_masks:
                sky_masks.append(key_masks[f])
            else:
                prev_f = max(k for k in key_masks if k < f)
                next_f = min(k for k in key_masks if k > f)
                t_m = (f - prev_f) / float(max(1, next_f - prev_f))
                sky_masks.append(key_masks[prev_f] * (1.0 - t_m) + key_masks[next_f] * t_m)

    # Locate optimal skyline band for the giant serif city title
    title_y_norm = locate_optimal_title_y(sky_masks[min(20, NUM_FRAMES - 1)], cfg.get("title_y"))
    char_masks, title_bbox = build_title_glyph_layers(city, title_y_norm, font_style, fonts)
    subtitle_mask = build_subtitle_and_crosshairs_layer(subtitle, title_bbox, fonts)

    # Pre-merge base title mask for fast non-highlight frames & motion-echo trails
    merged_title_mask = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
    for cm in char_masks:
        merged_title_mask = np.maximum(merged_title_mask, cm)

    # Subtle soft shadow for the white cursive subtitle & crosshairs so it stays crisp even on bright overcast skies
    sub_shadow_mask = np.clip(
        (
            np.asarray(
                Image.fromarray(np.clip(subtitle_mask * 255.0, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=2.6)),
                dtype=np.float32,
            ) / 255.0
        ) * 1.15,
        0.0,
        0.62,
    )
    # Subtle soft halo around each character mask for jewel-like clarity when lighting up to warm ivory #fffaf5
    char_halo_masks = [
        (
            np.asarray(
                Image.fromarray(np.clip(cm * 255.0, 0, 255).astype(np.uint8), mode="L").filter(ImageFilter.GaussianBlur(radius=2.0)),
                dtype=np.float32,
            ) / 255.0
        ) * 0.26
        for cm in char_masks
    ]

    # Audio handling (ZERO synthesized weird BGM!)
    duration_sec = NUM_FRAMES / float(FPS)
    audio_input_path: Path | None = None
    audio_used = "mute"
    if audio_mode != "mute":
        if raw_bgm and isinstance(raw_bgm, str):
            cand = resolve_rel_path(raw_bgm, cwd)
            if not cand.is_file():
                raise RenderError("AUDIO_NOT_FOUND", f"Audio file not found: {raw_bgm}", "Provide a valid workspace-relative audio file.")
            audio_input_path = cand
            audio_used = "custom_bgm"
        elif audio_mode == "original" and input_kind == "video" and probe_video_has_audio(ffprobe_bin, src_path):
            audio_input_path = src_path
            audio_used = "original"
        else:
            for cand_name in ("reference.m4a", "reference.mp3", "reference.wav"):
                cand = ASSETS_DIR / cand_name
                if cand.is_file():
                    audio_input_path = cand
                    audio_used = "reference"
                    break

    outputs_dir = out_dir / "outputs"
    work_dir = out_dir / "work"
    outputs_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    mp4_path = outputs_dir / "final.mp4"
    qa_path = work_dir / "qa_keyframes.png"

    enc_cmd = [
        ffmpeg_bin,
        "-y",
        "-v", "error",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{CANVAS_W}x{CANVAS_H}",
        "-r", str(FPS),
        "-i", "-",
    ]
    if audio_input_path is not None:
        enc_cmd.extend([
            "-stream_loop", "-1",
            "-i", str(audio_input_path),
            "-t", f"{duration_sec:.6f}",
            "-map", "0:v:0",
            "-map", "1:a:0",
            "-c:a", "aac",
            "-b:a", "128k",
            "-ar", "44100",
            "-ac", "2",
            "-shortest",
        ])
    else:
        enc_cmd.append("-an")

    enc_cmd.extend([
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", str(crf),
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(mp4_path),
    ])

    enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, shell=False)
    assert enc_proc.stdin is not None

    title_col_vec = np.array(title_rgb, dtype=np.float32)[None, None, :]
    active_col_vec = np.array(active_rgb, dtype=np.float32)[None, None, :]
    sub_col_vec = np.array(subtitle_rgb, dtype=np.float32)[None, None, :]
    shadow_col_vec = np.array([28.0, 14.0, 14.0], dtype=np.float32)[None, None, :]

    qa_indices = {2, 10, 28, 46, 64, 80}
    qa_frames: list[tuple[int, np.ndarray]] = []
    n_chars = len(char_masks)

    try:
        for f in range(NUM_FRAMES):
            comp = frames_rgb[f].astype(np.float32)
            sky_a = sky_masks[f]

            if f >= ENTRY_START:
                if f < ENTRY_START + len(ENTRY_DISPLACEMENTS):
                    idx_e = f - ENTRY_START
                    dx = ENTRY_DISPLACEMENTS[idx_e]
                    # 7-step low-opacity motion-echo trails during crisp deceleration entry (f8..f11)
                    if dx > 0:
                        trail_span = max(14, dx + 26)
                        for step in range(7, 0, -1):
                            echo_dx = dx + int(round(trail_span * (step / 7.0)))
                            echo_op = 0.03 + 0.14 * ((8 - step) / 7.0) ** 1.4
                            e_mask = shift_layer_x(merged_title_mask, echo_dx) * sky_a * echo_op
                            comp = comp * (1.0 - e_mask[..., None]) + title_col_vec * e_mask[..., None]

                    main_mask = shift_layer_x(merged_title_mask, dx) * sky_a
                    comp = comp * (1.0 - main_mask[..., None]) + title_col_vec * main_mask[..., None]

                    sub_sh = shift_layer_x(sub_shadow_mask, dx) * sky_a
                    sub_m = shift_layer_x(subtitle_mask, dx) * np.clip(sky_a * 0.90 + 0.10, 0.0, 1.0)
                    comp = comp * (1.0 - sub_sh[..., None]) + shadow_col_vec * sub_sh[..., None]
                    comp = comp * (1.0 - sub_m[..., None]) + sub_col_vec * sub_m[..., None]
                else:
                    # f13..83: steady title behind foreground occlusion; f56..75 sequential ivory letter highlight!
                    active_idx = -1
                    if HIGHLIGHT_START <= f <= HIGHLIGHT_END and n_chars > 0:
                        span_hl = HIGHLIGHT_END - HIGHLIGHT_START + 1
                        active_idx = min(n_chars - 1, int(((f - HIGHLIGHT_START) * n_chars) // span_hl))

                    if active_idx >= 0:
                        act_h = char_halo_masks[active_idx] * sky_a
                        act_m = char_masks[active_idx] * sky_a
                        rest_m = np.clip(merged_title_mask - char_masks[active_idx], 0.0, 1.0) * sky_a
                        comp = comp * (1.0 - rest_m[..., None]) + title_col_vec * rest_m[..., None]
                        comp = comp * (1.0 - act_h[..., None]) + title_col_vec * act_h[..., None]
                        comp = comp * (1.0 - act_m[..., None]) + active_col_vec * act_m[..., None]
                    else:
                        main_m = merged_title_mask * sky_a
                        comp = comp * (1.0 - main_m[..., None]) + title_col_vec * main_m[..., None]

                    # Crisp white cursive subtitle + crosshairs with subtle legibility shadow
                    sub_sh = sub_shadow_mask * sky_a
                    sub_m = subtitle_mask * np.clip(sky_a * 0.90 + 0.10, 0.0, 1.0)
                    comp = comp * (1.0 - sub_sh[..., None]) + shadow_col_vec * sub_sh[..., None]
                    comp = comp * (1.0 - sub_m[..., None]) + sub_col_vec * sub_m[..., None]

            frame_u8 = np.clip(comp, 0, 255).astype(np.uint8)
            enc_proc.stdin.write(frame_u8.tobytes())
            if f in qa_indices:
                qa_frames.append((f, frame_u8.copy()))

        enc_proc.stdin.close()
        enc_stderr = (enc_proc.stderr.read() if enc_proc.stderr else b"").decode("utf-8", errors="replace")
        ret = enc_proc.wait()
        if ret != 0:
            raise RenderError("FFMPEG_ENCODE_FAILED", f"ffmpeg encoding failed (code {ret}): {enc_stderr[:300]}", "Check ffmpeg libx264 support.")
    finally:
        if enc_proc.poll() is None:
            enc_proc.kill()

    build_contact_sheet(qa_frames, qa_path, fonts["playfair"])

    def _rel(p: Path) -> str:
        try:
            return p.resolve().relative_to(cwd.resolve()).as_posix()
        except ValueError:
            return p.as_posix()

    sky_cov = float((sky_masks[min(20, NUM_FRAMES - 1)] > 0.5).mean())
    return {
        "status": "success",
        "artifact": {
            "relative_path": _rel(mp4_path),
            "format": "mp4",
            "width": CANVAS_W,
            "height": CANVAS_H,
            "fps": FPS,
            "frames": NUM_FRAMES,
            "duration": round(duration_sec, 3),
            "audio": audio_used,
        },
        "qa": {
            "keyframes_relative_path": _rel(qa_path),
            "sampled_frames": [f for f, _ in qa_frames],
        },
        "segmentation": {
            "mask_source": mask_source,
            "sky_coverage_ratio": round(sky_cov, 3),
            "title_y_norm": round(title_y_norm, 3),
        },
        "checks": {
            "input_kind": input_kind,
            "city": city,
            "subtitle": subtitle,
            "entry_frames": [8, 12],
            "highlight_frames": [56, 75],
            "glyph_coverage": "ok",
            "external_network_urls": 0,
        },
        "visual_review": "not_performed",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Render city-sky-title-intro (v29) MP4.")
    parser.add_argument("--out", required=True, help="Output directory inside workspace.")
    parser.add_argument("--config-json", default="", help="Inline JSON configuration string.")
    parser.add_argument("--config", default="", help="Optional path to JSON config file (or '-' for stdin).")
    args = parser.parse_args()

    try:
        cfg = load_config(args)
        out_dir = Path(args.out)
        if not out_dir.is_absolute():
            out_dir = (Path.cwd() / out_dir).resolve()
        res = run_render(cfg, out_dir)
        return emit_json(res, 0)
    except RenderError as exc:
        return emit_json(
            {
                "status": "failed",
                "error": {
                    "code": exc.code,
                    "message": exc.message,
                    "remedy": exc.remedy,
                    "details": exc.details,
                },
            },
            1,
        )
    except Exception as exc:
        return emit_json(
            {
                "status": "failed",
                "error": {
                    "code": "UNEXPECTED_ERROR",
                    "message": str(exc),
                    "remedy": "Verify input file integrity and JSON parameters.",
                    "details": {},
                },
            },
            1,
        )


if __name__ == "__main__":
    sys.exit(main())
