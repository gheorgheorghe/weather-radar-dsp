#!/usr/bin/env python3
"""1080p 30fps Captions-Only Explainer Video for `weather-radar-dsp`.

Supports two cuts via `--cut`:
  - `full` (~2m 35s): Complete 8-chapter technical walkthrough
  - `exec` (~70s): Tight executive / social cut (1 punchy cue per chapter)

Features:
  - Dedicated Real-Hardware Furuno X-Band & Ku-Band Stress-Test chapter
  - Animated callout highlight boxes synced to each caption beat on plot slides
  - Silent video-only MP4 (no TTS / voice-over) per explainer-videos.md
  - Burned-in <=2-line high-contrast captions in a safe bottom scrim + .srt sidecar
"""

from __future__ import annotations

import argparse
import math
from multiprocessing import Pool
from pathlib import Path
import subprocess
import sys
import time

if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")

import cairo
import imageio_ffmpeg
import numpy as np
from PIL import Image

W, H = 1920, 1080
FPS = 30

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
BUILD_DIR = OUT_DIR / "build"

BG_TOP = (0.06, 0.09, 0.14)
BG_BOT = (0.04, 0.06, 0.10)
CARD_BG = (0.10, 0.14, 0.20, 0.92)
CARD_BORDER = (0.22, 0.30, 0.42, 0.85)
WHITE = (0.96, 0.97, 0.99)
MUTED = (0.64, 0.72, 0.82)
BLUE = (0.28, 0.64, 0.98)
TEAL = (0.16, 0.80, 0.62)
AMBER = (0.98, 0.72, 0.22)
CORAL = (0.95, 0.38, 0.32)
PURPLE = (0.68, 0.48, 0.96)
CAP_BG = (0.03, 0.05, 0.08, 0.88)

_IMG_CACHE: dict[str, cairo.ImageSurface] = {}


def load_png_surface(rel_path: str, max_w: int, max_h: int) -> cairo.ImageSurface:
    key = f"{rel_path}:{max_w}x{max_h}"
    if key in _IMG_CACHE:
        return _IMG_CACHE[key]
    p = REPO_ROOT / rel_path
    im = Image.open(p).convert("RGBA")
    im.thumbnail((max_w, max_h), Image.Resampling.LANCZOS)
    arr = np.array(im, dtype=np.uint8)
    bgra = arr[:, :, [2, 1, 0, 3]].copy()
    surf = cairo.ImageSurface.create_for_data(
        bgra, cairo.FORMAT_ARGB32, im.width, im.height, im.width * 4
    )
    _IMG_CACHE[key] = surf
    _IMG_CACHE[key + "_buf"] = bgra  # type: ignore[assignment]
    return surf


def clamp(v: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


def ease_out(t: float) -> float:
    t = clamp(t)
    return 1.0 - (1.0 - t) ** 3


def rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float) -> None:
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_highlight_box(
    ctx: cairo.Context, x: float, y: float, w: float, h: float, color: tuple, t: float, r: float = 14
) -> None:
    """Animated glowing callout border synced to the active caption beat."""
    pulse = 0.55 + 0.45 * math.sin(t * 4.5)
    # Outer soft halo
    rounded_rect(ctx, x - 4, y - 4, w + 8, h + 8, r + 3)
    ctx.set_source_rgba(*color, 0.22 + 0.18 * pulse)
    ctx.set_line_width(9.0)
    ctx.stroke()
    # Crisp inner border
    rounded_rect(ctx, x - 1, y - 1, w + 2, h + 2, r + 1)
    ctx.set_source_rgba(*color, 0.85 + 0.15 * pulse)
    ctx.set_line_width(3.4)
    ctx.stroke()


def draw_text(
    ctx: cairo.Context,
    text: str,
    x: float,
    y: float,
    size: float = 28,
    color: tuple = WHITE,
    bold: bool = False,
    align: str = "left",
    family: str = "DejaVu Sans",
) -> float:
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(family, cairo.FONT_SLANT_NORMAL, weight)
    ctx.set_font_size(size)
    ext = ctx.text_extents(text)
    if align == "center":
        tx = x - ext.width / 2 - ext.x_bearing
    elif align == "right":
        tx = x - ext.width - ext.x_bearing
    else:
        tx = x
    if len(color) == 4:
        ctx.set_source_rgba(*color)
    else:
        ctx.set_source_rgb(*color)
    ctx.move_to(tx, y)
    ctx.show_text(text)
    return ext.width


def draw_card(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    r: float = 14,
    accent: tuple | None = None,
) -> None:
    rounded_rect(ctx, x, y, w, h, r)
    ctx.set_source_rgba(*CARD_BG)
    ctx.fill_preserve()
    ctx.set_source_rgba(*CARD_BORDER)
    ctx.set_line_width(1.6)
    ctx.stroke()
    if accent is not None:
        rounded_rect(ctx, x, y, w, 5, 3)
        ctx.set_source_rgb(*accent)
        ctx.fill()


def draw_bg_and_chrome(
    ctx: cairo.Context,
    chapter_title: str,
    scene_idx: int,
    total_scenes: int,
    global_prog: float,
    badge: str = "",
) -> None:
    pat = cairo.LinearGradient(0, 0, 0, H)
    pat.add_color_stop_rgb(0.0, *BG_TOP)
    pat.add_color_stop_rgb(1.0, *BG_BOT)
    ctx.set_source(pat)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()

    ctx.set_source_rgba(0.08, 0.12, 0.18, 0.90)
    ctx.rectangle(0, 0, W, 68)
    ctx.fill()
    ctx.set_source_rgba(0.24, 0.34, 0.48, 0.5)
    ctx.set_line_width(1.2)
    ctx.move_to(0, 68)
    ctx.line_to(W, 68)
    ctx.stroke()

    brand = "weather-radar-dsp" + (f"  ·  {badge}" if badge else "")
    draw_text(ctx, brand, 48, 43, size=23, color=BLUE, bold=True)
    draw_text(ctx, chapter_title, W / 2, 43, size=24, color=WHITE, bold=True, align="center")
    draw_text(
        ctx,
        f"Section {scene_idx + 1} / {total_scenes}",
        W - 48,
        43,
        size=20,
        color=MUTED,
        align="right",
    )

    ctx.set_source_rgb(*TEAL)
    ctx.rectangle(0, 0, W * clamp(global_prog), 4)
    ctx.fill()


def wrap_caption(text: str, max_chars: int = 54) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = (cur + " " + w).strip()
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:2]


def draw_caption(ctx: cairo.Context, text: str) -> None:
    if not text:
        return
    lines = wrap_caption(text, max_chars=54)
    box_h = 84 if len(lines) == 2 else 58
    box_w = 1380
    bx = (W - box_w) / 2
    by = 1026 - box_h
    rounded_rect(ctx, bx, by, box_w, box_h, 14)
    ctx.set_source_rgba(*CAP_BG)
    ctx.fill_preserve()
    ctx.set_source_rgba(0.32, 0.44, 0.60, 0.65)
    ctx.set_line_width(1.5)
    ctx.stroke()

    if len(lines) == 1:
        draw_text(ctx, lines[0], W / 2, by + 39, size=28, color=WHITE, align="center")
    else:
        draw_text(ctx, lines[0], W / 2, by + 34, size=27, color=WHITE, align="center")
        draw_text(ctx, lines[1], W / 2, by + 68, size=27, color=WHITE, align="center")


def draw_image_in_card(
    ctx: cairo.Context,
    rel_path: str,
    x: float,
    y: float,
    w: float,
    h: float,
    title: str,
    accent: tuple = BLUE,
) -> None:
    draw_card(ctx, x, y, w, h, r=14, accent=accent)
    draw_text(ctx, title, x + 22, y + 36, size=21, color=WHITE, bold=True)
    pad = 16
    inner_w = int(w - 2 * pad)
    inner_h = int(h - 56 - pad)
    surf = load_png_surface(rel_path, inner_w, inner_h)
    ix = x + (w - surf.get_width()) / 2
    iy = y + 52 + (inner_h - surf.get_height()) / 2
    rounded_rect(ctx, ix - 4, iy - 4, surf.get_width() + 8, surf.get_height() + 8, 8)
    ctx.set_source_rgb(1, 1, 1)
    ctx.fill()
    ctx.set_source_surface(surf, ix, iy)
    ctx.paint()


# =============================================================================
# Scene Renderers (content region y = 84 .. 924)
# =============================================================================


def scene_01_intro(ctx: cairo.Context, t: float, dur: float, cue_idx: int) -> None:
    draw_text(
        ctx,
        "Physics-Grounded Weather Radar DSP",
        W / 2,
        155,
        size=52,
        color=WHITE,
        bold=True,
        align="center",
    )
    draw_text(
        ctx,
        "How dBZ Maps Are Made, How to Read Them, and Our AI + Physics Improvements",
        W / 2,
        205,
        size=26,
        color=MUTED,
        align="center",
    )

    cards = [
        (
            "1. How Radar Maps Are Made",
            BLUE,
            [
                "Tower-mounted monostatic pulsed radar",
                "Dual-pol (H & V) 3D volume scans",
                "Matched filter -> GMAP -> 1/R^2 dBZ",
            ],
        ),
        (
            "2. How to Read Radar Plots",
            AMBER,
            [
                "dBZ: universal storm intensity map",
                "Z_obs: X/Ku-band rain shadows & blind zones",
                "rho_hv: rain (>=0.97) vs clutter/hail (<0.85)",
            ],
        ),
        (
            "3. Our AI + Physics Gains",
            TEAL,
            [
                "91.8% severe core & 75.3% blind-zone recovery",
                "98.5% wind-farm excision, 0.3% storm loss",
                "Furuno X-band, Ku-band & blind KDYX",
            ],
        ),
    ]
    cw, ch = 560, 250
    gap = 40
    start_x = (W - (3 * cw + 2 * gap)) / 2
    for i, (title, accent, bullets) in enumerate(cards):
        a = ease_out((t - 0.25 * i) / 0.8)
        cx = start_x + i * (cw + gap)
        cy = 260 + (1 - a) * 24
        draw_card(ctx, cx, cy, cw, ch, accent=accent)
        draw_text(ctx, title, cx + 26, cy + 48, size=24, color=accent, bold=True)
        for j, b in enumerate(bullets):
            draw_text(ctx, "•  " + b, cx + 26, cy + 102 + j * 46, size=20, color=WHITE)

    draw_card(ctx, 110, 560, 1700, 330, accent=PURPLE)
    draw_text(
        ctx,
        "Real Operational Data: NEXRAD Level-II + USGS Wind Turbines + NOAA SPC + Furuno X-Band",
        W / 2,
        610,
        size=24,
        color=WHITE,
        bold=True,
        align="center",
    )
    kpis = [
        ("91.8%", "Severe Core Recovery", "75.3% <MDS vs 0.0% ZPHI", TEAL),
        ("98.5% / 0.3%", "Clutter / Storm Loss", "Breaks classical Pareto wall", BLUE),
        ("2,064", "Blind KDYX Turbines", "Zero-shot second-site test", AMBER),
        ("ONNX INT8", "Edge-Ready 2-Stage", "Coupled Clutter -> Atten", PURPLE),
    ]
    kw = 380
    kgap = 32
    kx0 = (W - (4 * kw + 3 * kgap)) / 2
    for i, (val, lbl, sub, col) in enumerate(kpis):
        kx = kx0 + i * (kw + kgap)
        ky = 655
        rounded_rect(ctx, kx, ky, kw, 195, 12)
        ctx.set_source_rgba(0.06, 0.09, 0.14, 0.95)
        ctx.fill_preserve()
        ctx.set_source_rgba(*col, 0.65)
        ctx.set_line_width(2.0)
        ctx.stroke()
        draw_text(ctx, val, kx + kw / 2, ky + 76, size=44, color=col, bold=True, align="center")
        draw_text(ctx, lbl, kx + kw / 2, ky + 122, size=21, color=WHITE, bold=True, align="center")
        draw_text(ctx, sub, kx + kw / 2, ky + 158, size=18, color=MUTED, align="center")


def scene_02_physical_measurement(ctx: cairo.Context, t: float, dur: float, cue_idx: int) -> None:
    draw_card(ctx, 64, 96, 860, 810, accent=BLUE)
    draw_text(ctx, "Physical Measurement: Monostatic Pulsed Dual-Pol Radar", 92, 144, size=25, color=BLUE, bold=True)

    ctx.set_source_rgba(0.30, 0.42, 0.55, 0.8)
    ctx.set_line_width(2.5)
    ctx.move_to(110, 790)
    ctx.line_to(880, 790)
    ctx.stroke()

    tx, ty = 240, 560
    ctx.set_source_rgb(0.55, 0.64, 0.76)
    ctx.set_line_width(4)
    ctx.move_to(tx - 38, 790)
    ctx.line_to(tx - 16, ty)
    ctx.line_to(tx + 16, ty)
    ctx.line_to(tx + 38, 790)
    ctx.stroke()
    ctx.arc(tx, ty - 44, 52, 0, 2 * math.pi)
    ctx.set_source_rgba(0.88, 0.92, 0.98, 0.16)
    ctx.fill_preserve()
    ctx.set_source_rgb(*WHITE)
    ctx.set_line_width(2.2)
    ctx.stroke()
    draw_text(ctx, "8.5 m Dish", tx, ty + 22, size=17, color=MUTED, align="center")
    draw_text(ctx, "T/R Switch (Monostatic)", tx, ty + 46, size=16, color=AMBER, align="center")

    elev_degs = [2.0, 6.0, 11.0, 17.0]
    active_idx = int((t * 0.7) % len(elev_degs))
    for i, deg in enumerate(elev_degs):
        rad = math.radians(deg)
        is_act = i == active_idx
        col = TEAL if is_act else (0.30, 0.45, 0.65)
        alpha = 0.24 if is_act else 0.08
        ctx.new_path()
        ctx.move_to(tx + 36, ty - 44)
        ctx.line_to(tx + 36 + 560 * math.cos(rad - 0.045), ty - 44 - 560 * math.sin(rad - 0.045))
        ctx.line_to(tx + 36 + 560 * math.cos(rad + 0.045), ty - 44 - 560 * math.sin(rad + 0.045))
        ctx.close_path()
        ctx.set_source_rgba(*col, alpha)
        ctx.fill()

    rad = math.radians(elev_degs[active_idx])
    for k in range(4):
        dist = ((t * 210 + k * 140) % 520) + 60
        px = tx + 36 + dist * math.cos(rad)
        py = ty - 44 - dist * math.sin(rad)
        ctx.set_source_rgb(*BLUE)
        ctx.set_line_width(3.0)
        ctx.arc(px, py, 14, -rad - 0.7, -rad + 0.7)
        ctx.stroke()
        ctx.set_source_rgb(*AMBER)
        ctx.set_line_width(2.0)
        ctx.arc(px - 8, py + 2, 10, -rad - 0.6, -rad + 0.6)
        ctx.stroke()

    cx, cy = 760, 420
    for dx, dy, r in [(-45, 10, 42), (0, -14, 54), (48, 8, 44), (10, 26, 46)]:
        ctx.arc(cx + dx, cy + dy, r, 0, 2 * math.pi)
        ctx.set_source_rgba(0.45, 0.56, 0.72, 0.45)
        ctx.fill()
    draw_text(ctx, "Storm Volume", cx, cy + 92, size=19, color=WHITE, bold=True, align="center")
    draw_text(ctx, "H + V Dual-Pol Pulses", 530, 310, size=20, color=BLUE, bold=True, align="center")
    draw_text(ctx, "VCP: 0.5° -> 19.5° Elevation Tilts", 530, 748, size=20, color=TEAL, bold=True, align="center")

    draw_card(ctx, 960, 96, 896, 810, accent=TEAL)
    draw_text(ctx, "Why Operational Weather Radars Are Built This Way", 992, 144, size=25, color=TEAL, bold=True)
    items = [
        ("Tower-Mounted Monostatic Dish", BLUE, "Single shared parabolic antenna switches between TX and RX via a fast circulator/T-R switch inside a protective radome."),
        ("Pulsed (~750 kW), Not FMCW", AMBER, "Short 1.57 us pulses (250 m gates) reach 230-460 km. High-power single-dish FMCW suffers severe TX-to-RX leakage at long range."),
        ("Simultaneous Dual-Pol (H & V)", PURPLE, "Transmits H and V waves together. Standard dBZ maps show Z_H, while Z_DR, rho_hv, and K_DP separate rain, hail, snow, and clutter."),
        ("3D Volume Coverage Pattern (VCP)", TEAL, "Spins 360° in azimuth at discrete elevation tilts (0.5°..19.5°) every 4-6 min, sweeping nested cones rather than a single flat slice."),
    ]
    for i, (head, col, body) in enumerate(items):
        iy = 195 + i * 170
        rounded_rect(ctx, 992, iy, 832, 148, 12)
        ctx.set_source_rgba(0.06, 0.09, 0.14, 0.9)
        ctx.fill_preserve()
        ctx.set_source_rgba(*col, 0.55)
        ctx.set_line_width(1.6)
        ctx.stroke()
        draw_text(ctx, head, 1016, iy + 38, size=23, color=col, bold=True)
        words = body.split()
        l1, l2 = "", ""
        for w in words:
            if len(l1 + " " + w) <= 64:
                l1 = (l1 + " " + w).strip()
            else:
                l2 = (l2 + " " + w).strip()
        draw_text(ctx, l1, 1016, iy + 80, size=19, color=WHITE)
        draw_text(ctx, l2, 1016, iy + 112, size=19, color=MUTED)
        if (cue_idx == 0 and i == 0) or (cue_idx == 1 and i == 1) or (cue_idx == 2 and i in (2, 3)):
            draw_highlight_box(ctx, 992, iy, 832, 148, col, t, r=12)


def scene_03_dsp_and_radar_eq(ctx: cairo.Context, t: float, dur: float, cue_idx: int) -> None:
    draw_text(
        ctx,
        "Digital Signal Processing Chain: Raw I/Q  ->  Calibrated dBZ Map",
        W / 2,
        130,
        size=32,
        color=WHITE,
        bold=True,
        align="center",
    )

    stages = [
        ("1. Matched Filter", BLUE, "Sample I/Q into 250 m", "range gates (or LFM chirp)"),
        ("2. Doppler Clutter", AMBER, "Slow-time FFT + GMAP", "zero-Doppler notch"),
        ("3. 1/R^2 Radar Eq.", TEAL, "Range (+20 log10 R) &", "gas loss correction -> Z"),
        ("4. 2D Map Projection", PURPLE, "Base (0.5° tilt) or", "Composite MAX (not avg)"),
    ]
    sw, sh = 400, 175
    sgap = 44
    sx0 = (W - (4 * sw + 3 * sgap)) / 2
    for i, (title, col, l1, l2) in enumerate(stages):
        sx = sx0 + i * (sw + sgap)
        sy = 170
        draw_card(ctx, sx, sy, sw, sh, accent=col)
        draw_text(ctx, title, sx + 22, sy + 46, size=23, color=col, bold=True)
        draw_text(ctx, l1, sx + 22, sy + 96, size=19, color=WHITE)
        draw_text(ctx, l2, sx + 22, sy + 128, size=19, color=MUTED)
        if i < 3:
            ax = sx + sw + 8
            ay = sy + sh / 2
            ctx.set_source_rgb(*WHITE)
            ctx.set_line_width(3)
            ctx.move_to(ax, ay)
            ctx.line_to(ax + 26, ay)
            ctx.stroke()
        if (cue_idx == 0 and i in (0, 1)) or (cue_idx in (1, 2) and i == 2) or (cue_idx == 3 and i == 3):
            draw_highlight_box(ctx, sx, sy, sw, sh, col, t)

    draw_card(ctx, 84, 385, 1120, 510, accent=TEAL)
    draw_text(ctx, "The Probert-Jones Weather Radar Equation (Beam-Filling 1/R^2)", 114, 434, size=24, color=TEAL, bold=True)
    rounded_rect(ctx, 114, 464, 1060, 96, 12)
    ctx.set_source_rgba(0.05, 0.08, 0.12, 0.95)
    ctx.fill()
    draw_text(
        ctx,
        "P_r  =  [ P_t · G^2 · λ^2 · θ_h · θ_v · c · τ · π^3 · |K_w|^2  /  (1024 ln(2) · R^2 · L) ] · Z",
        644,
        522,
        size=22,
        color=WHITE,
        bold=True,
        align="center",
        family="DejaVu Sans Mono",
    )
    eq_notes = [
        ("Why 1/R^2 instead of 1/R^4?", "Rain fills the widening beam, so illuminated volume grows as R^2, cancelling two powers of R."),
        ("Reflectivity Factor Z = Σ D_i^6 / V", "Rayleigh scattering scales as D^6 (mm^6/m^3), so large drops & hail dominate dBZ."),
        ("Loss Correction L", "Accounts for waveguide/radome loss plus two-way atmospheric gas attenuation (~0.01-0.02 dB/km)."),
        ("dBZ = 10 log10(Z / 1 mm^6 m^-3)", "Fixed hardware terms fold into calibrated radar constant C; range normalized by +20 log10(R)."),
    ]
    for i, (k, v) in enumerate(eq_notes):
        ny = 602 + i * 70
        draw_text(ctx, k, 120, ny, size=20, color=AMBER, bold=True)
        draw_text(ctx, v, 120, ny + 28, size=18, color=MUTED)
    if cue_idx in (1, 2):
        draw_highlight_box(ctx, 84, 385, 1120, 510, TEAL, t)

    draw_card(ctx, 1236, 385, 600, 510, accent=PURPLE)
    draw_text(ctx, "Elevation Angles: Never Averaged!", 1266, 434, size=24, color=PURPLE, bold=True)
    draw_text(ctx, "Averaging across elevation tilts would smear", 1266, 480, size=19, color=MUTED)
    draw_text(ctx, "intense storm cores with clear air above/below.", 1266, 510, size=19, color=MUTED)

    rounded_rect(ctx, 1266, 548, 540, 140, 12)
    ctx.set_source_rgba(0.06, 0.09, 0.14, 0.92)
    ctx.fill()
    draw_text(ctx, "Base Reflectivity (Used in Report)", 1290, 588, size=21, color=BLUE, bold=True)
    draw_text(ctx, "Single lowest unobstructed tilt (0.5° cone)", 1290, 624, size=19, color=WHITE)
    draw_text(ctx, "Best for low-level rain, hooks, and wind farms.", 1290, 656, size=18, color=MUTED)

    rounded_rect(ctx, 1266, 712, 540, 140, 12)
    ctx.set_source_rgba(0.06, 0.09, 0.14, 0.92)
    ctx.fill()
    draw_text(ctx, "Composite Reflectivity", 1290, 752, size=21, color=TEAL, bold=True)
    draw_text(ctx, "Vertical-column MAXIMUM across all tilts", 1290, 788, size=19, color=WHITE)
    draw_text(ctx, "Highlights hail cores and storms aloft.", 1290, 820, size=18, color=MUTED)
    if cue_idx == 3:
        draw_highlight_box(ctx, 1236, 385, 600, 510, PURPLE, t)


def scene_04_read_plots(ctx: cairo.Context, t: float, dur: float, cue_idx: int) -> None:
    draw_image_in_card(
        ctx,
        "out/day1/kddc_dualpol_ppi.png",
        56,
        90,
        885,
        455,
        "Real KDDC Dual-Pol PPI: S-Band dBZ vs. Correlation Coeff ρ_hv",
        accent=BLUE,
    )
    draw_image_in_card(
        ctx,
        "out/day1/kfws_sband_vs_x_ku_attenuation.png",
        979,
        90,
        885,
        455,
        "Real KFWS Storm: S-Band Truth dBZ vs. Attenuated X/Ku-Band Z_obs",
        accent=AMBER,
    )

    cols = [
        (
            "S-Band Reflectivity (dBZ)",
            BLUE,
            "Most common public & operational map",
            "20-30 dBZ: light rain  |  45-55: heavy rain",
            "60+ dBZ: hail/severe core (ground truth)",
        ),
        (
            "Observed X/Ku-Band (Z_obs)",
            AMBER,
            "Z_obs = Z_true - PIA_H (two-way rain loss)",
            "Matches S-band on the near side of rain,",
            "then fades into dark shadows & blind zones.",
        ),
        (
            "Correlation Coeff (ρ_hv)",
            PURPLE,
            "Unitless (0-1) H-vs-V pulse correlation",
            "Rain/snow >= 0.97 (smooth red/pink).",
            "Turbines AND hail/TDS < 0.85 (overlap!).",
        ),
    ]
    cw = 580
    cgap = 34
    cx0 = (W - (3 * cw + 2 * cgap)) / 2
    for i, (title, col, l1, l2, l3) in enumerate(cols):
        cx = cx0 + i * (cw + cgap)
        cy = 572
        draw_card(ctx, cx, cy, cw, 338, accent=col)
        draw_text(ctx, title, cx + 24, cy + 46, size=24, color=col, bold=True)
        draw_text(ctx, l1, cx + 24, cy + 102, size=20, color=WHITE, bold=True)
        draw_text(ctx, l2, cx + 24, cy + 158, size=19, color=MUTED)
        draw_text(ctx, l3, cx + 24, cy + 196, size=19, color=MUTED)
        tag = "Universal Intensity Map" if i == 0 else ("Exposes Attenuation Failure" if i == 1 else "Exposes Clutter / Hail Collision")
        rounded_rect(ctx, cx + 24, cy + 252, cw - 48, 52, 10)
        ctx.set_source_rgba(*col, 0.18)
        ctx.fill()
        draw_text(ctx, tag, cx + cw / 2, cy + 286, size=19, color=col, bold=True, align="center")
        if cue_idx == i:
            draw_highlight_box(ctx, cx, cy, cw, 338, col, t)

    # Sync top plot panel highlight to active beat
    if cue_idx == 0:
        draw_highlight_box(ctx, 56, 90, 885, 455, BLUE, t)
    elif cue_idx == 1:
        draw_highlight_box(ctx, 979, 90, 885, 455, AMBER, t)
    elif cue_idx == 2:
        draw_highlight_box(ctx, 56, 90, 885, 455, PURPLE, t)


def scene_05_attenuation_ai(ctx: cairo.Context, t: float, dur: float, cue_idx: int) -> None:
    draw_image_in_card(
        ctx,
        "out/day4_v2/kfws_xband_v2_showdown.png",
        56,
        92,
        1210,
        812,
        "Improvement #1: PolarAttenuationUNet vs. Classical Hitschfeld-Bordan & ZPHI (KFWS X-Band)",
        accent=TEAL,
    )
    draw_card(ctx, 1294, 92, 570, 812, accent=TEAL)
    draw_text(ctx, "Physics-Constrained Recovery", 1324, 144, size=25, color=TEAL, bold=True)

    stats = [
        ("91.8%", "Severe >=40 dBZ Core Recovery", "vs. classical ZPHI failing in blind zones", TEAL),
        ("75.3%", "Below-MDS Blind-Zone Recovery", "ZPHI recovers 0.0% where signal hits noise", AMBER),
        ("1.18 dB", "Surviving-Gate RMSE", "0.000% severe false-alarm rate", BLUE),
    ]
    for i, (val, lbl, sub, col) in enumerate(stats):
        sy = 185 + i * 155
        rounded_rect(ctx, 1324, sy, 510, 132, 12)
        ctx.set_source_rgba(0.06, 0.09, 0.14, 0.92)
        ctx.fill_preserve()
        ctx.set_source_rgba(*col, 0.6)
        ctx.set_line_width(1.6)
        ctx.stroke()
        draw_text(ctx, val, 1348, sy + 56, size=38, color=col, bold=True)
        draw_text(ctx, lbl, 1348, sy + 90, size=19, color=WHITE, bold=True)
        draw_text(ctx, sub, 1348, sy + 116, size=16, color=MUTED)
        if (cue_idx == 1 and i in (0, 1)) or (cue_idx == 2 and i == 2):
            draw_highlight_box(ctx, 1324, sy, 510, 132, col, t, r=12)

    draw_text(ctx, "How it works:", 1324, 682, size=21, color=WHITE, bold=True)
    for j, line in enumerate([
        "• Predicts non-negative specific attenuation A_H >= 0",
        "• Integrates PIA_H = 2 ∫ A_H dr via Hillis-Steele",
        "• Monotonic, causal physics law prevents blow-up",
        "• Validated on real Furuno X-band & Ku-band!",
    ]):
        draw_text(ctx, line, 1324, 722 + j * 38, size=18, color=MUTED)

    if cue_idx == 0:
        draw_highlight_box(ctx, 1314, 650, 530, 232, TEAL, t, r=12)
    elif cue_idx == 1:
        draw_highlight_box(ctx, 56, 92, 1210, 812, TEAL, t)


def scene_06_furuno_kuband(ctx: cairo.Context, t: float, dur: float, cue_idx: int) -> None:
    """NEW: Dedicated Real-Hardware Furuno X-Band & Ku-Band Stress-Test Slide."""
    draw_image_in_card(
        ctx,
        "out/day4_real_xband/furuno_v3_convective_validation.png",
        56,
        92,
        890,
        580,
        "Real Hardware: Furuno WR-2100 X-Band Sim-to-Real Transfer",
        accent=TEAL,
    )
    draw_image_in_card(
        ctx,
        "out/day4_real_xband/kfws_kuband_benchmark.png",
        974,
        92,
        890,
        580,
        "Extreme Stress Test: 13.6 GHz Ku-Band (~3x Harsher Attenuation)",
        accent=AMBER,
    )

    draw_card(ctx, 56, 696, 1808, 210, accent=PURPLE)
    draw_text(ctx, "Sim-to-Real Hardware Validation & Frequency Stress Testing", 86, 742, size=24, color=PURPLE, bold=True)
    bullets = [
        ("Real Furuno X-Band (9.4 GHz):", "Zero-shot transfer to real operational Furuno WR-2100 echoes — recovers convective cores without S-band retraining."),
        ("Extreme Ku-Band (13.6 GHz):", "Rain attenuation is ~3x stronger than X-band, extinguishing wide storm swaths where classical ZPHI collapses."),
        ("Physics Law Generalizes:", "Because PIA_H = 2 ∫ A_H dr is hard-wired into the architecture, the model stays monotonic and stable across bands."),
    ]
    for i, (k, v) in enumerate(bullets):
        by = 786 + i * 38
        kw = draw_text(ctx, "•  " + k, 86, by, size=19, color=WHITE, bold=True)
        draw_text(ctx, v, 86 + kw + 14, by, size=19, color=MUTED)

    if cue_idx == 0:
        draw_highlight_box(ctx, 56, 92, 890, 580, TEAL, t)
    elif cue_idx >= 1:
        draw_highlight_box(ctx, 974, 92, 890, 580, AMBER, t)


def scene_07_clutter_ai(ctx: cairo.Context, t: float, dur: float, cue_idx: int) -> None:
    draw_image_in_card(
        ctx,
        "out/day4/kddc_clutter_ai_showdown.png",
        56,
        92,
        1040,
        812,
        "Improvement #2: Wind-Farm Clutter Excision Without Carving Out Hail/TDS (KDDC)",
        accent=BLUE,
    )
    draw_image_in_card(
        ctx,
        "out/day4/kddc_clutter_pareto_breakthrough.png",
        1124,
        92,
        740,
        510,
        "Breaking the Classical Pareto Frontier",
        accent=CORAL,
    )
    draw_card(ctx, 1124, 626, 740, 278, accent=TEAL)
    draw_text(ctx, "KDDC Real-Data Result (5 USGS Wind Farms)", 1150, 672, size=23, color=TEAL, bold=True)
    draw_text(ctx, "98.5% Wind-Turbine Clutter Excised", 1150, 728, size=30, color=WHITE, bold=True)
    draw_text(ctx, "Only 0.3% Severe Hail / Tornado Debris Loss", 1150, 774, size=26, color=AMBER, bold=True)
    draw_text(ctx, "2D polar spatial context separates stationary turbine rows from", 1150, 826, size=18, color=MUTED)
    draw_text(ctx, "supercell hook echoes even when single-gate ρ_hv overlaps.", 1150, 856, size=18, color=MUTED)

    if cue_idx == 0:
        draw_highlight_box(ctx, 1124, 92, 740, 510, CORAL, t)
    else:
        draw_highlight_box(ctx, 56, 92, 1040, 812, BLUE, t)
        draw_highlight_box(ctx, 1124, 626, 740, 278, TEAL, t)


def scene_08_e2e_and_kdyx(ctx: cairo.Context, t: float, dur: float, cue_idx: int) -> None:
    draw_image_in_card(
        ctx,
        "out/day5_pipeline/kddc_e2e_cascade.png",
        56,
        92,
        890,
        580,
        "Unified 2-Stage Pipeline: Clutter Excision -> Attenuation Recovery",
        accent=PURPLE,
    )
    draw_image_in_card(
        ctx,
        "out/day5_blind_kdyx/kdyx_blind_generalization.png",
        974,
        92,
        890,
        580,
        "Zero-Shot Blind Generalization: KDYX (2,064 Unseen USGS Turbines)",
        accent=TEAL,
    )

    draw_card(ctx, 56, 696, 1808, 210, accent=BLUE)
    draw_text(ctx, "Production-Ready AI + Physics Weather Radar Engine", 86, 742, size=24, color=BLUE, bold=True)
    bullets = [
        ("Coupled 2-Stage Cascade:", "Excises spinning wind turbines first so false clutter doesn't corrupt downstream PIA integration."),
        ("Zero-Shot Site Transfer:", "Trained without ever seeing KDYX (Abilene, TX), yet cleanly removes 2,064 real USGS turbines."),
        ("Edge Deployment:", "Opset-17 Hillis-Steele ONNX FP32/INT8 runs in milliseconds on CPU — pure software upgrade for existing radars."),
    ]
    for i, (k, v) in enumerate(bullets):
        by = 786 + i * 38
        draw_text(ctx, "•  " + k, 86, by, size=19, color=WHITE, bold=True)
        draw_text(ctx, v, 360, by, size=19, color=MUTED)

    if cue_idx == 0:
        draw_highlight_box(ctx, 56, 92, 890, 580, PURPLE, t)
    else:
        draw_highlight_box(ctx, 974, 92, 890, 580, TEAL, t)


# =============================================================================
# Scripts: Full Cut vs. ~70s Executive Cut
# =============================================================================

FULL_SCENES: list[dict] = [
    {
        "id": "01_intro",
        "chapter": "1. Project Overview",
        "fn": scene_01_intro,
        "extra_hold": 1.2,
        "cues": [
            "Welcome to weather-radar-dsp: a physics-grounded AI + DSP engine for modern weather radar.",
            "We'll walk through how dBZ maps are measured, how to read them, and how our pipeline improves them.",
        ],
    },
    {
        "id": "02_physical",
        "chapter": "2. Physical Measurement",
        "fn": scene_02_physical_measurement,
        "extra_hold": 1.4,
        "cues": [
            "Operational weather radars are tower-mounted, monostatic, pulsed Doppler systems like NEXRAD.",
            "They transmit ~750 kW short pulses rather than FMCW to reach 230–460 km without TX-to-RX leakage.",
            "Modern dishes send simultaneous H and V polarizations while sweeping 360° across elevation tilts.",
        ],
    },
    {
        "id": "03_dsp_eq",
        "chapter": "3. Digital Processing & Radar Equation",
        "fn": scene_03_dsp_and_radar_eq,
        "extra_hold": 1.6,
        "cues": [
            "Each range gate passes through a matched filter and a zero-Doppler GMAP clutter notch.",
            "Because rain fills the widening beam, received power falls as 1/R^2 instead of 1/R^4.",
            "After range and gas-loss correction, reflectivity Z = ΣD^6/V becomes dBZ = 10 log10(Z).",
            "Elevation tilts are never averaged: maps show either a single 0.5° base tilt or the vertical max.",
        ],
    },
    {
        "id": "04_read_plots",
        "chapter": "4. How to Read Radar Plots",
        "fn": scene_04_read_plots,
        "extra_hold": 1.6,
        "cues": [
            "S-band dBZ is the most common weather map because D^6 scaling immediately highlights storm intensity.",
            "At shorter X/Ku-band wavelengths, Z_obs loses power through rain, creating dark shadows and blind zones.",
            "Correlation coefficient ρ_hv stays >=0.97 in uniform rain, but drops <0.85 for both wind farms and hail.",
        ],
    },
    {
        "id": "05_attenuation",
        "chapter": "5. Improvement #1: Attenuation Recovery",
        "fn": scene_05_attenuation_ai,
        "extra_hold": 1.6,
        "cues": [
            "Our physics-constrained PolarAttenuationUNet predicts non-negative A_H and integrates PIA_H radially.",
            "On KFWS X-band, it recovers 91.8% of severe cores and 75.3% of below-MDS blind zones (vs. 0% ZPHI).",
            "It achieves 1.18 dB RMSE on surviving gates with 0.000% severe false alarms.",
        ],
    },
    {
        "id": "06_furuno_kuband",
        "chapter": "6. Real Furuno X-Band & Ku-Band Stress Test",
        "fn": scene_06_furuno_kuband,
        "extra_hold": 1.6,
        "cues": [
            "Zero-shot on real Furuno WR-2100 X-band hardware, our model recovers convective storm cores cleanly.",
            "Even at 13.6 GHz Ku-band (~3x harsher rain loss), the monotonic physics law prevents blow-up.",
        ],
    },
    {
        "id": "07_clutter",
        "chapter": "7. Improvement #2: Clutter Excision",
        "fn": scene_07_clutter_ai,
        "extra_hold": 1.5,
        "cues": [
            "Because spinning wind turbines and hail/tornado debris share low ρ_hv, naive filters carve out storms.",
            "PolarClutterUNet uses 2D polar context to excise 98.5% of KDDC turbine clutter with just 0.3% storm loss.",
        ],
    },
    {
        "id": "08_e2e",
        "chapter": "8. Unified 2-Stage Pipeline & Blind KDYX",
        "fn": scene_08_e2e_and_kdyx,
        "extra_hold": 1.6,
        "cues": [
            "Chaining both models into a 2-stage cascade removes clutter first, then recovers attenuated storms.",
            "Zero-shot on unseen KDYX, it cleanly suppresses 2,064 real USGS turbines and runs in ms via ONNX INT8.",
        ],
    },
]

EXEC_SCENES: list[dict] = [
    {
        "id": "01_intro",
        "chapter": "1. Project Overview",
        "fn": scene_01_intro,
        "extra_hold": 0.6,
        "cues": [
            "weather-radar-dsp: AI + Physics DSP that recovers vanished storms and removes wind-farm clutter.",
        ],
    },
    {
        "id": "02_physical",
        "chapter": "2. Physical Measurement",
        "fn": scene_02_physical_measurement,
        "extra_hold": 0.6,
        "cues": [
            "Tower-mounted monostatic pulsed radars sweep 360° in H & V polarization across 0.5°–19.5° elevation tilts.",
        ],
    },
    {
        "id": "03_dsp_eq",
        "chapter": "3. DSP & 1/R^2 Radar Equation",
        "fn": scene_03_dsp_and_radar_eq,
        "extra_hold": 0.7,
        "cues": [
            "Matched filtering, GMAP clutter notches, and 1/R^2 loss correction yield calibrated dBZ (never tilt-averaged).",
        ],
    },
    {
        "id": "04_read_plots",
        "chapter": "4. Reading dBZ, Z_obs & ρ_hv",
        "fn": scene_04_read_plots,
        "extra_hold": 0.7,
        "cues": [
            "dBZ maps storm intensity, Z_obs exposes X/Ku-band rain shadows, and ρ_hv flags both turbines and hail.",
        ],
    },
    {
        "id": "05_attenuation",
        "chapter": "5. Attenuation Recovery",
        "fn": scene_05_attenuation_ai,
        "extra_hold": 0.7,
        "cues": [
            "PolarAttenuationUNet recovers 91.8% of severe cores and 75.3% of below-MDS blind zones (vs. 0% ZPHI).",
        ],
    },
    {
        "id": "06_furuno_kuband",
        "chapter": "6. Furuno X-Band & Ku-Band",
        "fn": scene_06_furuno_kuband,
        "extra_hold": 0.7,
        "cues": [
            "Transfers zero-shot to real Furuno WR-2100 X-band hardware and holds stable at extreme 13.6 GHz Ku-band.",
        ],
    },
    {
        "id": "07_clutter",
        "chapter": "7. Wind-Farm Clutter Excision",
        "fn": scene_07_clutter_ai,
        "extra_hold": 0.7,
        "cues": [
            "PolarClutterUNet excises 98.5% of KDDC wind-turbine clutter while preserving 99.7% of severe hail & TDS.",
        ],
    },
    {
        "id": "08_e2e",
        "chapter": "8. 2-Stage Pipeline & Blind KDYX",
        "fn": scene_08_e2e_and_kdyx,
        "extra_hold": 0.8,
        "cues": [
            "Our ONNX INT8 2-stage cascade generalizes zero-shot to 2,064 unseen USGS turbines at KDYX in milliseconds.",
        ],
    },
]


def build_timeline(scenes: list[dict], chars_per_sec: float = 15.5) -> tuple[list[dict], list[dict], float]:
    scene_spans = []
    srt_entries = []
    t_cursor = 0.0
    for idx, sc in enumerate(scenes):
        sc_start = t_cursor
        cue_spans = []
        for c_idx, cue in enumerate(sc["cues"]):
            dur = max(2.6, len(cue) / chars_per_sec + 0.45)
            cue_spans.append((c_idx, t_cursor, t_cursor + dur, cue))
            srt_entries.append({"start": t_cursor, "end": t_cursor + dur, "text": cue})
            t_cursor += dur
        t_cursor += sc["extra_hold"]
        scene_spans.append({
            "idx": idx,
            "scene": sc,
            "start": sc_start,
            "end": t_cursor,
            "cues": cue_spans,
        })
    return scene_spans, srt_entries, t_cursor


def _fmt_srt_time(sec: float) -> str:
    ms = int(round(sec * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(entries: list[dict], path: Path) -> None:
    lines = []
    for i, e in enumerate(entries, 1):
        lines.append(str(i))
        lines.append(f"{_fmt_srt_time(e['start'])} --> {_fmt_srt_time(e['end'])}")
        lines.append("\n".join(wrap_caption(e["text"], max_chars=50)))
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


_TIMELINE_CACHE: tuple[list[dict], float, str] | None = None


def _init_worker(spans: list[dict], total_dur: float, badge: str) -> None:
    global _TIMELINE_CACHE
    _TIMELINE_CACHE = (spans, total_dur, badge)


def _render_frame(args: tuple[int, str]) -> str:
    frame_idx, out_path = args
    assert _TIMELINE_CACHE is not None
    spans, total_dur, badge = _TIMELINE_CACHE
    t_global = frame_idx / FPS

    active = spans[-1]
    for sp in spans:
        if sp["start"] <= t_global < sp["end"]:
            active = sp
            break

    sc = active["scene"]
    t_local = t_global - active["start"]
    dur = active["end"] - active["start"]

    cap_text = ""
    cue_idx = len(active["cues"]) - 1
    for ci, cs, ce, txt in active["cues"]:
        if cs <= t_global < ce:
            cap_text = txt
            cue_idx = ci
            break

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    draw_bg_and_chrome(
        ctx, sc["chapter"], active["idx"], len(spans), t_global / max(total_dur, 1e-6), badge=badge
    )
    sc["fn"](ctx, t_local, dur, cue_idx)
    draw_caption(ctx, cap_text)

    buf = np.frombuffer(surf.get_data(), dtype=np.uint8).reshape((H, W, 4))
    rgb = buf[:, :, [2, 1, 0]]
    Image.fromarray(rgb, mode="RGB").save(out_path, compress_level=1)
    return out_path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cut", choices=["full", "exec"], default="full")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    t0 = time.time()
    is_exec = args.cut == "exec"
    scenes = EXEC_SCENES if is_exec else FULL_SCENES
    cps = 16.5 if is_exec else 15.5
    badge = "Executive Cut" if is_exec else ""
    stem = "weather_radar_dsp_executive_cut" if is_exec else "weather_radar_dsp_explainer"

    spans, srt_entries, total_dur = build_timeline(scenes, chars_per_sec=cps)
    total_frames = int(math.ceil(total_dur * FPS))
    print(f"[{args.cut}] Timeline: {len(scenes)} scenes, {total_dur:.1f}s ({total_frames} frames @ {FPS}fps)")

    frames_dir = BUILD_DIR / f"frames_{args.cut}"
    qa_dir = BUILD_DIR / f"qa_{args.cut}"
    frames_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    _init_worker(spans, total_dur, badge)
    for sp in spans:
        mid_frame = int(((sp["start"] + sp["end"]) / 2) * FPS)
        _render_frame((mid_frame, str(qa_dir / f"qa_{sp['scene']['id']}.png")))

    srt_path = OUT_DIR / f"{stem}.srt"
    write_srt(srt_entries, srt_path)

    jobs = [(i, str(frames_dir / f"frame_{i:05d}.png")) for i in range(total_frames)]
    with Pool(processes=args.workers, initializer=_init_worker, initargs=(spans, total_dur, badge)) as pool:
        for idx, _ in enumerate(pool.imap_unordered(_render_frame, jobs, chunksize=8), 1):
            if idx % 500 == 0 or idx == total_frames:
                print(f"  [{args.cut}] Rendered {idx}/{total_frames} frames ({time.time() - t0:.1f}s)")

    mp4_path = OUT_DIR / f"{stem}.mp4"
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y",
        "-framerate", str(FPS),
        "-i", str(frames_dir / "frame_%05d.png"),
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-crf", "20",
        "-preset", "fast",
        "-movflags", "+faststart",
        "-an",
        str(mp4_path),
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    size_mb = mp4_path.stat().st_size / (1024 * 1024)
    print(f"[{args.cut}] Done! {mp4_path} ({size_mb:.2f} MB) in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
