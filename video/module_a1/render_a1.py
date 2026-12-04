#!/usr/bin/env python3
"""Parallel 1080p 30fps 3Blue1Brown-Style Captions-Only Renderer for Module A1.

Follows explainer-videos.md defaults:
- Video-only silent MP4 (no TTS / voice-over)
- Crisp burned-in <=2-line (~46 char/line) high-contrast captions in a dedicated
  safe scrim band (y=942..1018) that never overlaps plots, axes, or scrub bars
- Reading-speed timing (~15.5 chars/sec, >=2.2s/cue, extra hold on equations/plots)
- Matching standalone .srt sidecar

Usage:
  /gemini/zub1cg-dsp-lab/.venv/bin/python render_a1.py --qa
  /gemini/zub1cg-dsp-lab/.venv/bin/python render_a1.py --workers 18
"""

from __future__ import annotations
import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path
import re
import subprocess
import sys
import time

if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cairo
import imageio_ffmpeg
import numpy as np
from PIL import Image

from gfx_a1 import (
    W, H, BLUE, WHITE, MUTED, BG_CENTER, CAP_BG, CAP_FG,
    draw_background, draw_chrome, draw_text, rounded_rect,
    pre_render_equations, clamp, ramp,
)
from scenes_a1 import SCENE_MAP

# Clean written-caption script for all 10 beats (concise, precise technical notation)
BEATS: list[dict] = [
    {
        "id": "a1_01_intro",
        "chapter": 1,
        "chapter_title": "1. Why Storms Vanish at X-Band",
        "extra_hold": 1.2,
        "cues": [
            "Left: real NOAA S-band scan of a severe Dallas-Fort Worth bow echo.",
            "Right: the exact same storm viewed by a 9.4 GHz X-band radar.",
            "29.1% of severe >= 40 dBZ cores vanish behind a wall of rain.",
            "Module A1 derives physics.py & nexrad.py from first principles—then audits where our model breaks.",
        ],
    },
    {
        "id": "a1_02_mds_r2",
        "chapter": 1,
        "chapter_title": "1. Why Storms Vanish at X-Band",
        "extra_hold": 1.5,
        "cues": [
            "A single aircraft follows the classic 1/R^4 two-way radar equation.",
            "Weather is different: raindrops fill the entire widening radar beam.",
            "Illuminated volume V(R) grows as R^2, cancelling 1/R^4 down to 1/R^2.",
            "In dBZ, minimum detectable signal rises as +20 log10(R)—not +40.",
        ],
    },
    {
        "id": "a1_03_dualpol_drop",
        "chapter": 2,
        "chapter_title": "2. Dual-Pol Physics From EM Waves",
        "extra_hold": 1.5,
        "cues": [
            "Aerodynamic drag flattens falling raindrops into oblate hamburger buns.",
            "Z_H scales as D^6 in the Rayleigh regime, so big drops dominate dBZ.",
            "Z_DR = Z_H - Z_V measures shape: ~0 dB for spheres, +1 to +4 dB for flat drops.",
            "Because H traverses more dielectric water, H slows down—accumulating phase lag Φ_DP.",
        ],
    },
    {
        "id": "a1_04_rho_hv_fingerprints",
        "chapter": 2,
        "chapter_title": "2. Dual-Pol Physics From EM Waves",
        "extra_hold": 1.5,
        "cues": [
            "ρ_hv is the pulse-to-pulse correlation between H and V complex echoes.",
            "Uniform raindrops keep H and V locked in step: ρ_hv ≈ 0.97–0.995.",
            "Spinning wind turbines and tumbling tornado debris both shatter ρ_hv < 0.75.",
            "Collision: at a single gate, wind farms and tornado debris wear the exact same dual-pol mask!",
        ],
    },
    {
        "id": "a1_05_pia_chain",
        "chapter": 3,
        "chapter_title": "3. PIA, Z_DR Flip & Phase Immunity",
        "extra_hold": 1.6,
        "cues": [
            "S-band (2.8 GHz) passes through rain unattenuated, giving ground truth Z_S.",
            "Convert dBZ to linear Z = 10^(Z_S/10), then apply A_H = α_H · Z^β_H (dB/km).",
            "Integrate along the ray and multiply by 2 (round trip) for two-way PIA_H.",
            "Through 20 km of 50 dBZ rain at X-band: A_H = 1.08 dB/km → PIA_H = 43.0 dB!",
            "A 50 dBZ storm behind that slab drops to 7 dBZ—looking like light drizzle.",
        ],
    },
    {
        "id": "a1_06_zdr_flip_phidp",
        "chapter": 3,
        "chapter_title": "3. PIA, Z_DR Flip & Phase Immunity",
        "extra_hold": 1.5,
        "cues": [
            "Flat foreground drops absorb H faster than V (~14.5% of PIA_H at X-band).",
            "H loses 6.2 dB more than V, flipping true Z_DR = +2.5 dB down to −3.7 dB!",
            "Now watch the complex phasors: attenuation shrinks lengths, like a gain error.",
            "Shrinking a vector NEVER rotates its angle—so Φ_DP stays immune above noise.",
            "That exact phase invariant is the anchor ZPHI will exploit in Module A2.",
        ],
    },
    {
        "id": "a1_07_real_kfws_ray",
        "chapter": 3,
        "chapter_title": "3. PIA, Z_DR Flip & Phase Immunity",
        "extra_hold": 1.5,
        "cues": [
            "Live on real NOAA data: KFWS Ray 105 (52.7° az) slicing the Dallas bow echo.",
            "Blue is unattenuated S-band truth climbing past 55 dBZ from 40 to 90 km.",
            "X-band (amber) and Ku-band (red) crash straight through the dashed MDS floor.",
            "Once buried below MDS, no 1D gain multiplier can recover a storm from noise.",
        ],
    },
    {
        "id": "a1_08_split_cut",
        "chapter": 4,
        "chapter_title": "4. NEXRAD Split-Cut Physics",
        "extra_hold": 1.5,
        "cues": [
            "Why does nexrad.py pair TWO 0.5° sweeps? The Doppler dilemma: R_max · v_max = cλ / 8.",
            "Sweep 0 (low PRF): 467 km range + full dual-pol, but v_max = 8.51 m/s → vel OFF.",
            "Sweep 1 (high PRF, 18.5 s later): 31.3 m/s Nyquist, but 127 km range & dual-pol OFF.",
            "Hidden artifact: in 18.5 s, a 30 m/s storm advects ~555 m (>2 full range gates)!",
        ],
    },
    {
        "id": "a1_09_hostile_audit",
        "chapter": 5,
        "chapter_title": "5. Hostile-Reviewer Audit of physics.py",
        "extra_hold": 1.8,
        "cues": [
            "Hostile-reviewer audit: four real simplifications in our own physics.py.",
            "1. Missing Mie resonance at X/Ku-band (3.2 / 2.2 cm): intrinsic Z_X ≠ Z_S & δ_hv spikes.",
            "2. Line 84's | (Z >= 50) bypass lets 2,236 low-ρ_hv KDDC gates inject attenuation—including bright clutter.",
            "3. Fixed dp_ratio = 0.145 ignores how A_DP / A_H shifts with drop-size distribution.",
            "4. Additive dB noise + hard MDS cliff ignores linear I/Q noise floor bias near MDS.",
        ],
    },
    {
        "id": "a1_10_recap_challenge",
        "chapter": 5,
        "chapter_title": "5. Hostile-Reviewer Audit of physics.py",
        "extra_hold": 2.0,
        "cues": [
            "Module A1 locked: 1/R^2 MDS, dual-pol fingerprints, PIA vs Φ_DP, split-cut VCP, & 4 honest limits.",
            "Before Module A2 (Hitschfeld–Bordan vs ZPHI), test yourself cold on the 2 checks on the right!",
        ],
    },
]

_TIMELINE: dict = {}
_DATA: dict = {}
_EQ_DIR: Path = Path(".")
_BUILD_DIR: Path = Path(".")
_FPS: int = 30
_BG_SURF: cairo.ImageSurface | None = None


def wrap_two_lines(text: str, max_line: int = 48) -> list[str]:
    if len(text) <= max_line:
        return [text]
    words = text.split()
    best_i = len(words) // 2
    best_score = 10**9
    for i in range(1, len(words)):
        l1 = " ".join(words[:i])
        l2 = " ".join(words[i:])
        over = max(0, len(l1) - max_line) + max(0, len(l2) - max_line)
        score = over * 20 + abs(len(l1) - len(l2))
        if score < best_score:
            best_score = score
            best_i = i
    return [" ".join(words[:best_i]), " ".join(words[best_i:])]


def build_caption_timeline(out_json: Path, chars_per_sec: float = 15.5) -> dict:
    """Build reading-speed-paced beat + cue timeline (no TTS)."""
    t_cur = 0.8
    beats_out = []
    for idx, b in enumerate(BEATS):
        b_start = t_cur
        cue_entries = []
        for ci, raw_cue in enumerate(b["cues"]):
            dur = max(2.4, len(raw_cue) / chars_per_sec + 0.55)
            if ci == len(b["cues"]) - 1:
                dur += b.get("extra_hold", 1.0)
            cue_entries.append({
                "start": round(t_cur, 4),
                "end": round(t_cur + dur - 0.15, 4),
                "text": raw_cue,
                "lines": wrap_two_lines(raw_cue, max_line=48),
            })
            t_cur += dur
        b_end = t_cur + 0.35
        t_cur = b_end
        beats_out.append({
            "index": idx,
            "id": b["id"],
            "chapter": b["chapter"],
            "chapter_title": b["chapter_title"],
            "start": round(b_start, 4),
            "end": round(b_end, 4),
            "cues": cue_entries,
        })
        print(f"  [{idx:02d}] {b['id']:26s} | {b_end - b_start:5.1f}s ({len(cue_entries)} cues) -> [{b_start:5.1f}s .. {b_end:5.1f}s]")

    total_sec = round(t_cur + 1.5, 4)
    meta = {"mode": "captions_only_silent", "chars_per_sec": chars_per_sec, "total_sec": total_sec, "beats": beats_out}
    out_json.write_text(json.dumps(meta, indent=2))
    print(f"Timeline built: {total_sec:.1f}s ({total_sec/60:.2f} min), {sum(len(b['cues']) for b in beats_out)} cues")
    return meta


def write_srt(meta: dict, out_srt: Path) -> None:
    def fmt_ts(sec: float) -> str:
        ms = int(round(max(0.0, sec) * 1000))
        hh = ms // 3_600_000
        mm = (ms % 3_600_000) // 60_000
        ss = (ms % 60_000) // 1000
        rem = ms % 1000
        return f"{hh:02d}:{mm:02d}:{ss:02d},{rem:03d}"

    blocks = []
    idx = 1
    for b in meta["beats"]:
        for c in b["cues"]:
            blocks.append(f"{idx}\n{fmt_ts(c['start'])} --> {fmt_ts(c['end'])}\n" + "\n".join(c["lines"]) + "\n")
            idx += 1
    out_srt.write_text("\n".join(blocks))
    print(f"SRT sidecar saved -> {out_srt} ({idx - 1} cues)")


def _init_worker(timeline_path: str, data_path: str, eq_dir: str, build_dir: str, fps: int) -> None:
    global _TIMELINE, _DATA, _EQ_DIR, _BUILD_DIR, _FPS, _BG_SURF
    _TIMELINE = json.loads(Path(timeline_path).read_text())
    _DATA = json.loads(Path(data_path).read_text())
    _EQ_DIR = Path(eq_dir)
    _BUILD_DIR = Path(build_dir)
    _FPS = fps
    _BG_SURF = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    bg_ctx = cairo.Context(_BG_SURF)
    draw_background(bg_ctx)
    _BG_SURF.flush()


def _find_beat(t: float, beats: list[dict]) -> tuple[dict, float]:
    if t < beats[0]["start"]:
        return beats[0], 0.0
    for b in beats:
        if b["start"] <= t < b["end"]:
            u = clamp((t - b["start"]) / max(b["end"] - b["start"], 1e-6))
            return b, u
    return beats[-1], 1.0


def _draw_burned_caption(ctx: cairo.Context, beat: dict, t: float) -> None:
    """Draw <=2-line high-contrast caption in dedicated safe zone y=940..1016 (above bottom chrome)."""
    active = None
    for c in beat["cues"]:
        if c["start"] <= t <= c["end"]:
            active = c
            break
    if active is None:
        return
    a_in = ramp(t - active["start"], 0.0, 0.22)
    a_out = ramp(active["end"] - t, 0.0, 0.20)
    alpha = min(a_in, a_out)
    if alpha <= 0.01:
        return

    lines = active["lines"]
    font_size = 24.0
    ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(font_size)
    max_w = max(ctx.text_extents(ln).width for ln in lines)
    pill_w = min(W - 140.0, max_w + 56.0)
    pill_h = 46.0 if len(lines) == 1 else 76.0
    px = (W - pill_w) * 0.5
    py = 978.0 - pill_h * 0.5  # centered cleanly in y=940..1016, zero overlap with content (<=928) or chrome (>=1030)!

    rounded_rect(ctx, px, py, pill_w, pill_h, 14.0)
    ctx.set_source_rgba(CAP_BG[0], CAP_BG[1], CAP_BG[2], 0.93 * alpha)
    ctx.fill_preserve()
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.70 * alpha)
    ctx.set_line_width(1.8)
    ctx.stroke()

    if len(lines) == 1:
        draw_text(ctx, lines[0], W * 0.5, py + 31.0, size=font_size, color=CAP_FG, alpha=alpha, align="center", bold=True, family="DejaVu Sans")
    else:
        draw_text(ctx, lines[0], W * 0.5, py + 30.0, size=font_size, color=CAP_FG, alpha=alpha, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, lines[1], W * 0.5, py + 61.0, size=font_size, color=CAP_FG, alpha=alpha, align="center", bold=True, family="DejaVu Sans")


def _render_single_frame_bgra(frame_idx: int) -> bytes:
    t = frame_idx / float(_FPS)
    total_sec = _TIMELINE["total_sec"]
    beats = _TIMELINE["beats"]
    beat, u = _find_beat(t, beats)

    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, W, H)
    ctx = cairo.Context(surf)
    if _BG_SURF is not None:
        ctx.set_source_surface(_BG_SURF, 0, 0)
        ctx.paint()
    else:
        draw_background(ctx)

    # Render scene slightly scaled vertically into y=0..926 so the bottom caption band (y=940..1016)
    # has a 100% dedicated, zero-overlap safe margin on every single beat!
    ctx.save()
    ctx.translate(W * 0.5, 0.0)
    ctx.scale(0.945, 0.935)
    ctx.translate(-W * 0.5, -6.0)
    fn = SCENE_MAP[beat["id"]]
    fn(ctx, u, t, _EQ_DIR, _DATA, _BUILD_DIR)
    ctx.restore()

    fade = 1.0
    if frame_idx < int(0.6 * _FPS):
        fade = ramp(t, 0.0, 0.6)
    elif t > total_sec - 1.2:
        fade = 1.0 - ramp(t, total_sec - 1.2, total_sec - 0.15)
    else:
        dt_in = t - beat["start"]
        dt_out = beat["end"] - t
        if beat["index"] > 0 and dt_in < 0.28:
            fade = min(fade, ramp(dt_in, 0.0, 0.28))
        if beat["index"] < len(beats) - 1 and dt_out < 0.28:
            fade = min(fade, ramp(dt_out, 0.0, 0.28))

    if fade < 0.999:
        ctx.set_source_rgba(BG_CENTER[0], BG_CENTER[1], BG_CENTER[2], 1.0 - fade)
        ctx.rectangle(0, 0, W, H)
        ctx.fill()

    _draw_burned_caption(ctx, beat, t)
    draw_chrome(ctx, beat["chapter_title"], t / max(total_sec, 1e-6))
    surf.flush()
    return bytes(surf.get_data())


def _render_chunk_mp4(args: tuple[int, int, int, str, str, str, str, int, str]) -> str:
    chunk_id, f0, f1, timeline_path, data_path, eq_dir, build_dir, fps, out_chunk = args
    _init_worker(timeline_path, data_path, eq_dir, build_dir, fps)
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg_exe, "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-pix_fmt", "bgra", "-s", f"{W}x{H}", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-threads", "1",
        "-pix_fmt", "yuv420p",
        out_chunk,
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    assert proc.stdin is not None
    for fi in range(f0, f1):
        proc.stdin.write(_render_single_frame_bgra(fi))
    proc.stdin.close()
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Chunk {chunk_id} ffmpeg failed with rc={rc}")
    print(f"  [chunk {chunk_id:02d}] done ({f1 - f0} frames)", flush=True)
    return out_chunk


def render_qa_sheet(timeline_path: Path, data_path: Path, eq_dir: Path, build_dir: Path, out_png: Path) -> None:
    _init_worker(str(timeline_path), str(data_path), str(eq_dir), str(build_dir), 30)
    beats = _TIMELINE["beats"]
    tiles = []
    for b in beats:
        # Sample right inside the final cue so both full scene AND burned-in caption pill are visible!
        last_c = b["cues"][-1]
        t_sample = 0.5 * (last_c["start"] + last_c["end"])
        fi = int(round(t_sample * 30))
        bgra = np.frombuffer(_render_single_frame_bgra(fi), dtype=np.uint8).reshape((H, W, 4))
        rgb = bgra[:, :, [2, 1, 0]]
        tiles.append(Image.fromarray(rgb).resize((640, 360), Image.Resampling.LANCZOS))

    cols = 2
    rows = int(math.ceil(len(tiles) / float(cols)))
    sheet = Image.new("RGB", (640 * cols, 360 * rows))
    for i, im in enumerate(tiles):
        sheet.paste(im, ((i % cols) * 640, (i // cols) * 360))
    sheet.save(str(out_png))
    print(f"QA Contact Sheet saved -> {out_png} ({sheet.size[0]}x{sheet.size[1]}, {len(tiles)} beats)")


def render_full_video(
    timeline_path: Path, data_path: Path, eq_dir: Path, build_dir: Path, out_mp4: Path, out_srt: Path, fps: int = 30, workers: int = 18
) -> None:
    t0 = time.time()
    meta = json.loads(timeline_path.read_text())
    write_srt(meta, out_srt)

    total_sec = meta["total_sec"]
    total_frames = int(math.ceil(total_sec * fps))
    chunks_dir = build_dir / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    for old_c in chunks_dir.glob("chunk_*.mp4"):
        old_c.unlink()

    n_chunks = workers
    step = int(math.ceil(total_frames / float(n_chunks)))
    jobs = []
    for cid in range(n_chunks):
        f0 = cid * step
        f1 = min(total_frames, (cid + 1) * step)
        if f0 >= f1:
            continue
        out_c = str(chunks_dir / f"chunk_{cid:02d}.mp4")
        jobs.append((cid, f0, f1, str(timeline_path), str(data_path), str(eq_dir), str(build_dir), fps, out_c))

    print(f"Rendering {total_frames} frames ({total_sec:.1f}s @ {fps}fps, {W}x{H}, silent captions-only) across {len(jobs)} CPU workers...")
    with Pool(processes=len(jobs)) as pool:
        chunk_files = pool.map(_render_chunk_mp4, jobs)

    concat_txt = chunks_dir / "concat.txt"
    concat_txt.write_text("\n".join(f"file '{Path(cf).resolve()}'" for cf in chunk_files) + "\n")
    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    subprocess.check_call([
        ffmpeg_exe, "-y", "-loglevel", "warning",
        "-f", "concat", "-safe", "0", "-i", str(concat_txt),
        "-c:v", "copy",
        "-an",
        "-movflags", "+faststart",
        str(out_mp4),
    ])
    elapsed = time.time() - t0
    size_mb = out_mp4.stat().st_size / (1024 * 1024)
    print(f"SUCCESS: Rendered silent captions-only {out_mp4} ({size_mb:.1f} MB, {total_sec/60:.2f} min) in {elapsed:.1f} s!")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--qa", action="store_true", help="Render 10-beat visual QA contact sheet")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--workers", type=int, default=18)
    args = ap.parse_args()

    vid_dir = Path(__file__).resolve().parent
    build_dir = vid_dir / "build"
    build_dir.mkdir(parents=True, exist_ok=True)
    timeline_path = build_dir / "timeline.json"
    data_path = build_dir / "a1_data.json"
    eq_dir = build_dir / "eq_cache"

    print("Building reading-speed caption timeline (no TTS)...")
    build_caption_timeline(timeline_path)

    print("Pre-rendering Computer Modern LaTeX equations...")
    pre_render_equations(eq_dir)

    if args.qa:
        render_qa_sheet(timeline_path, data_path, eq_dir, build_dir, build_dir / "qa_sheet.png")
    else:
        render_full_video(
            timeline_path, data_path, eq_dir, build_dir,
            vid_dir / "module_a1_forward_physics.mp4",
            vid_dir / "module_a1_forward_physics.srt",
            fps=args.fps, workers=args.workers,
        )


if __name__ == "__main__":
    main()
