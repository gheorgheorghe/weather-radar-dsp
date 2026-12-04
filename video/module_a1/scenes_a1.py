"""All 10 3Blue1Brown-style animated scenes for Module A1 (Weather Radar Forward Physics)."""

from __future__ import annotations
import math
from pathlib import Path
import cairo
import numpy as np

from gfx_a1 import (
    W, H, BLUE, TEAL, YELLOW, GOLD, GREEN, RED, PURPLE, WHITE, MUTED,
    CARD_LINE, CARD_BG, INNER_BG, DANGER_BG, WARN_BG, OK_BG,
    clamp, smooth, ramp, lerp, rounded_rect, draw_card, draw_text, draw_wrapped,
    draw_header, draw_arrow, draw_png_card, PlotBox, draw_eq,
)


def _draw_sin_wave(
    ctx: cairo.Context,
    x0: float,
    x1: float,
    cy: float,
    amp: float,
    k_cycles: float,
    phase: float,
    color,
    lw: float = 3.0,
    alpha: float = 1.0,
    dash=None,
) -> None:
    if alpha <= 0.005:
        return
    ctx.save()
    if dash:
        ctx.set_dash(dash)
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.set_line_width(lw)
    n = 140
    for i in range(n + 1):
        f = i / float(n)
        px = lerp(x0, x1, f)
        py = cy + amp * math.sin(2.0 * math.pi * k_cycles * f - phase)
        if i == 0:
            ctx.move_to(px, py)
        else:
            ctx.line_to(px, py)
    ctx.stroke()
    ctx.restore()


# ==============================================================================
# BEAT 1: INTRO — REAL KFWS S-BAND VS X-BAND
# ==============================================================================
def scene_a1_01_intro(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "Module A1: Dual-Pol Forward Physics & NEXRAD Ingestion",
        "From raw NOAA Level-II volumes to X/Ku-band rain extinction — derived from first principles",
        alpha=ramp(u, 0.0, 0.14),
        accent=BLUE,
    )

    a_left = ramp(u, 0.06, 0.24)
    draw_png_card(
        ctx, build_dir / "ppi_kfws_s.png",
        90, 175, 570, 560, stroke_col=BLUE, alpha=a_left,
        caption="NOAA KFWS (2.8 GHz S-Band) — Unattenuated Ground Truth", glow=True,
    )

    a_arr = ramp(u, 0.22, 0.38)
    draw_arrow(ctx, 680, 445, 795, 445, color=YELLOW, lw=5.0, alpha=a_arr, frac=a_arr, head=18, glow=True)
    draw_text(ctx, "9.4 GHz", 738, 422, size=20, color=YELLOW, alpha=a_arr, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "physics.py", 738, 480, size=18, color=MUTED, alpha=a_arr, align="center", family="DejaVu Sans Mono")

    a_right = ramp(u, 0.28, 0.48)
    draw_png_card(
        ctx, build_dir / "ppi_kfws_x.png",
        815, 175, 570, 560, stroke_col=RED, alpha=a_right,
        caption="Forward X-Band (9.4 GHz) — Severe Cores Extinguished", glow=True,
    )

    # Right stats card
    a_stat = ramp(u, 0.45, 0.68)
    draw_card(ctx, 1420, 175, 415, 560, stroke_col=GOLD, alpha=a_stat, r=16, lw=2.0)
    draw_text(ctx, "REAL KFWS BOW ECHO", 1450, 224, size=22, color=GOLD, alpha=a_stat, bold=True, family="DejaVu Sans")
    draw_text(ctx, "2024-05-28  •  0.48° Elev", 1450, 256, size=18, color=MUTED, alpha=a_stat, family="DejaVu Sans")

    sev_ext = data["kfws_sev_ext_x"]
    sev_tot = max(data["kfws_sev_tot"], 1)
    pct_ext = 100.0 * sev_ext / sev_tot
    metrics = [
        ("Severe ≥ 40 dBZ Blind", f"{pct_ext:.1f}%", RED, f"{sev_ext:,} / {sev_tot:,} gates below MDS"),
        ("Peak Two-Way PIA (X)", "148 dB", YELLOW, "Ray 105 (52.7° az) bow echo"),
        ("Goal of Module A1", "5 Pillars", BLUE, "MDS, Dual-Pol, PIA, Split-Cut, Audit"),
    ]
    yy = 310
    for lbl, val, col, sub in metrics:
        draw_card(ctx, 1445, yy, 365, 120, stroke_col=col, fill_col=INNER_BG, alpha=a_stat, r=12, lw=1.6)
        draw_text(ctx, lbl, 1465, yy + 32, size=17, color=MUTED, alpha=a_stat, family="DejaVu Sans", bold=True)
        draw_text(ctx, val, 1465, yy + 74, size=36, color=col, alpha=a_stat, bold=True, family="DejaVu Sans")
        draw_text(ctx, sub, 1465, yy + 104, size=15, color=WHITE, alpha=0.85 * a_stat, family="DejaVu Sans")
        yy += 140

    # Bottom roadmap bar
    a_road = ramp(u, 0.65, 0.88)
    draw_card(ctx, 90, 765, 1745, 215, stroke_col=CARD_LINE, alpha=a_road, r=16)
    draw_text(ctx, "WHAT WE WILL DERIVE & AUDIT IN MODULE A1", 125, 808, size=20, color=BLUE, alpha=a_road, bold=True, family="DejaVu Sans")
    steps = [
        ("1. Volume Radar Eq.", "Why MDS ~ +20 log10(R)", BLUE),
        ("2. Dual-Pol EM", "Z_H, Z_DR, ρ_hv, Φ_DP", TEAL),
        ("3. PIA & Z_DR Flip", "Round-trip loss vs phase", YELLOW),
        ("4. Split-Cut VCP", "R_max · v_max = cλ / 8", GOLD),
        ("5. Hostile Audit", "4 real bugs/limits in code", RED),
    ]
    sx = 125
    for title_s, sub_s, col_s in steps:
        draw_card(ctx, sx, 830, 315, 122, stroke_col=col_s, fill_col=INNER_BG, alpha=a_road, r=12, lw=1.6)
        draw_text(ctx, title_s, sx + 18, 874, size=21, color=col_s, alpha=a_road, bold=True, family="DejaVu Sans")
        draw_text(ctx, sub_s, sx + 18, 916, size=17, color=WHITE, alpha=0.9 * a_road, family="DejaVu Sans")
        sx += 340


# ==============================================================================
# BEAT 2: RADAR EQUATION & +20 LOG10(R) MDS SCALING
# ==============================================================================
def scene_a1_02_mds_r2(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "1. Why Distributed Weather Obeys 1/R², Not 1/R⁴",
        "Point target vs. beam-filled rain resolution volume V(R)",
        alpha=ramp(u, 0.0, 0.14),
        accent=YELLOW,
    )

    # Left-top: Animated expanding radar beam cone
    a_cone = ramp(u, 0.05, 0.22)
    draw_card(ctx, 70, 175, 860, 440, stroke_col=CARD_LINE, fill_col=INNER_BG, alpha=a_cone, r=16)
    draw_text(ctx, "Beam-Filled Volume Growth With Range R", 100, 218, size=22, color=WHITE, alpha=a_cone, bold=True, family="DejaVu Sans")

    ox, oy = 145.0, 415.0
    cone_len = 710.0
    half_ang = 0.23
    # Cone wedge fill
    ctx.save()
    ctx.move_to(ox, oy)
    ctx.line_to(ox + cone_len * math.cos(-half_ang), oy + cone_len * math.sin(-half_ang))
    ctx.line_to(ox + cone_len * math.cos(half_ang), oy + cone_len * math.sin(half_ang))
    ctx.close_path()
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.12 * a_cone)
    ctx.fill()
    ctx.restore()

    # Cone border rays
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.65 * a_cone)
    ctx.set_line_width(2.0)
    for sgn in (-1, 1):
        ctx.move_to(ox, oy)
        ctx.line_to(ox + cone_len * math.cos(sgn * half_ang), oy + cone_len * math.sin(sgn * half_ang))
        ctx.stroke()

    # Radar dish icon
    ctx.new_path()
    ctx.set_source_rgba(WHITE[0], WHITE[1], WHITE[2], 0.9 * a_cone)
    ctx.arc(ox - 12, oy, 26, -0.9, 0.9)
    ctx.set_line_width(4.5)
    ctx.stroke()
    draw_text(ctx, "Radar", ox - 18, oy + 52, size=16, color=MUTED, alpha=a_cone, align="center", family="DejaVu Sans")

    # Animated range gate shell sliding outward smoothly!
    r_frac = 0.22 + 0.66 * (0.5 - 0.5 * math.cos(min(1.0, ramp(u, 0.22, 0.85)) * math.pi))
    r_px = cone_len * r_frac
    dr_px = 52.0
    ctx.save()
    ctx.arc(ox, oy, r_px + dr_px, -half_ang, half_ang)
    ctx.arc_negative(ox, oy, r_px, half_ang, -half_ang)
    ctx.close_path()
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.28 * a_cone)
    ctx.fill_preserve()
    ctx.set_source_rgba(YELLOW[0], YELLOW[1], YELLOW[2], 0.92 * a_cone)
    ctx.set_line_width(2.6)
    ctx.stroke()
    ctx.restore()

    # Animated raindrops inside the active shell (more drops visible as shell area grows!)
    rng_det = np.random.default_rng(7)
    for k in range(38):
        rf = rng_det.uniform(0.08, 0.92)
        af = rng_det.uniform(-0.88, 0.88)
        rr = r_px + rf * dr_px
        aa = af * half_ang
        dx = ox + rr * math.cos(aa)
        dy = oy + rr * math.sin(aa) + 4.0 * math.sin(t * 4.0 + k)
        ctx.set_source_rgba(TEAL[0], TEAL[1], TEAL[2], 0.88 * a_cone)
        ctx.save()
        ctx.translate(dx, dy)
        ctx.scale(1.3, 0.85)
        ctx.arc(0, 0, 3.8, 0, 2 * math.pi)
        ctx.fill()
        ctx.restore()

    # Annotate shell thickness c*tau/2 and width R*theta
    draw_text(ctx, "cτ / 2", ox + r_px + dr_px * 0.5, oy - (r_px + 20) * math.sin(half_ang) - 18, size=17, color=YELLOW, alpha=a_cone, align="center", bold=True, family="DejaVu Sans")
    r_km_disp = 15.0 + 105.0 * r_frac
    draw_text(ctx, f"Range R = {r_km_disp:.0f} km   →   Cross-section ∝ R²", ox + 360, 588, size=19, color=TEAL, alpha=a_cone, align="center", bold=True, family="DejaVu Sans")

    # Left-bottom: Equations
    a_eq1 = ramp(u, 0.35, 0.58)
    draw_eq(ctx, eq_dir, "radar_vol", 500, 710, scale=0.58, reveal=a_eq1, alpha=a_eq1, boxed=True, box_col=BLUE, max_w=800)

    a_eq2 = ramp(u, 0.58, 0.80)
    draw_eq(ctx, eq_dir, "mds_eq", 500, 885, scale=0.56, reveal=a_eq2, alpha=a_eq2, boxed=True, box_col=YELLOW, max_w=800)

    # Right half: Plot comparing +20 log10(R) vs +40 log10(R)
    a_plot = ramp(u, 0.25, 0.45)
    pb = PlotBox(
        975, 175, 875, 800,
        xlim=(1.0, 130.0), ylim=(-35.0, 60.0),
        title="Minimum Detectable Signal MDS(R) at X-Band (MDS_1km = -32 dBZ)",
        xlabel="Range R (km)", ylabel="Minimum Detectable Signal (dBZ)",
    )
    pb.draw_axes(ctx, alpha=a_plot, xticks=[1, 25, 50, 75, 100, 125], yticks=[-30, -10, 10, 30, 50])

    rs = np.linspace(1.0, 130.0, 200)
    mds_r2 = -32.0 + 20.0 * np.log10(rs)
    mds_r4 = -32.0 + 40.0 * np.log10(rs)

    f_r4 = ramp(u, 0.30, 0.60)
    pb.draw_curve(ctx, rs, mds_r4, color=RED, lw=3.0, frac=f_r4, alpha=0.88, dash=[10.0, 8.0])

    f_r2 = ramp(u, 0.48, 0.85)
    pb.draw_curve(ctx, rs, mds_r2, color=YELLOW, lw=4.2, frac=f_r2, alpha=1.0, glow=True)
    pb.fill_below(ctx, rs, mds_r2, color=YELLOW, alpha=0.10 * f_r2, frac=f_r2)

    # Labels inside plot
    if f_r4 > 0.7:
        px4, py4 = pb.map_pt(56, 39)
        draw_text(ctx, "Point Target: +40 log10(R)", px4, py4, size=19, color=RED, alpha=ramp(u, 0.50, 0.68), bold=True, family="DejaVu Sans")
        draw_text(ctx, "(1/R⁴ — wrong for rain!)", px4, py4 + 26, size=16, color=MUTED, alpha=ramp(u, 0.50, 0.68), family="DejaVu Sans")
    if f_r2 > 0.7:
        px2, py2 = pb.map_pt(55, 22)
        draw_text(ctx, "Weather Volume: +20 log10(R)", px2, py2, size=20, color=YELLOW, alpha=ramp(u, 0.65, 0.85), bold=True, family="DejaVu Sans")
        draw_text(ctx, "At 100 km: -32 + 40 = +8 dBZ", px2, py2 + 28, size=17, color=WHITE, alpha=ramp(u, 0.65, 0.85), family="DejaVu Sans Mono")
        px_b, py_b = pb.map_pt(55, -22)
        draw_text(ctx, "BELOW NOISE FLOOR (BLIND)", px_b, py_b, size=17, color=GOLD, alpha=0.85 * ramp(u, 0.72, 0.90), bold=True, family="DejaVu Sans")


# ==============================================================================
# BEAT 3: DUAL-POL OBSERVABLES FROM OBLATE RAINDROP EM PHYSICS
# ==============================================================================
def scene_a1_03_dualpol_drop(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "2. Dual-Pol Physics: Why Raindrops Act Like Tiny Antennas",
        "Simultaneous Horizontal (H) & Vertical (V) waves hitting an oblate drop",
        alpha=ramp(u, 0.0, 0.14),
        accent=BLUE,
    )

    # Left top: Animated oblate raindrop + H/V waves
    a_vis = ramp(u, 0.05, 0.22)
    draw_card(ctx, 70, 175, 820, 480, stroke_col=CARD_LINE, fill_col=INNER_BG, alpha=a_vis, r=16)
    draw_text(ctx, "Aerodynamic Drag Flattens Large Raindrops (D ≈ 3–6 mm)", 480, 216, size=20, color=WHITE, alpha=a_vis, align="center", bold=True, family="DejaVu Sans")

    # Incoming H wave (BLUE) & V wave (GOLD)
    phase = t * 5.0
    _draw_sin_wave(ctx, 105, 365, 365, 34, 3.0, phase, BLUE, lw=3.6, alpha=a_vis)
    _draw_sin_wave(ctx, 105, 365, 485, 24, 3.0, phase, GOLD, lw=3.2, alpha=a_vis, dash=[8.0, 5.0])
    draw_text(ctx, "H-pol (E_H)", 115, 315, size=19, color=BLUE, alpha=a_vis, bold=True, family="DejaVu Sans")
    draw_text(ctx, "V-pol (E_V)", 115, 535, size=19, color=GOLD, alpha=a_vis, bold=True, family="DejaVu Sans")

    # Oblate "hamburger bun" raindrop at (490, 425)
    dcx, dcy = 490.0, 425.0
    wobble = 1.0 + 0.03 * math.sin(t * 3.5)
    ctx.save()
    ctx.translate(dcx, dcy)
    ctx.scale(1.45 * wobble, 0.82 / wobble)
    pat = cairo.RadialGradient(-18, -18, 12, 0, 0, 95)
    pat.add_color_stop_rgba(0.0, 0.60, 0.90, 1.0, 0.92 * a_vis)
    pat.add_color_stop_rgba(0.65, BLUE[0], BLUE[1], BLUE[2], 0.72 * a_vis)
    pat.add_color_stop_rgba(1.0, 0.12, 0.35, 0.60, 0.90 * a_vis)
    ctx.set_source(pat)
    ctx.arc(0, 0, 76, 0, 2 * math.pi)
    ctx.fill_preserve()
    ctx.set_source_rgba(WHITE[0], WHITE[1], WHITE[2], 0.75 * a_vis)
    ctx.set_line_width(2.5)
    ctx.stroke()
    ctx.restore()

    # Dimension callouts on drop
    draw_arrow(ctx, dcx - 108, dcy + 88, dcx + 108, dcy + 88, color=BLUE, lw=2.4, alpha=a_vis, head=10)
    draw_text(ctx, "Wider H axis → Stronger Z_H + Slower H wave", dcx - 45, dcy + 120, size=16, color=BLUE, alpha=a_vis, align="center", bold=True, family="DejaVu Sans")
    draw_arrow(ctx, dcx + 124, dcy - 62, dcx + 124, dcy + 62, color=GOLD, lw=2.4, alpha=a_vis, head=10)
    draw_text(ctx, "Thin V", dcx + 136, dcy + 6, size=16, color=GOLD, alpha=a_vis, bold=True, family="DejaVu Sans")

    # Transmitted waves showing H phase lag (Phi_DP)
    a_phi = ramp(u, 0.55, 0.78)
    _draw_sin_wave(ctx, 665, 865, 365, 24, 2.2, phase - 1.15, BLUE, lw=3.4, alpha=a_phi)
    _draw_sin_wave(ctx, 665, 865, 485, 22, 2.2, phase, GOLD, lw=3.0, alpha=a_phi, dash=[8.0, 5.0])
    draw_text(ctx, "H lags V by Φ_DP!", 765, 315, size=18, color=YELLOW, alpha=a_phi, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "Dielectric delay", 780, 548, size=16, color=MUTED, alpha=a_phi, align="center", family="DejaVu Sans")

    # Bottom-left equations
    a_e1 = ramp(u, 0.25, 0.45)
    draw_eq(ctx, eq_dir, "z_zdr", 480, 745, scale=0.52, reveal=a_e1, alpha=a_e1, boxed=True, box_col=BLUE, max_w=800)
    a_e2 = ramp(u, 0.62, 0.84)
    draw_eq(ctx, eq_dir, "phi_dp_eq", 480, 895, scale=0.52, reveal=a_e2, alpha=a_e2, boxed=True, box_col=YELLOW, max_w=800)

    # Right half: 3 stacked observable cards
    cards = [
        (0.18, "Z_H  —  Horizontal Reflectivity (dBZ)", BLUE,
         "In the Rayleigh regime (D ≪ λ), RCS scales as D⁶. One 5 mm drop reflects as much power as 15,625 one-millimeter drops—so large drops and hail completely dominate dBZ."),
        (0.42, "Z_DR = Z_H − Z_V  —  Mean Target Shape (dB)", GOLD,
         "Tiny spherical drops (D < 1 mm) reflect H and V equally → Z_DR ≈ 0 dB. Large flattened drops reflect H stronger than V → Z_DR = +1 to +4 dB. Tumbling hail → ~0 dB."),
        (0.68, "Φ_DP & K_DP  —  Differential Propagation Phase", YELLOW,
         "Because the H E-field traverses more liquid water per drop, H travels slightly slower than V. The accumulated round-trip lag Φ_DP (deg) and slope K_DP (deg/km) measure liquid water directly."),
    ]
    cy = 175
    for t0, title_c, col_c, body_c in cards:
        ac = ramp(u, t0, t0 + 0.18)
        draw_card(ctx, 930, cy, 920, 245, stroke_col=col_c, alpha=ac, r=16, lw=2.2, glow=(ac > 0.8))
        draw_text(ctx, title_c, 962, cy + 48, size=25, color=col_c, alpha=ac, bold=True, family="DejaVu Sans")
        draw_wrapped(ctx, body_c, 962, cy + 92, 855, size=21, line_h=33, color=WHITE, alpha=0.93 * ac)
        cy += 275


# ==============================================================================
# BEAT 4: RHO_HV & THE WIND-FARM VS TORNADO-DEBRIS COLLISION
# ==============================================================================
def scene_a1_04_rho_hv_fingerprints(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "2b. Copolar Correlation ρ_hv & The KDDC Clutter Collision",
        "Why a simple ρ_hv filter cannot separate wind farms from tornado debris",
        alpha=ramp(u, 0.0, 0.14),
        accent=TEAL,
    )

    # 3 animated target cards across top-left (x=70..1120, y=175..590)
    targets = [
        (0.08, "Heavy Rain", GREEN, "Z_H: 45–55 dBZ", "Z_DR: +1.5 to +4 dB", "ρ_hv: 0.97–0.995", "rain"),
        (0.32, "Tornado Debris (TDS)", RED, "Z_H: 40–65 dBZ", "Z_DR: −2 to +1 dB", "ρ_hv: 0.25–0.75", "tds"),
        (0.44, "Wind Turbine", GOLD, "Z_H: 30–55+ dBZ", "Z_DR: Erratic / noisy", "ρ_hv: 0.30–0.85", "turbine"),
    ]
    tx = 70
    for t0, name, col, s1, s2, s3, kind in targets:
        ac = ramp(u, t0, t0 + 0.18)
        draw_card(ctx, tx, 175, 330, 392, stroke_col=col, alpha=ac, r=14, lw=2.2)
        draw_text(ctx, name, tx + 165, 212, size=22, color=col, alpha=ac, align="center", bold=True, family="DejaVu Sans")

        # Mini animated illustration box (y=230..395)
        cx, cy = tx + 165, 312
        if kind == "rain":
            for k in range(7):
                ox = cx + (k - 3) * 34
                oy = cy + ((k * 37) % 44 - 22) + 7 * math.sin(t * 3 + k)
                ctx.save()
                ctx.translate(ox, oy)
                ctx.scale(1.4, 0.8)
                ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.9 * ac)
                ctx.new_path()
                ctx.arc(0, 0, 10.5, 0, 2 * math.pi)
                ctx.fill()
                ctx.restore()
            draw_text(ctx, "Uniform shapes → H & V locked", cx, 398, size=15, color=GREEN, alpha=ac, align="center", family="DejaVu Sans")
        elif kind == "tds":
            for k in range(9):
                ang = t * (2.5 + 0.5 * k) + k
                rr = 20 + 11 * (k % 4)
                px = cx + rr * math.cos(ang * 0.7 + k)
                py = cy + rr * math.sin(ang * 0.9 + k) * 0.72
                ctx.save()
                ctx.translate(px, py)
                ctx.rotate(ang)
                ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.85 * ac)
                ctx.rectangle(-10, -4, 20, 8)
                ctx.fill()
                ctx.restore()
            draw_text(ctx, "Tumbling debris → H & V chaotic", cx, 398, size=15, color=RED, alpha=ac, align="center", family="DejaVu Sans")
        else:
            ctx.set_source_rgba(MUTED[0], MUTED[1], MUTED[2], 0.9 * ac)
            ctx.set_line_width(6.0)
            ctx.move_to(cx, cy + 54)
            ctx.line_to(cx, cy - 8)
            ctx.stroke()
            for b in range(3):
                ang = t * 2.4 + b * (2 * math.pi / 3.0)
                ctx.set_source_rgba(GOLD[0], GOLD[1], GOLD[2], 0.95 * ac)
                ctx.set_line_width(4.5)
                ctx.move_to(cx, cy - 8)
                ctx.line_to(cx + 54 * math.cos(ang), cy - 8 + 54 * math.sin(ang))
                ctx.stroke()
            ctx.new_path()
            ctx.arc(cx, cy - 8, 6, 0, 2 * math.pi)
            ctx.fill()
            draw_text(ctx, "Spinning blades → H & V chaotic", cx, 398, size=15, color=GOLD, alpha=ac, align="center", family="DejaVu Sans")

        # 3-value fingerprint rows
        draw_text(ctx, s1, tx + 24, 444, size=19, color=WHITE, alpha=ac, family="DejaVu Sans Mono")
        draw_text(ctx, s2, tx + 24, 482, size=19, color=WHITE, alpha=ac, family="DejaVu Sans Mono")
        draw_text(ctx, s3, tx + 24, 520, size=20, color=col, alpha=ac, bold=True, family="DejaVu Sans Mono")
        tx += 352

    # Bottom-left: rho_hv equation + collision takeaway (generous padding!)
    a_eq = ramp(u, 0.12, 0.30)
    draw_eq(ctx, eq_dir, "rho_hv_eq", 590, 666, scale=0.41, reveal=a_eq, alpha=a_eq, boxed=True, box_col=TEAL, max_w=920)

    a_col = ramp(u, 0.65, 0.85)
    draw_card(ctx, 70, 766, 1034, 212, stroke_col=RED, fill_col=DANGER_BG, alpha=a_col, r=16, lw=2.6, glow=True)
    draw_text(ctx, "THE SINGLE-GATE DUAL-POL COLLISION", 104, 812, size=23, color=RED, alpha=a_col, bold=True, family="DejaVu Sans")
    draw_wrapped(
        ctx,
        "At a single range gate, a Kansas wind farm and a Dodge City Tornado Debris ball wear the exact same mask: high Z_H, messy Z_DR, and low ρ_hv. That is why Day 2 naive ρ_hv < 0.88 carved out 100% of the low-ρ_hv tornado core!",
        104, 852, 965, size=21, line_h=33, color=WHITE, alpha=0.96 * a_col,
    )

    # Right column: Real KDDC Z_H & rho_hv PPIs!
    a_ppi = ramp(u, 0.45, 0.68)
    draw_png_card(
        ctx, build_dir / "ppi_kddc_z.png",
        1145, 175, 705, 390, stroke_col=BLUE, alpha=a_ppi,
        caption="Real KDDC: 71 dBZ Supercell + 5 Wind Farms",
    )
    draw_png_card(
        ctx, build_dir / "ppi_kddc_rho.png",
        1145, 588, 705, 390, stroke_col=TEAL, alpha=a_ppi,
        caption="Real KDDC ρ_hv: Both Wind Farms & Tornado Drop Dark!",
    )


# ==============================================================================
# BEAT 5: FORWARD ATTENUATION CHAIN & 20 KM × 50 DBZ SLAB
# ==============================================================================
def scene_a1_05_pia_chain(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "3. The Forward Attenuation Chain (physics.py)",
        "S-band ground truth Z_S → specific attenuation A_H → two-way PIA_H → Z_obs",
        alpha=ramp(u, 0.0, 0.14),
        accent=YELLOW,
    )

    a_e1 = ramp(u, 0.14, 0.34)
    draw_eq(ctx, eq_dir, "ah_pia", 495, 232, scale=0.45, reveal=a_e1, alpha=a_e1, boxed=True, box_col=YELLOW, max_w=790)
    a_e2 = ramp(u, 0.28, 0.46)
    draw_eq(ctx, eq_dir, "z_obs_eq", 1425, 232, scale=0.43, reveal=a_e2, alpha=a_e2, boxed=True, box_col=RED, max_w=790)

    # Center visual: 20 km × 50 dBZ rain slab with outbound & return pulses!
    a_slab = ramp(u, 0.32, 0.50)
    draw_card(ctx, 70, 325, 1780, 380, stroke_col=CARD_LINE, fill_col=INNER_BG, alpha=a_slab, r=16)
    draw_text(ctx, "Worked Example: X-Band (9.4 GHz) Through 20 km of Uniform 50 dBZ Rain", 960, 368, size=23, color=WHITE, alpha=a_slab, align="center", bold=True, family="DejaVu Sans")

    # Radar on left
    rx, ry = 175, 520
    ctx.new_path()
    ctx.set_source_rgba(WHITE[0], WHITE[1], WHITE[2], 0.9 * a_slab)
    ctx.arc(rx, ry, 34, -0.9, 0.9)
    ctx.set_line_width(5.0)
    ctx.stroke()
    draw_text(ctx, "X-Band Radar", rx - 5, ry + 64, size=18, color=BLUE, alpha=a_slab, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "9.4 GHz", rx - 5, ry + 88, size=16, color=MUTED, alpha=a_slab, align="center", family="DejaVu Sans Mono")

    # 20 km rain slab (x = 460..1180)
    rounded_rect(ctx, 460, 405, 720, 235, 18)
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.20 * a_slab)
    ctx.fill_preserve()
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.78 * a_slab)
    ctx.set_line_width(2.5)
    ctx.stroke()
    draw_text(ctx, "20 km Slab of 50 dBZ Heavy Rain", 820, 440, size=21, color=BLUE, alpha=a_slab, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "A_H = 1.08 dB/km (one-way)", 820, 622, size=18, color=TEAL, alpha=a_slab, align="center", family="DejaVu Sans Mono")

    # Hidden storm behind slab (x = 1480..1760)
    rounded_rect(ctx, 1475, 415, 315, 220, 18)
    ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.20 * a_slab)
    ctx.fill_preserve()
    ctx.set_source_rgba(RED[0], RED[1], RED[2], 0.85 * a_slab)
    ctx.set_line_width(2.5)
    ctx.stroke()
    draw_text(ctx, "Target Storm Behind", 1632, 456, size=20, color=WHITE, alpha=a_slab, align="center", bold=True, family="DejaVu Sans")
    draw_text(ctx, "True Z_S = 50 dBZ", 1632, 505, size=24, color=GREEN, alpha=a_slab, align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "Observed: 7 dBZ!", 1632, 558, size=26, color=RED, alpha=ramp(u, 0.72, 0.88), align="center", bold=True, family="DejaVu Sans Mono")
    draw_text(ctx, "(looks like light drizzle)", 1632, 594, size=17, color=MUTED, alpha=ramp(u, 0.72, 0.88), align="center", family="DejaVu Sans")

    # Outbound arrow (y = 490)
    f_out = ramp(u, 0.44, 0.64)
    draw_arrow(ctx, 240, 490, 1455, 490, color=YELLOW, lw=5.0, alpha=f_out, frac=f_out, head=16, glow=True)
    draw_text(ctx, "Outbound: −21.5 dB lost through rain", 820, 476, size=19, color=YELLOW, alpha=f_out, align="center", bold=True, family="DejaVu Sans")

    # Return arrow (y = 560)
    f_ret = ramp(u, 0.60, 0.80)
    draw_arrow(ctx, 1455, 560, 240, 560, color=RED, lw=5.0, alpha=f_ret, frac=f_ret, head=16, glow=True)
    draw_text(ctx, "Return echo: −21.5 dB lost AGAIN  →  Two-way PIA_H = 43.0 dB!", 820, 588, size=19, color=RED, alpha=f_ret, align="center", bold=True, family="DejaVu Sans")

    # Bottom 4 arithmetic step cards
    steps = [
        (0.45, "Step 1: Linear Z", "10^(50 / 10) = 10⁵", "mm⁶/m³  (never raise dB to β!)", BLUE),
        (0.55, "Step 2: Specific A_H", "1.37e-4 × (10⁵)^0.779", "= 1.08 dB/km one-way", TEAL),
        (0.65, "Step 3: Two-Way PIA", "2 × 1.08 × 20 km", "= 43.0 dB round-trip", YELLOW),
        (0.75, "Step 4: Observed Z", "50.0 − 43.0 dB", "= 7.0 dBZ (drizzle!)", RED),
    ]
    sx = 70
    for t0, st_t, eq_s, res_s, col in steps:
        ac = ramp(u, t0, t0 + 0.14)
        draw_card(ctx, sx, 735, 424, 242, stroke_col=col, alpha=ac, r=14, lw=2.2)
        draw_text(ctx, st_t, sx + 22, 780, size=22, color=col, alpha=ac, bold=True, family="DejaVu Sans")
        draw_text(ctx, eq_s, sx + 22, 845, size=24, color=WHITE, alpha=ac, bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, res_s, sx + 22, 910, size=20, color=MUTED, alpha=ac, family="DejaVu Sans")
        sx += 452


# ==============================================================================
# BEAT 6: Z_DR SIGN FLIP VS PHI_DP PHASOR IMMUNITY
# ==============================================================================
def scene_a1_06_zdr_flip_phidp(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "3b. Why Z_DR Flips Sign — While Φ_DP Stays Immune",
        "Amplitude attenuation corrupts H/V power ratio, but cannot rotate complex phase",
        alpha=ramp(u, 0.0, 0.14),
        accent=GOLD,
    )

    # LEFT HALF: Differential attenuation bar drop
    a_l = ramp(u, 0.06, 0.24)
    draw_card(ctx, 70, 175, 860, 805, stroke_col=RED, alpha=a_l, r=16, lw=2.0)
    draw_text(ctx, "Differential Attenuation Flips Z_DR Negative", 500, 222, size=24, color=RED, alpha=a_l, align="center", bold=True, family="DejaVu Sans")

    prog = ramp(u, 0.22, 0.58)
    # Bar chart baseline y=680, top y=300 (range 0..55 dBZ)
    base_y = 690.0
    scale_db = 6.6  # px per dB
    zh_val = lerp(50.0, 7.0, prog)
    zv_val = lerp(47.5, 10.7, prog)
    zdr_val = zh_val - zv_val

    for bx, val, label, col, loss_txt in [
        (240, zh_val, "H-Channel (Z_H)", BLUE, f"−{43.0*prog:.1f} dB"),
        (560, zv_val, "V-Channel (Z_V)", GOLD, f"−{36.8*prog:.1f} dB"),
    ]:
        bh = max(12.0, val * scale_db)
        # Ghost original height
        orig_h = (50.0 if col == BLUE else 47.5) * scale_db
        ctx.save()
        ctx.set_dash([6.0, 6.0])
        ctx.set_source_rgba(col[0], col[1], col[2], 0.30 * a_l)
        ctx.set_line_width(2.0)
        ctx.rectangle(bx, base_y - orig_h, 160, orig_h)
        ctx.stroke()
        ctx.restore()

        # Animated attenuated bar
        rounded_rect(ctx, bx, base_y - bh, 160, bh, 10)
        ctx.set_source_rgba(col[0], col[1], col[2], 0.78 * a_l)
        ctx.fill_preserve()
        ctx.set_source_rgba(WHITE[0], WHITE[1], WHITE[2], 0.85 * a_l)
        ctx.set_line_width(2.0)
        ctx.stroke()

        draw_text(ctx, f"{val:.1f} dBZ", bx + 80, base_y - bh - 14, size=22, color=WHITE, alpha=a_l, align="center", bold=True, family="DejaVu Sans Mono")
        if prog > 0.15:
            draw_text(ctx, loss_txt, bx + 80, base_y - orig_h - 14, size=18, color=RED, alpha=a_l, align="center", bold=True, family="DejaVu Sans Mono")
        draw_text(ctx, label, bx + 80, base_y + 34, size=19, color=col, alpha=a_l, align="center", bold=True, family="DejaVu Sans")

    # Live Z_DR readout badge
    zdr_col = GREEN if zdr_val >= 0 else RED
    draw_card(ctx, 210, 748, 580, 78, stroke_col=zdr_col, fill_col=INNER_BG, alpha=a_l, r=12, lw=2.2)
    draw_text(ctx, f"Observed Z_DR = Z_H − Z_V = {zdr_val:+.1f} dB", 500, 797, size=25, color=zdr_col, alpha=a_l, align="center", bold=True, family="DejaVu Sans Mono")

    a_eq = ramp(u, 0.38, 0.56)
    draw_eq(ctx, eq_dir, "zdr_flip", 500, 905, scale=0.47, reveal=a_eq, alpha=a_eq, boxed=True, box_col=RED, max_w=810)

    # RIGHT HALF: Complex Phasor Plane showing Phi_DP immunity!
    a_r = ramp(u, 0.48, 0.66)
    draw_card(ctx, 970, 175, 880, 805, stroke_col=GREEN, alpha=a_r, r=16, lw=2.0)
    draw_text(ctx, "Complex Phasor Plane: Why Φ_DP Survives", 1410, 222, size=24, color=GREEN, alpha=a_r, align="center", bold=True, family="DejaVu Sans")

    pcx, pcy = 1410.0, 505.0
    max_r = 225.0
    # Coordinate axes & reference circles
    for rr in (max_r, max_r * 0.6, max_r * 0.25):
        ctx.new_path()
        ctx.set_source_rgba(0.15, 0.25, 0.45, 0.16 * a_r)
        ctx.set_line_width(1.4)
        ctx.arc(pcx, pcy, rr, 0, 2 * math.pi)
        ctx.stroke()
    ctx.set_source_rgba(WHITE[0], WHITE[1], WHITE[2], 0.30 * a_r)
    ctx.set_line_width(1.6)
    ctx.move_to(pcx - max_r - 20, pcy)
    ctx.line_to(pcx + max_r + 20, pcy)
    ctx.move_to(pcx, pcy - max_r - 20)
    ctx.line_to(pcx, pcy + max_r + 20)
    ctx.stroke()
    draw_text(ctx, "Re (I)", pcx + max_r + 28, pcy + 6, size=17, color=MUTED, alpha=a_r, family="DejaVu Sans Mono")
    draw_text(ctx, "Im (Q)", pcx + 10, pcy - max_r - 12, size=17, color=MUTED, alpha=a_r, family="DejaVu Sans Mono")

    # Shrink phasor lengths smoothly while angle difference stays 100% locked!
    att_p = ramp(u, 0.60, 0.88)
    len_h = lerp(210.0, 62.0, att_p)
    len_v = lerp(200.0, 88.0, att_p)
    ang_v = -0.35 - 0.15 * math.sin(t * 0.8)  # screen y down -> negative is up
    ang_h = ang_v - 0.92  # constant 52.7 deg phase lead/lag!

    # Shaded constant angle wedge
    ctx.save()
    ctx.move_to(pcx, pcy)
    ctx.arc(pcx, pcy, 95, ang_h, ang_v)
    ctx.close_path()
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], 0.24 * a_r)
    ctx.fill()
    ctx.set_source_rgba(GREEN[0], GREEN[1], GREEN[2], 0.95 * a_r)
    ctx.set_line_width(3.0)
    ctx.arc(pcx, pcy, 95, ang_h, ang_v)
    ctx.stroke()
    ctx.restore()

    # Ghost unattenuated phasors
    draw_arrow(ctx, pcx, pcy, pcx + 210 * math.cos(ang_h), pcy + 210 * math.sin(ang_h), color=BLUE, lw=2.0, alpha=0.28 * a_r, head=10)
    draw_arrow(ctx, pcx, pcy, pcx + 200 * math.cos(ang_v), pcy + 200 * math.sin(ang_v), color=GOLD, lw=2.0, alpha=0.28 * a_r, head=10)

    # Shrinking live phasors
    hx, hy = pcx + len_h * math.cos(ang_h), pcy + len_h * math.sin(ang_h)
    vx, vy = pcx + len_v * math.cos(ang_v), pcy + len_v * math.sin(ang_v)
    draw_arrow(ctx, pcx, pcy, hx, hy, color=BLUE, lw=5.0, alpha=a_r, head=16, glow=True)
    draw_arrow(ctx, pcx, pcy, vx, vy, color=GOLD, lw=5.0, alpha=a_r, head=16, glow=True)
    draw_text(ctx, "s_H", hx - 22, hy - 14, size=22, color=BLUE, alpha=a_r, bold=True, family="DejaVu Sans")
    draw_text(ctx, "s_V", vx + 16, vy + 8, size=22, color=GOLD, alpha=a_r, bold=True, family="DejaVu Sans")

    mid_a = 0.5 * (ang_h + ang_v)
    draw_text(ctx, "Φ_DP LOCKED!", pcx + 128 * math.cos(mid_a) + 25, pcy + 128 * math.sin(mid_a), size=21, color=GREEN, alpha=a_r, bold=True, family="DejaVu Sans")

    # Bottom takeaway card on right
    draw_card(ctx, 1005, 765, 810, 185, stroke_col=GREEN, fill_col=OK_BG, alpha=ramp(u, 0.72, 0.90), r=14, lw=2.0)
    draw_text(ctx, "Key RF Invariant (Foundation of Module A2 ZPHI):", 1035, 810, size=21, color=GREEN, alpha=ramp(u, 0.72, 0.90), bold=True, family="DejaVu Sans")
    draw_wrapped(
        ctx,
        "Multiplying s_H or s_V by a positive real loss factor shrinks arrow length—it NEVER rotates angle Φ_DP = arg(s_H s_V*). Only thermal noise near MDS breaks phase!",
        1035, 848, 750, size=20, line_h=30, color=WHITE, alpha=0.95 * ramp(u, 0.72, 0.90),
    )


# ==============================================================================
# BEAT 7: REAL KFWS RAY 105 RADIAL ANATOMY
# ==============================================================================
def scene_a1_07_real_kfws_ray(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        f"3c. Live on Real NOAA Data: KFWS Ray {data['kfws_best_ray']} ({data['kfws_best_az']:.1f}° Azimuth)",
        "Unattenuated S-band truth vs. X-band (9.4 GHz) and Ku-band (13.6 GHz) extinction",
        alpha=ramp(u, 0.0, 0.14),
        accent=BLUE,
    )

    r_km = data["r_km"]
    z_s = data["z_s_ray"]
    z_x = data["z_x_raw"]
    z_ku = data["z_ku_raw"]
    mds = data["mds_x_ray"]

    a_pl = ramp(u, 0.06, 0.22)
    pb = PlotBox(
        70, 175, 1210, 800,
        xlim=(2.0, 130.0), ylim=(-35.0, 68.0),
        title="Real Radial Profile Through Dallas-Fort Worth Bow Echo",
        xlabel="Range from KFWS Radar (km)", ylabel="Reflectivity (dBZ)",
    )
    pb.draw_axes(ctx, alpha=a_pl, xticks=[10, 30, 50, 70, 90, 110, 130], yticks=[-30, -10, 10, 30, 50, 65])

    # Shaded below-MDS zone
    f_mds = ramp(u, 0.22, 0.45)
    pb.fill_below(ctx, r_km, mds, color=RED, alpha=0.14 * f_mds, frac=f_mds)
    pb.draw_curve(ctx, r_km, mds, color=YELLOW, lw=3.0, frac=f_mds, alpha=0.95, dash=[10.0, 7.0])

    # S-band truth
    f_s = ramp(u, 0.14, 0.48)
    pb.draw_curve(ctx, r_km, z_s, color=BLUE, lw=3.6, frac=f_s, alpha=0.98, glow=True)

    # X-band observed
    f_x = ramp(u, 0.38, 0.72)
    pb.draw_curve(ctx, r_km, z_x, color=GOLD, lw=3.4, frac=f_x, alpha=0.96)

    # Ku-band observed
    f_ku = ramp(u, 0.50, 0.82)
    pb.draw_curve(ctx, r_km, z_ku, color=RED, lw=3.0, frac=f_ku, alpha=0.92)

    # Crisp Legend box inside top-left of plot
    draw_card(ctx, 175, 245, 345, 152, stroke_col=CARD_LINE, fill_col=INNER_BG, alpha=a_pl, r=12)
    leg = [
        (BLUE, "S-Band Ground Truth (Z_S)"),
        (GOLD, "X-Band 9.4 GHz (Z_obs)"),
        (RED, "Ku-Band 13.6 GHz (Z_obs)"),
        (YELLOW, "X-Band MDS (+20 log10 R)"),
    ]
    ly = 274
    for col, txt in leg:
        ctx.set_source_rgba(col[0], col[1], col[2], a_pl)
        ctx.set_line_width(4.0)
        ctx.move_to(196, ly - 5)
        ctx.line_to(228, ly - 5)
        ctx.stroke()
        draw_text(ctx, txt, 240, ly, size=17, color=WHITE, alpha=a_pl, family="DejaVu Sans")
        ly += 32

    if u > 0.62:
        ae = ramp(u, 0.62, 0.82)
        px, py = pb.map_pt(54, -22)
        draw_card(ctx, px - 185, py - 28, 370, 68, stroke_col=RED, fill_col=DANGER_BG, alpha=0.92 * ae, r=10, lw=1.5)
        draw_text(ctx, "EXTINGUISHED ZONE", px, py - 2, size=19, color=RED, alpha=ae, align="center", bold=True, family="DejaVu Sans")
        draw_text(ctx, "Signal buried below thermal noise", px, py + 24, size=15, color=WHITE, alpha=0.9 * ae, align="center", family="DejaVu Sans")

    # Right column: PPI with yellow ray + callout card
    a_r = ramp(u, 0.16, 0.36)
    draw_png_card(
        ctx, build_dir / "ppi_kfws_s.png",
        1315, 175, 535, 515, stroke_col=BLUE, alpha=a_r,
        caption=f"Red line = Ray {data['kfws_best_ray']} ({data['kfws_best_az']:.1f}°)",
    )

    a_c = ramp(u, 0.60, 0.84)
    draw_card(ctx, 1315, 715, 535, 260, stroke_col=RED, fill_col=DANGER_BG, alpha=a_c, r=16, lw=2.2)
    draw_text(ctx, "THE INFORMATION WALL", 1345, 760, size=22, color=RED, alpha=a_c, bold=True, family="DejaVu Sans")
    draw_wrapped(
        ctx,
        "Once Z_obs falls below MDS(R), the gate is masked to noise. Classical 1D gain correction (even ZPHI!) cannot multiply zero back into a 55 dBZ hail core — motivating 2D spatial AI+Physics in Week 3.",
        1345, 798, 475, size=19, line_h=29, color=WHITE, alpha=0.95 * a_c,
    )


# ==============================================================================
# BEAT 8: NEXRAD SPLIT-CUT PHYSICS (RANGE-DOPPLER DILEMMA)
# ==============================================================================
def scene_a1_08_split_cut(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "4. NEXRAD Split-Cut Physics (nexrad.py)",
        "Why WSR-88D runs TWO separate 0.5° sweeps — and the hidden advection artifact",
        alpha=ramp(u, 0.0, 0.14),
        accent=GOLD,
    )

    a_eq = ramp(u, 0.08, 0.28)
    draw_eq(ctx, eq_dir, "dilemma", 960, 228, scale=0.54, reveal=a_eq, alpha=a_eq, boxed=True, box_col=YELLOW, max_w=1500)

    sw0 = data["kfws_sweeps"][0]
    sw1 = data["kfws_sweeps"][1]

    # Left card: Sweep 0 (Low PRF Surveillance)
    a_s0 = ramp(u, 0.24, 0.44)
    draw_card(ctx, 70, 315, 845, 420, stroke_col=BLUE, alpha=a_s0, r=16, lw=2.4)
    draw_text(ctx, "SWEEP 0: SURVEILLANCE CUT (Low PRF)", 105, 365, size=24, color=BLUE, alpha=a_s0, bold=True, family="DejaVu Sans")
    draw_text(ctx, f"Real KFWS 0.48°  •  Long pulse spacing T_s (wide listening window)", 105, 398, size=18, color=MUTED, alpha=a_s0, family="DejaVu Sans")

    # Animated slow pulse train
    for k in range(5):
        px = 120 + ((k * 165 + t * 90) % 760)
        ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.9 * a_s0)
        ctx.rectangle(px, 428, 12, 46)
        ctx.fill()
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.35 * a_s0)
    ctx.set_line_width(2.0)
    ctx.move_to(105, 474)
    ctx.line_to(885, 474)
    ctx.stroke()

    rows0 = [
        ("Unambiguous Range R_max", f"{sw0['unamb_km']:.0f} km", GREEN),
        ("Nyquist Velocity v_max", f"{sw0['nyq_ms']:.2f} m/s  (too slow — folds!)", RED),
        ("Product R_max · v_max", f"{sw0['unamb_km']*1000*sw0['nyq_ms']/1e6:.2f} × 10⁶ m²/s", YELLOW),
        ("Populated Fields", "Z_H, Z_DR, ρ_hv, Φ_DP   |   Velocity = 0!", WHITE),
    ]
    ry = 524
    for k_lbl, v_lbl, col in rows0:
        draw_text(ctx, k_lbl, 105, ry, size=19, color=MUTED, alpha=a_s0, family="DejaVu Sans")
        draw_text(ctx, v_lbl, 415, ry, size=20, color=col, alpha=a_s0, bold=True, family="DejaVu Sans Mono")
        ry += 48

    # Right card: Sweep 1 (High PRF Doppler)
    a_s1 = ramp(u, 0.44, 0.64)
    draw_card(ctx, 1005, 315, 845, 420, stroke_col=GOLD, alpha=a_s1, r=16, lw=2.4)
    draw_text(ctx, "SWEEP 1: DOPPLER CUT (High PRF)", 1040, 365, size=24, color=GOLD, alpha=a_s1, bold=True, family="DejaVu Sans")
    draw_text(ctx, f"Taken {data['kfws_dt_sweeps_s']:.1f} s later  •  Fast pulse spacing (high Doppler sampling)", 1040, 398, size=18, color=MUTED, alpha=a_s1, family="DejaVu Sans")

    # Animated fast pulse train
    for k in range(14):
        px = 1055 + ((k * 55 + t * 90) % 760)
        ctx.set_source_rgba(GOLD[0], GOLD[1], GOLD[2], 0.9 * a_s1)
        ctx.rectangle(px, 428, 8, 46)
        ctx.fill()
    ctx.set_source_rgba(GOLD[0], GOLD[1], GOLD[2], 0.35 * a_s1)
    ctx.set_line_width(2.0)
    ctx.move_to(1040, 474)
    ctx.line_to(1820, 474)
    ctx.stroke()

    rows1 = [
        ("Unambiguous Range R_max", f"{sw1['unamb_km']:.0f} km  (range-folds beyond!)", RED),
        ("Nyquist Velocity v_max", f"{sw1['nyq_ms']:.1f} m/s  (resolves storms!)", GREEN),
        ("Product R_max · v_max", f"{sw1['unamb_km']*1000*sw1['nyq_ms']/1e6:.2f} × 10⁶ m²/s", YELLOW),
        ("Populated Fields", "Velocity ON   |   Z_DR, ρ_hv = 0!", WHITE),
    ]
    ry = 524
    for k_lbl, v_lbl, col in rows1:
        draw_text(ctx, k_lbl, 1040, ry, size=19, color=MUTED, alpha=a_s1, family="DejaVu Sans")
        draw_text(ctx, v_lbl, 1350, ry, size=20, color=col, alpha=a_s1, bold=True, family="DejaVu Sans Mono")
        ry += 48

    # Center link arrow
    a_mid = ramp(u, 0.56, 0.72)
    draw_arrow(ctx, 995, 520, 925, 520, color=TEAL, lw=4.5, alpha=a_mid, head=14, glow=True)
    draw_text(ctx, "align", 960, 502, size=17, color=TEAL, alpha=a_mid, align="center", bold=True, family="DejaVu Sans Mono")

    # Bottom hidden artifact callout
    a_art = ramp(u, 0.70, 0.88)
    draw_card(ctx, 70, 765, 1780, 212, stroke_col=RED, fill_col=DANGER_BG, alpha=a_art, r=16, lw=2.4, glow=True)
    draw_text(ctx, "HIDDEN ARTIFACT IN _align_velocity_to_surveillance()", 105, 814, size=23, color=RED, alpha=a_art, bold=True, family="DejaVu Sans")
    draw_wrapped(
        ctx,
        f"Nearest-azimuth error is tiny ({data['kfws_az_err_med']:.3f}° median), BUT Sweep 1 is scanned {data['kfws_dt_sweeps_s']:.1f} seconds after Sweep 0! In a 30 m/s tornado or bow echo, the storm advects ~555 meters (> 2 full 250 m range gates) between the dual-pol snapshot and the velocity snapshot.",
        105, 856, 1700, size=21, line_h=33, color=WHITE, alpha=0.95 * a_art,
    )


# ==============================================================================
# BEAT 9: HOSTILE-REVIEWER AUDIT OF PHYSICS.PY (4 REAL LIMITS/BUGS)
# ==============================================================================
def scene_a1_09_hostile_audit(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "5. Principal-Engineer Hostile Audit of physics.py",
        "Four concrete physics simplifications & latent edge cases you must defend honestly",
        alpha=ramp(u, 0.0, 0.14),
        accent=RED,
    )

    cards = [
        (0.08, 70, 175, RED, "1. Missing Mie (Non-Rayleigh) Scattering",
         "physics.py assumes intrinsic Z_X ≡ Z_S and Z_DR,X ≡ Z_DR,S before attenuation.",
         "At X-band (λ = 3.2 cm) and Ku-band (λ = 2.2 cm), large drops (5–6 mm) and hailstones enter Mie resonance (πD/λ ~ 0.6–1.1). Intrinsic reflectivity shifts and backscatter phase δ_hv spikes—even at zero path loss."),
        (0.28, 980, 175, GOLD, "2. The  | (Z ≥ 50 dBZ)  Gating Leak (Line 84)",
         f"Real KDDC count: {data['kddc_low_rho_hi_z_count']:,} gates have ρ_hv < 0.85 AND Z ≥ 50 dBZ!",
         "Line 84 writes is_met = (rho >= 0.85) | (Z >= 50) so wet hail still attenuates. Side effect: any bright wind turbine or dry tornado debris ball ≥ 50 dBZ bypasses the ρ_hv gate and injects a fake rain shadow behind it."),
        (0.52, 70, 595, PURPLE, "3. Constant Differential Ratio (dp_ratio = 0.145)",
         "physics.py line 95 sets PIA_DP = 0.145 × PIA_H everywhere.",
         "Physically, A_DP / A_H depends strongly on drop-size distribution (shape/Z_DR). Small spherical drizzle attenuates H and V equally (A_DP ≈ 0), while huge oblate drops have a much higher A_DP/A_H ratio."),
        (0.72, 980, 595, BLUE, "4. Additive dB Noise + Hard MDS Cliff (Lines 105–112)",
         "Adds Gaussian noise directly in dBZ and hard-masks Z_obs < MDS.",
         "Real radar receivers have complex Gaussian noise in linear I/Q power (P_meas = P_sig + P_noise). Near MDS, noise adds a positive power bias and flattens the tail rather than slicing cleanly at a threshold."),
    ]

    for t0, x, y, col, title_c, lead_c, body_c in cards:
        ac = ramp(u, t0, t0 + 0.16)
        draw_card(ctx, x, y, 870, 385, stroke_col=col, alpha=ac, r=16, lw=2.4, glow=(ac > 0.85))
        draw_text(ctx, title_c, x + 28, y + 48, size=24, color=col, alpha=ac, bold=True, family="DejaVu Sans")
        draw_card(ctx, x + 24, y + 72, 822, 58, stroke_col=col, fill_col=INNER_BG, alpha=ac, r=10, lw=1.2)
        draw_text(ctx, lead_c, x + 40, y + 109, size=18, color=WHITE, alpha=ac, bold=True, family="DejaVu Sans Mono")
        draw_wrapped(ctx, body_c, x + 28, y + 165, 814, size=20, line_h=32, color=WHITE, alpha=0.92 * ac)


# ==============================================================================
# BEAT 10: RECAP & ORAL-DEFENSE CHECK BEFORE MODULE A2
# ==============================================================================
def scene_a1_10_recap_challenge(ctx: cairo.Context, u: float, t: float, eq_dir: Path, data: dict, build_dir: Path) -> None:
    draw_header(
        ctx,
        "Module A1 Complete — Lock It In Before Module A2",
        "Summary of bedrock physics + your two cold oral-defense checks",
        alpha=ramp(u, 0.0, 0.14),
        accent=GREEN,
    )

    # Left half: 4 bedrock pillars
    a_l = ramp(u, 0.08, 0.28)
    draw_card(ctx, 70, 175, 860, 800, stroke_col=BLUE, alpha=a_l, r=16, lw=2.0)
    draw_text(ctx, "MODULE A1 BEDROCK CHECKLIST", 105, 224, size=24, color=BLUE, alpha=a_l, bold=True, family="DejaVu Sans")

    pillars = [
        ("1. Volume Radar Eq.", "Beam-filled volume V ∝ R² cancels 1/R⁴ → 1/R², so MDS(R) = MDS_1km + 20 log10(R).", BLUE),
        ("2. Dual-Pol Signatures", "Z_H (D⁶), Z_DR (shape), ρ_hv (uniformity), Φ_DP (phase lag). Wind farms & TDS collide at low ρ_hv!", TEAL),
        ("3. PIA & Phase Immunity", "PIA_H = 2∫A_H ds crushes Z_H and flips Z_DR negative, but never rotates complex phase Φ_DP.", YELLOW),
        ("4. Split-Cut + Honest Limits", "R_max·v_max = cλ/8 forces two sweeps (18.5 s apart). Know Mie, Z≥50 leak, dp_ratio, & I/Q noise cold.", RED),
    ]
    py = 264
    for title_p, desc_p, col_p in pillars:
        draw_card(ctx, 100, py, 800, 152, stroke_col=col_p, fill_col=INNER_BG, alpha=a_l, r=12, lw=1.6)
        draw_text(ctx, title_p, 124, py + 38, size=21, color=col_p, alpha=a_l, bold=True, family="DejaVu Sans")
        draw_wrapped(ctx, desc_p, 124, py + 74, 750, size=19, line_h=28, color=WHITE, alpha=0.92 * a_l)
        py += 174

    # Right half: 2 Oral-Defense Checks
    a_r = ramp(u, 0.35, 0.60)
    draw_card(ctx, 970, 175, 880, 620, stroke_col=YELLOW, fill_col=WARN_BG, alpha=a_r, r=16, lw=2.6, glow=True)
    draw_text(ctx, "YOUR 2 COLD DEFENSE CHECKS", 1005, 228, size=25, color=YELLOW, alpha=a_r, bold=True, family="DejaVu Sans")

    draw_card(ctx, 1005, 260, 810, 225, stroke_col=RED, fill_col=INNER_BG, alpha=a_r, r=14, lw=1.8)
    draw_text(ctx, "Check 1 — Single-Gate Ambiguity", 1032, 302, size=21, color=RED, alpha=a_r, bold=True, family="DejaVu Sans")
    draw_wrapped(
        ctx,
        "A KDDC gate reads Z_H = 52 dBZ, Z_DR = −0.3 dB, ρ_hv = 0.55. Name TWO completely different physical targets that produce this triple—and why a per-gate ρ_hv < 0.85 threshold fails.",
        1032, 342, 756, size=20, line_h=30, color=WHITE, alpha=0.95 * a_r,
    )

    draw_card(ctx, 1005, 515, 810, 248, stroke_col=TEAL, fill_col=INNER_BG, alpha=a_r, r=14, lw=1.8)
    draw_text(ctx, "Check 2 — Hardware Calibration Fault", 1032, 557, size=21, color=TEAL, alpha=a_r, bold=True, family="DejaVu Sans")
    draw_wrapped(
        ctx,
        "Suppose the H-channel receiver loses 6 dB of pure amplitude gain (V unchanged, 0° phase shift, high SNR). What happens to Z_H, Z_DR, ρ_hv, and Φ_DP—and why?",
        1032, 597, 756, size=20, line_h=30, color=WHITE, alpha=0.95 * a_r,
    )

    # Next module pill
    a_nxt = ramp(u, 0.45, 0.62)
    draw_card(ctx, 970, 825, 880, 150, stroke_col=GREEN, fill_col=OK_BG, alpha=a_nxt, r=16, lw=2.2)
    draw_text(ctx, "UP NEXT  →  MODULE A2", 1005, 875, size=22, color=GREEN, alpha=a_nxt, bold=True, family="DejaVu Sans")
    draw_text(ctx, "Hitschfeld–Bordan Blowup vs. Testud ZPHI (attenuation_baselines.py)", 1005, 922, size=20, color=WHITE, alpha=a_nxt, family="DejaVu Sans")


SCENE_MAP = {
    "a1_01_intro":               scene_a1_01_intro,
    "a1_02_mds_r2":              scene_a1_02_mds_r2,
    "a1_03_dualpol_drop":        scene_a1_03_dualpol_drop,
    "a1_04_rho_hv_fingerprints": scene_a1_04_rho_hv_fingerprints,
    "a1_05_pia_chain":           scene_a1_05_pia_chain,
    "a1_06_zdr_flip_phidp":      scene_a1_06_zdr_flip_phidp,
    "a1_07_real_kfws_ray":       scene_a1_07_real_kfws_ray,
    "a1_08_split_cut":           scene_a1_08_split_cut,
    "a1_09_hostile_audit":       scene_a1_09_hostile_audit,
    "a1_10_recap_challenge":     scene_a1_10_recap_challenge,
}
