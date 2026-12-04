"""Nordic Blueprint PyCairo + Computer Modern MathTex primitives (1920x1080)."""

from __future__ import annotations
import math
from pathlib import Path
import sys

if "/usr/lib/python3/dist-packages" not in sys.path:
    sys.path.append("/usr/lib/python3/dist-packages")

import cairo
import numpy as np

W, H = 1920, 1080


def _hx(s: str) -> tuple[float, float, float]:
    s = s.lstrip("#")
    return (int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0)


# Nordic Blueprint (Cool Crisp Light) palette
BG_CENTER = _hx("#F6F9FC")
BG_EDGE   = _hx("#E7EEF6")
CARD_BG   = _hx("#FFFFFF")
INNER_BG  = _hx("#F1F5FA")
DANGER_BG = _hx("#FEF2F2")
WARN_BG   = _hx("#FFFBEB")
OK_BG     = _hx("#ECFDF5")
CARD_LINE = _hx("#CBD5E1")
GRID_COL  = _hx("#2563EB")

BLUE   = _hx("#1D4ED8")  # Blueprint Cobalt
TEAL   = _hx("#0F766E")  # Deep Teal
YELLOW = _hx("#D97706")  # Crisp Signal Amber (high contrast on light!)
GOLD   = _hx("#B45309")  # Deep Amber-Gold
GREEN  = _hx("#15803D")  # Emerald Green
RED    = _hx("#DC2626")  # Signal Crimson
PURPLE = _hx("#7C3AED")  # Royal Violet
WHITE  = _hx("#0F172A")  # Primary Slate Ink (semantic name kept for scene compat)
INK    = _hx("#0F172A")
MUTED  = _hx("#475569")  # Secondary Slate
CAP_BG = _hx("#0F172A")  # Dark high-contrast caption scrim
CAP_FG = _hx("#F8FAFC")


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return lo if x < lo else (hi if x > hi else x)


def smooth(t: float) -> float:
    x = clamp(t)
    return x * x * x * (x * (6.0 * x - 15.0) + 10.0)


def ramp(u: float, t0: float, t1: float) -> float:
    if t1 <= t0:
        return 1.0 if u >= t0 else 0.0
    return smooth((u - t0) / (t1 - t0))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def draw_background(ctx: cairo.Context, grid_alpha: float = 0.048) -> None:
    pat = cairo.RadialGradient(W * 0.5, H * 0.45, 60, W * 0.5, H * 0.5, W * 0.72)
    pat.add_color_stop_rgb(0.0, *BG_CENTER)
    pat.add_color_stop_rgb(1.0, *BG_EDGE)
    ctx.set_source(pat)
    ctx.rectangle(0, 0, W, H)
    ctx.fill()

    if grid_alpha > 0:
        ctx.set_source_rgba(GRID_COL[0], GRID_COL[1], GRID_COL[2], grid_alpha)
        ctx.set_line_width(1.0)
        step = 64
        for x in range(0, W, step):
            ctx.move_to(x + 0.5, 0)
            ctx.line_to(x + 0.5, H)
        for y in range(0, H, step):
            ctx.move_to(0, y + 0.5)
            ctx.line_to(W, y + 0.5)
        ctx.stroke()


def rounded_rect(ctx: cairo.Context, x: float, y: float, w: float, h: float, r: float = 15.0) -> None:
    r = min(r, w * 0.5, h * 0.5)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def draw_card(
    ctx: cairo.Context,
    x: float,
    y: float,
    w: float,
    h: float,
    stroke_col=CARD_LINE,
    fill_col=CARD_BG,
    alpha: float = 1.0,
    r: float = 15.0,
    lw: float = 1.9,
    glow: bool = False,
) -> None:
    if alpha <= 0.005:
        return
    # Soft editorial drop shadow on light blueprint canvas
    rounded_rect(ctx, x + 2.0, y + 4.0, w, h, r)
    ctx.set_source_rgba(0.06, 0.12, 0.24, (0.08 if glow else 0.05) * alpha)
    ctx.fill()

    rounded_rect(ctx, x, y, w, h, r)
    ctx.set_source_rgba(fill_col[0], fill_col[1], fill_col[2], 0.97 * alpha)
    ctx.fill_preserve()
    ctx.set_source_rgba(stroke_col[0], stroke_col[1], stroke_col[2], 0.90 * alpha)
    ctx.set_line_width(lw)
    ctx.stroke()


def draw_text(
    ctx: cairo.Context,
    text: str,
    x: float,
    y: float,
    size: float = 30.0,
    color=INK,
    alpha: float = 1.0,
    align: str = "left",
    bold: bool = False,
    family: str = "DejaVu Serif",
    italic: bool = False,
) -> None:
    if alpha <= 0.005 or not text:
        return
    slant = cairo.FONT_SLANT_ITALIC if italic else cairo.FONT_SLANT_NORMAL
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(family, slant, weight)
    ctx.set_font_size(size)
    ext = ctx.text_extents(text)
    dx = 0.0
    if align == "center":
        dx = -(ext.width * 0.5 + ext.x_bearing)
    elif align == "right":
        dx = -(ext.width + ext.x_bearing)
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.move_to(x + dx, y)
    ctx.show_text(text)


def draw_wrapped(
    ctx: cairo.Context,
    text: str,
    x: float,
    y: float,
    max_w: float,
    size: float = 21.0,
    line_h: float = 30.0,
    color=INK,
    alpha: float = 1.0,
    family: str = "DejaVu Sans",
    bold: bool = False,
) -> float:
    if alpha <= 0.005 or not text:
        return y
    weight = cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL
    ctx.select_font_face(family, cairo.FONT_SLANT_NORMAL, weight)
    ctx.set_font_size(size)
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if ctx.text_extents(cand).width <= max_w or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    cy = y
    for ln in lines:
        draw_text(ctx, ln, x, cy, size=size, color=color, alpha=alpha, align="left", bold=bold, family=family)
        cy += line_h
    return cy


def draw_header(ctx: cairo.Context, title: str, subtitle: str = "", alpha: float = 1.0, accent=BLUE) -> None:
    draw_text(ctx, title, W * 0.5, 84, size=44, color=INK, alpha=alpha, align="center", bold=True)
    uw = 540 * smooth(alpha)
    ctx.set_source_rgba(accent[0], accent[1], accent[2], 0.90 * alpha)
    ctx.set_line_width(3.0)
    ctx.move_to(W * 0.5 - uw * 0.5, 102)
    ctx.line_to(W * 0.5 + uw * 0.5, 102)
    ctx.stroke()
    if subtitle:
        draw_text(ctx, subtitle, W * 0.5, 138, size=23, color=MUTED, alpha=0.95 * alpha, align="center", family="DejaVu Sans")


def draw_chrome(ctx: cairo.Context, chapter_title: str, global_frac: float) -> None:
    ctx.select_font_face("DejaVu Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(16)
    pill_w = max(230.0, ctx.text_extents(chapter_title).width + 38.0)
    rounded_rect(ctx, 28, H - 50, pill_w, 32, 16)
    ctx.set_source_rgba(CARD_BG[0], CARD_BG[1], CARD_BG[2], 0.92)
    ctx.fill_preserve()
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.45)
    ctx.set_line_width(1.3)
    ctx.stroke()
    draw_text(ctx, chapter_title, 47, H - 28, size=16, color=BLUE, alpha=0.98, family="DejaVu Sans", bold=True)

    badge = "MODULE A1  •  WEATHER-RADAR-DSP"
    bw = ctx.text_extents(badge).width + 32.0
    rounded_rect(ctx, W - bw - 28, 18, bw, 30, 15)
    ctx.set_source_rgba(CARD_BG[0], CARD_BG[1], CARD_BG[2], 0.90)
    ctx.fill_preserve()
    ctx.set_source_rgba(CARD_LINE[0], CARD_LINE[1], CARD_LINE[2], 0.85)
    ctx.set_line_width(1.1)
    ctx.stroke()
    draw_text(ctx, badge, W - bw - 12, 38, size=14, color=MUTED, alpha=0.95, family="DejaVu Sans", bold=True)

    ctx.set_source_rgba(MUTED[0], MUTED[1], MUTED[2], 0.20)
    ctx.rectangle(0, H - 5, W, 5)
    ctx.fill()
    ctx.set_source_rgba(BLUE[0], BLUE[1], BLUE[2], 0.92)
    ctx.rectangle(0, H - 5, W * clamp(global_frac), 5)
    ctx.fill()


def draw_arrow(
    ctx: cairo.Context,
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    color=YELLOW,
    lw: float = 3.2,
    alpha: float = 1.0,
    frac: float = 1.0,
    head: float = 14.0,
    glow: bool = False,
) -> None:
    frac = clamp(frac)
    if alpha <= 0.005 or frac <= 0.01:
        return
    xe = lerp(x0, x1, frac)
    ye = lerp(y0, y1, frac)
    ang = math.atan2(y1 - y0, x1 - x0)
    if glow:
        ctx.set_source_rgba(color[0], color[1], color[2], 0.14 * alpha)
        ctx.set_line_width(lw * 2.6)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.move_to(x0, y0)
        ctx.line_to(xe, ye)
        ctx.stroke()
    ctx.set_source_rgba(color[0], color[1], color[2], alpha)
    ctx.set_line_width(lw)
    ctx.set_line_cap(cairo.LINE_CAP_ROUND)
    ctx.move_to(x0, y0)
    ctx.line_to(xe, ye)
    ctx.stroke()
    ctx.move_to(xe, ye)
    ctx.line_to(xe - head * math.cos(ang - 0.42), ye - head * math.sin(ang - 0.42))
    ctx.line_to(xe - head * math.cos(ang + 0.42), ye - head * math.sin(ang + 0.42))
    ctx.close_path()
    ctx.fill()


_IMG_SURF_CACHE: dict[str, cairo.ImageSurface] = {}


def draw_png_card(
    ctx: cairo.Context,
    png_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    stroke_col=CARD_LINE,
    alpha: float = 1.0,
    caption: str = "",
    glow: bool = False,
) -> None:
    if alpha <= 0.005:
        return
    draw_card(ctx, x, y, w, h, stroke_col=stroke_col, fill_col=CARD_BG, alpha=alpha, r=14, lw=2.0, glow=glow)
    key = str(png_path)
    if key not in _IMG_SURF_CACHE:
        _IMG_SURF_CACHE[key] = cairo.ImageSurface.create_from_png(key)
    surf = _IMG_SURF_CACHE[key]
    pad = 10.0
    cap_h = 30.0 if caption else 0.0
    aw = w - 2 * pad
    ah = h - 2 * pad - cap_h
    sc = min(aw / surf.get_width(), ah / surf.get_height())
    sw = surf.get_width() * sc
    sh = surf.get_height() * sc
    ox = x + (w - sw) * 0.5
    oy = y + pad + (ah - sh) * 0.5
    ctx.save()
    rounded_rect(ctx, x + 4, y + 4, w - 8, h - 8, 12)
    ctx.clip()
    ctx.translate(ox, oy)
    ctx.scale(sc, sc)
    ctx.set_source_surface(surf, 0, 0)
    ctx.paint_with_alpha(alpha)
    ctx.restore()
    if caption:
        draw_text(ctx, caption, x + w * 0.5, y + h - 12, size=17, color=MUTED, alpha=alpha, align="center", family="DejaVu Sans")


class PlotBox:
    """Crisp Nordic Blueprint animated vector plot box."""

    def __init__(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        xlim: tuple[float, float],
        ylim: tuple[float, float],
        title: str = "",
        xlabel: str = "",
        ylabel: str = "",
        logx: bool = False,
        logy: bool = False,
    ) -> None:
        self.x, self.y, self.w, self.h = x, y, w, h
        self.xlim, self.ylim = xlim, ylim
        self.title, self.xlabel, self.ylabel = title, xlabel, ylabel
        self.logx, self.logy = logx, logy
        self.pl = x + 84
        self.pr = x + w - 28
        self.pt = y + 54
        self.pb = y + h - 56

    def map_pt(self, xv: float, yv: float) -> tuple[float, float]:
        if self.logx:
            fx = (math.log10(max(xv, 1e-12)) - math.log10(self.xlim[0])) / (math.log10(self.xlim[1]) - math.log10(self.xlim[0]))
        else:
            fx = (xv - self.xlim[0]) / max(self.xlim[1] - self.xlim[0], 1e-12)
        if self.logy:
            fy = (math.log10(max(yv, 1e-12)) - math.log10(self.ylim[0])) / (math.log10(self.ylim[1]) - math.log10(self.ylim[0]))
        else:
            fy = (yv - self.ylim[0]) / max(self.ylim[1] - self.ylim[0], 1e-12)
        px = self.pl + clamp(fx, -0.05, 1.05) * (self.pr - self.pl)
        py = self.pb - clamp(fy, -0.05, 1.05) * (self.pb - self.pt)
        return px, py

    def draw_axes(self, ctx: cairo.Context, alpha: float = 1.0, xticks=None, yticks=None) -> None:
        draw_card(ctx, self.x, self.y, self.w, self.h, stroke_col=CARD_LINE, fill_col=CARD_BG, alpha=alpha, r=14, lw=1.7)
        # Subtle inner plot tint
        ctx.set_source_rgba(INNER_BG[0], INNER_BG[1], INNER_BG[2], 0.55 * alpha)
        ctx.rectangle(self.pl, self.pt, self.pr - self.pl, self.pb - self.pt)
        ctx.fill()

        if self.title:
            draw_text(ctx, self.title, self.x + self.w * 0.5, self.y + 34, size=21, color=INK, alpha=alpha, align="center", bold=True, family="DejaVu Sans")

        if xticks is None:
            xticks = list(np.linspace(self.xlim[0], self.xlim[1], 5))
        if yticks is None:
            yticks = list(np.linspace(self.ylim[0], self.ylim[1], 5))

        for xv in xticks:
            px, _ = self.map_pt(xv, self.ylim[0])
            ctx.set_source_rgba(0.15, 0.25, 0.45, 0.12 * alpha)
            ctx.set_line_width(1.0)
            ctx.move_to(px, self.pt)
            ctx.line_to(px, self.pb)
            ctx.stroke()
            lbl = f"{xv:g}" if self.logx else (f"{xv:.0f}" if abs(self.xlim[1] - self.xlim[0]) >= 4 else f"{xv:.1f}")
            draw_text(ctx, lbl, px, self.pb + 22, size=15, color=MUTED, alpha=alpha, align="center", family="DejaVu Sans Mono")

        for yv in yticks:
            _, py = self.map_pt(self.xlim[0], yv)
            ctx.set_source_rgba(0.15, 0.25, 0.45, 0.12 * alpha)
            ctx.set_line_width(1.0)
            ctx.move_to(self.pl, py)
            ctx.line_to(self.pr, py)
            ctx.stroke()
            lbl = f"{yv:g}" if self.logy else (f"{yv:.0f}" if abs(self.ylim[1] - self.ylim[0]) >= 10 else f"{yv:.1f}")
            draw_text(ctx, lbl, self.pl - 10, py + 5, size=15, color=MUTED, alpha=alpha, align="right", family="DejaVu Sans Mono")

        ctx.set_source_rgba(INK[0], INK[1], INK[2], 0.65 * alpha)
        ctx.set_line_width(1.8)
        ctx.move_to(self.pl, self.pt)
        ctx.line_to(self.pl, self.pb)
        ctx.line_to(self.pr, self.pb)
        ctx.stroke()

        if self.xlabel:
            draw_text(ctx, self.xlabel, (self.pl + self.pr) * 0.5, self.y + self.h - 12, size=16, color=MUTED, alpha=alpha, align="center", family="DejaVu Sans")
        if self.ylabel:
            ctx.save()
            ctx.translate(self.x + 24, (self.pt + self.pb) * 0.5)
            ctx.rotate(-math.pi / 2)
            draw_text(ctx, self.ylabel, 0, 0, size=16, color=MUTED, alpha=alpha, align="center", family="DejaVu Sans")
            ctx.restore()

    def draw_curve(
        self,
        ctx: cairo.Context,
        xs,
        ys,
        color=BLUE,
        lw: float = 3.2,
        frac: float = 1.0,
        alpha: float = 1.0,
        dash=None,
        glow: bool = False,
    ) -> None:
        frac = clamp(frac)
        n = len(xs)
        if n < 2 or frac <= 0.005 or alpha <= 0.005:
            return
        max_idx = int(math.floor(frac * (n - 1)))
        ctx.save()
        ctx.rectangle(self.pl - 2, self.pt - 2, (self.pr - self.pl) + 4, (self.pb - self.pt) + 4)
        ctx.clip()
        if dash:
            ctx.set_dash(dash)

        segs: list[list[tuple[float, float]]] = []
        cur: list[tuple[float, float]] = []
        for i in range(max_idx + 1):
            yv = ys[i]
            if yv is None or (isinstance(yv, float) and not math.isfinite(yv)):
                if len(cur) >= 2:
                    segs.append(cur)
                cur = []
            else:
                cur.append(self.map_pt(float(xs[i]), float(yv)))
        if len(cur) >= 2:
            segs.append(cur)

        ctx.set_line_join(cairo.LINE_JOIN_ROUND)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for seg in segs:
            if glow:
                ctx.set_source_rgba(color[0], color[1], color[2], 0.16 * alpha)
                ctx.set_line_width(lw * 2.5)
                ctx.move_to(*seg[0])
                for p in seg[1:]:
                    ctx.line_to(*p)
                ctx.stroke()
            ctx.set_source_rgba(color[0], color[1], color[2], alpha)
            ctx.set_line_width(lw)
            ctx.move_to(*seg[0])
            for p in seg[1:]:
                ctx.line_to(*p)
            ctx.stroke()
        ctx.restore()

    def fill_below(
        self,
        ctx: cairo.Context,
        xs,
        ys,
        color=RED,
        alpha: float = 0.12,
        frac: float = 1.0,
    ) -> None:
        frac = clamp(frac)
        n = len(xs)
        if n < 2 or frac <= 0.005 or alpha <= 0.005:
            return
        max_idx = int(math.floor(frac * (n - 1)))
        pts = [self.map_pt(float(xs[i]), float(ys[i])) for i in range(max_idx + 1) if ys[i] is not None]
        if len(pts) < 2:
            return
        ctx.save()
        ctx.rectangle(self.pl, self.pt, self.pr - self.pl, self.pb - self.pt)
        ctx.clip()
        ctx.move_to(pts[0][0], self.pb)
        for p in pts:
            ctx.line_to(*p)
        ctx.line_to(pts[-1][0], self.pb)
        ctx.close_path()
        ctx.set_source_rgba(color[0], color[1], color[2], alpha)
        ctx.fill()
        ctx.restore()


# ---------------- Computer Modern MathTex Pre-Renderer (Nordic Blueprint High-Contrast Inks) ----------------
EQUATIONS: dict[str, tuple[str, str, int]] = {
    "radar_vol":  (r"$P_r \propto \dfrac{1}{R^4} \times \left(R^2\,\theta_a\theta_e\,\dfrac{c\tau}{2}\right) \;\propto\; \dfrac{Z}{R^2}$", "#1D4ED8", 30),
    "mds_eq":     (r"$\mathrm{MDS}(R) = \mathrm{MDS}_{1\,\mathrm{km}} + 20\log_{10}(R_{\mathrm{km}})$", "#B45309", 30),
    "z_zdr":      (r"$Z_H = 10\log_{10}\!\left(\sum D_i^6 / V\right) \qquad Z_{DR} = 10\log_{10}\!\left(\dfrac{Z_H}{Z_V}\right)$", "#1D4ED8", 27),
    "rho_hv_eq":  (r"$\rho_{hv} = \dfrac{\left|\langle s_H s_V^* \rangle\right|}{\sqrt{\langle |s_H|^2 \rangle \langle |s_V|^2 \rangle}} \in [0, 1]$", "#0F766E", 28),
    "phi_dp_eq":  (r"$\Phi_{DP}(r) = \arg\!\left(\langle s_H s_V^* \rangle\right) = \phi_H - \phi_V \qquad K_{DP} = \dfrac{1}{2}\dfrac{d\Phi_{DP}}{dr}$", "#B45309", 26),
    "ah_pia":     (r"$A_H = \alpha_H\left(10^{Z_S/10}\right)^{\beta_H} \;\longrightarrow\; \mathrm{PIA}_H(r) = 2\!\int_0^r A_H(s)\,ds$", "#B45309", 28),
    "z_obs_eq":   (r"$Z_{\mathrm{obs}}(r) = Z_S(r) - \mathrm{PIA}_H(r) \qquad Z_{DR,\mathrm{obs}}(r) = Z_{DR} - \mathrm{PIA}_{DP}(r)$", "#DC2626", 26),
    "zdr_flip":   (r"$\mathrm{PIA}_{DP} = 0.145 \times 43\,\mathrm{dB} \approx 6.2\,\mathrm{dB} \;\Longrightarrow\; Z_{DR,\mathrm{obs}} = +2.5 - 6.2 = -3.7\,\mathrm{dB}$", "#DC2626", 24),
    "dilemma":    (r"$R_{\max}\cdot v_{\max} = \dfrac{c\,\lambda}{8} \approx 4.0 \times 10^6\;\mathrm{m^2/s}\;\;\;(\mathrm{S\text{-}band}\;\lambda \approx 10.7\,\mathrm{cm})$", "#1D4ED8", 28),
    "gating_bug": (r"$\mathrm{is\_met} = (\rho_{hv} \geq 0.85)\;\vee\;(Z_S \geq 50\,\mathrm{dBZ})$", "#DC2626", 28),
}


def pre_render_equations(cache_dir: Path) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["mathtext.fontset"] = "cm"

    for key, (tex, color_hex, pt_size) in EQUATIONS.items():
        out_png = cache_dir / f"eq_{key}.png"
        if out_png.exists():
            continue
        fig = plt.figure(figsize=(13, 1.5), dpi=240)
        fig.patch.set_alpha(0.0)
        fig.text(0.5, 0.5, tex, color=color_hex, fontsize=pt_size, ha="center", va="center")
        fig.savefig(str(out_png), dpi=240, transparent=True, bbox_inches="tight", pad_inches=0.10)
        plt.close(fig)


_EQ_SURF_CACHE: dict[str, cairo.ImageSurface] = {}


def draw_eq(
    ctx: cairo.Context,
    cache_dir: Path,
    key: str,
    cx: float,
    cy: float,
    scale: float = 0.54,
    reveal: float = 1.0,
    alpha: float = 1.0,
    boxed: bool = False,
    box_col=BLUE,
    max_w: float = 0.0,
) -> None:
    if alpha <= 0.005 or reveal <= 0.005:
        return
    if key not in _EQ_SURF_CACHE:
        _EQ_SURF_CACHE[key] = cairo.ImageSurface.create_from_png(str(cache_dir / f"eq_{key}.png"))
    surf = _EQ_SURF_CACHE[key]
    if max_w > 0.0 and surf.get_width() * scale > max_w:
        scale = max_w / float(surf.get_width())
    sw = surf.get_width() * scale
    sh = surf.get_height() * scale
    x0 = cx - sw * 0.5
    y0 = cy - sh * 0.5
    if boxed:
        draw_card(ctx, x0 - 22, y0 - 12, sw + 44, sh + 24, stroke_col=box_col, fill_col=CARD_BG, alpha=alpha, r=14, lw=2.0, glow=True)
    ctx.save()
    ctx.rectangle(x0 - 2, y0 - 2, sw * clamp(reveal) + 4, sh + 4)
    ctx.clip()
    ctx.translate(x0, y0)
    ctx.scale(scale, scale)
    ctx.set_source_surface(surf, 0, 0)
    ctx.paint_with_alpha(alpha)
    ctx.restore()
