"""
Generate a full-viewport topographic SVG background and embed it into demo_app.py.

Run from the repository root:
    python3 tools/generate_background.py
"""

import os
import re
import urllib.parse
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# generator parameters
SEED = 42
WIDTH = 1920
HEIGHT = 1080
GRID_W = 240
GRID_H = 135

N_HILLS = 5
N_LEVELS = 20
CHAIKIN_STEPS = 2

LINE_WIDTH = 2.1
INDEX_LINE_WIDTH = 3.2
INDEX_EVERY = 4
RIBBON_WIDTH = 3.4

COLOR_LINE_LEFT = "#C99379"
COLOR_LINE_RIGHT = "#7D7585"
COLOR_BAND_LEFT = "#4A1C22"
COLOR_BAND_RIGHT = "#2B3047"
COLOR_RIBBON = "#FBB45E"

LINE_OPACITY = 0.13
INDEX_LINE_OPACITY = 0.16
BAND_OPACITY = 0.095
RIBBON_OPACITY = 0.135


def build_scalar_field(seed: int, n_hills: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """build a smooth 2d elevation field with gentle domain warping."""
    rng = np.random.default_rng(seed)
    xs = np.linspace(0.0, WIDTH, GRID_W)
    ys = np.linspace(0.0, HEIGHT, GRID_H)
    X, Y = np.meshgrid(xs, ys)

    # normalized coordinates in [0, 1]
    u = X / WIDTH
    v = Y / HEIGHT

    # gentle domain warp so contours flow organically
    warp_x = (
        0.08 * np.sin(2.0 * np.pi * (0.9 * v + 0.15))
        + 0.05 * np.cos(2.0 * np.pi * (0.7 * u + 0.6 * v + 0.3))
    )
    warp_y = (
        0.08 * np.cos(2.0 * np.pi * (0.8 * u + 0.25))
        + 0.05 * np.sin(2.0 * np.pi * (0.6 * u - 0.8 * v + 0.1))
    )
    uw = u + warp_x
    vw = v + warp_y

    # sum of low-frequency gaussian hills/valleys and broad waves
    field = (
        0.45 * np.sin(2.0 * np.pi * (0.65 * uw + 0.35 * vw))
        + 0.30 * np.cos(2.0 * np.pi * (0.45 * uw - 0.55 * vw + 0.2))
    )
    for idx in range(n_hills):
        cx = rng.uniform(0.12, 0.88)
        cy = rng.uniform(0.12, 0.88)
        sx = rng.uniform(0.18, 0.34)
        sy = rng.uniform(0.20, 0.36)
        sign = 1.0 if idx % 2 == 0 else -1.0
        amp = sign * rng.uniform(0.65, 1.15)
        field += amp * np.exp(-(((uw - cx) ** 2) / (2.0 * sx ** 2) + ((vw - cy) ** 2) / (2.0 * sy ** 2)))

    field = (field - field.min()) / max(float(field.max() - field.min()), 1e-8)
    return X, Y, field


def chaikin_smooth(pts: np.ndarray, iterations: int = 2, closed: bool = False) -> np.ndarray:
    """smooth a polyline using chaikin corner-cutting."""
    if len(pts) < 3 or iterations <= 0:
        return pts
    arr = pts.copy()
    for _ in range(iterations):
        if closed:
            p0 = arr
            p1 = np.roll(arr, -1, axis=0)
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            out = np.empty((len(arr) * 2, 2), dtype=np.float64)
            out[0::2] = q
            out[1::2] = r
            arr = out
        else:
            p0 = arr[:-1]
            p1 = arr[1:]
            q = 0.75 * p0 + 0.25 * p1
            r = 0.25 * p0 + 0.75 * p1
            out = np.empty((len(p0) * 2 + 2, 2), dtype=np.float64)
            out[0] = arr[0]
            out[1:-1:2] = q
            out[2:-1:2] = r
            out[-1] = arr[-1]
            arr = out
    return arr


def points_to_path(pts: np.ndarray, closed: bool = False) -> str:
    """format 2d coordinates into a compact svg path string."""
    if len(pts) < 2:
        return ""
    coords = [f"{p[0]:.1f},{p[1]:.1f}" for p in pts]
    path = "M" + coords[0] + "L" + "L".join(coords[1:])
    if closed:
        path += "Z"
    return path


def generate_svg() -> str:
    """extract iso-contours and alternating bands into one 1920x1080 svg."""
    X, Y, Z = build_scalar_field(SEED, N_HILLS)
    levels = np.linspace(0.06, 0.94, N_LEVELS)

    fig, ax = plt.subplots()
    cs_lines = ax.contour(X, Y, Z, levels=levels)
    cs_bands = ax.contourf(X, Y, Z, levels=levels)

    band_paths: List[str] = []
    for level_idx, seg_list in enumerate(cs_bands.allsegs):
        if level_idx % 2 != 0:
            continue
        for seg in seg_list:
            if len(seg) < 6:
                continue
            pts = seg[::2] if len(seg) > 24 else seg
            smooth = chaikin_smooth(pts, iterations=1, closed=True)
            d = points_to_path(smooth, closed=True)
            if d:
                band_paths.append(d)

    thin_paths: List[str] = []
    index_paths: List[str] = []
    for level_idx, seg_list in enumerate(cs_lines.allsegs):
        is_index = (level_idx % INDEX_EVERY == 0)
        for seg in seg_list:
            if len(seg) < 5:
                continue
            closed = float(np.linalg.norm(seg[0] - seg[-1])) < 4.0
            pts = seg[::2] if len(seg) > 20 else seg
            smooth = chaikin_smooth(pts, iterations=CHAIKIN_STEPS, closed=closed)
            d = points_to_path(smooth, closed=closed)
            if d:
                if is_index:
                    index_paths.append(d)
                else:
                    thin_paths.append(d)

    plt.close(fig)

    # layer c: two large continuous looping accent ribbons near top-right and bottom-left
    ribbon_top_right = (
        "M1440,-60 C1540,120 1830,170 1790,340 "
        "C1750,490 1510,410 1560,260 C1610,110 1850,140 1980,310"
    )
    ribbon_bottom_left = (
        "M-60,720 C140,640 370,790 280,950 "
        "C195,1095 -10,980 75,835 C160,690 420,760 470,1130"
    )

    svg_parts = [
        f"<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 {WIDTH} {HEIGHT}' preserveAspectRatio='xMidYMid slice'>",
        "<defs>",
        f"<linearGradient id='lineGrad' x1='0%' y1='0%' x2='100%' y2='0%'>"
        f"<stop offset='0%' stop-color='{COLOR_LINE_LEFT}'/>"
        f"<stop offset='100%' stop-color='{COLOR_LINE_RIGHT}'/>"
        f"</linearGradient>",
        f"<linearGradient id='bandGrad' x1='0%' y1='0%' x2='100%' y2='0%'>"
        f"<stop offset='0%' stop-color='{COLOR_BAND_LEFT}'/>"
        f"<stop offset='100%' stop-color='{COLOR_BAND_RIGHT}'/>"
        f"</linearGradient>",
        "</defs>",
        # layer b: soft alternating shade bands
        f"<g fill='url(#bandGrad)' fill-opacity='{BAND_OPACITY}' fill-rule='evenodd'>",
        "".join(f"<path d='{d}'/>" for d in band_paths),
        "</g>",
        # layer a: thin topographic contour lines + thicker index lines
        f"<g fill='none' stroke='url(#lineGrad)' stroke-linecap='round' stroke-linejoin='round'>",
        f"<path d='{' '.join(thin_paths)}' stroke-width='{LINE_WIDTH}' stroke-opacity='{LINE_OPACITY}'/>",
        f"<path d='{' '.join(index_paths)}' stroke-width='{INDEX_LINE_WIDTH}' stroke-opacity='{INDEX_LINE_OPACITY}'/>",
        "</g>",
        # layer c: subtle looping accent ribbons
        f"<g fill='none' stroke='{COLOR_RIBBON}' stroke-width='{RIBBON_WIDTH}' "
        f"stroke-opacity='{RIBBON_OPACITY}' stroke-linecap='round'>",
        f"<path d='{ribbon_top_right}'/>",
        f"<path d='{ribbon_bottom_left}'/>",
        "</g>",
        "</svg>",
    ]
    return "".join(svg_parts)


def update_demo_app(data_uri: str) -> None:
    """replace BG_PATTERN_DATA_URI inside demo_app.py."""
    repo_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    app_path = os.path.join(repo_dir, "demo_app.py")
    with open(app_path, "r", encoding="utf-8") as handle:
        content = handle.read()

    replacement = f'BG_PATTERN_DATA_URI = "{data_uri}"'
    updated, count = re.subn(
        r'^BG_PATTERN_DATA_URI\s*=\s*".*"$',
        lambda _: replacement,
        content,
        count=1,
        flags=re.MULTILINE,
    )
    if count == 0:
        raise SystemExit("Could not find BG_PATTERN_DATA_URI in demo_app.py")

    with open(app_path, "w", encoding="utf-8") as handle:
        handle.write(updated)
    print(f"Updated BG_PATTERN_DATA_URI in {app_path} ({len(data_uri)} chars)")


def main() -> None:
    svg_text = generate_svg()
    encoded = urllib.parse.quote(svg_text, safe="")
    data_uri = f"data:image/svg+xml,{encoded}"
    update_demo_app(data_uri)


if __name__ == "__main__":
    main()