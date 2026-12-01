"""Image -> ASCII grid, with a one-to-one map from every character to source pixels.

Mapping model
-------------
The source image (W x H) is cut into `rows x cols` rectangular cells. Cell (r, c)
covers source pixels  y_edges[r]:y_edges[r+1]  x  x_edges[c]:x_edges[c+1].
Every character in the output belongs to exactly one cell, and the cells tile the
image without gaps or overlap, so each source pixel feeds exactly one character.

Two things are computed per cell:
  * tone  - always from the region mean (area average), so the character choice
            reflects everything inside the cell, not one noisy pixel;
  * color - what the character shows on hover. Either the region mean or the
            exact center pixel (user choice). The color is never tone-mapped.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

# Ordered sparse -> dense. The first character should be a space.
RAMPS: dict[str, str] = {
    "Detailed (70)": "$@B%8&WM#*oahkbdpqwmZO0QLCJUYXzcvunxrjft/\\|()1{}[]?-_+~<>i!lI;:,\"^`'. "[::-1],
    "Portrait (16)": "  .:-~=+*?!7%8@0",
    "Classic (10)": " .:-=+*#%@",
    "Minimal (6)": " .:+#@",
    "Blocks": " ░▒▓█",
}

LUMA = np.array([0.2126, 0.7152, 0.0722])  # Rec. 709 weights
BAND_ROWS = 16  # cell rows processed at once, keeps float copies of big images small


@dataclass(frozen=True)
class Settings:
    columns: int = 180
    char_aspect: float = 0.5        # glyph cell width / height
    ramp: str = RAMPS["Detailed (70)"]
    color_sampling: str = "center"  # "center" or "mean"
    auto_contrast: bool = True
    gamma: float = 1.0              # <1 brightens, >1 darkens
    detail: float = 0.0             # local contrast boost on the tone only
    invert: bool = False
    edge_strokes: bool = True       # sub-cell directional strokes for thin strands/edges


@dataclass(frozen=True, eq=False)
class AsciiArt:
    lines: tuple[str, ...]
    colors: np.ndarray              # (rows, cols, 4) uint8, original RGBA per character
    x_edges: np.ndarray
    y_edges: np.ndarray
    source_size: tuple[int, int]    # (width, height)
    char_aspect: float
    densities: np.ndarray | None = None  # (rows, cols) float32 in 0..1, tone per character

    @property
    def rows(self) -> int:
        return len(self.lines)

    @property
    def cols(self) -> int:
        return len(self.lines[0])

    @property
    def text(self) -> str:
        return "\n".join(self.lines)

    def source_box(self, row: int, col: int) -> tuple[int, int, int, int]:
        """(x0, y0, x1, y1) of the source pixels behind one character."""
        return (int(self.x_edges[col]), int(self.y_edges[row]),
                int(self.x_edges[col + 1]), int(self.y_edges[row + 1]))


def grid_shape(width: int, height: int, columns: int, char_aspect: float) -> tuple[int, int]:
    """Rows and columns that keep the image's aspect ratio for non-square glyphs."""
    columns = int(np.clip(columns, 1, width))
    cell_w = width / columns
    cell_h = cell_w / char_aspect          # glyphs are taller than wide
    rows = int(np.clip(round(height / cell_h), 1, height))
    return rows, columns


def cell_edges(length: int, n: int) -> np.ndarray:
    """n+1 integer boundaries splitting `length` pixels into n non-empty runs."""
    return np.round(np.linspace(0, length, n + 1)).astype(np.int64)


def region_stats(rgba: np.ndarray, y_edges: np.ndarray, x_edges: np.ndarray):
    """Alpha-weighted mean color and mean alpha of every cell, fully vectorized.

    Colors are premultiplied before summing so fully transparent pixels (whose RGB
    is arbitrary) don't pollute the average. For opaque images this is a plain mean.
    """
    rows, cols = len(y_edges) - 1, len(x_edges) - 1
    sums = np.zeros((rows, cols, 4))
    x_starts = x_edges[:-1]

    for r0 in range(0, rows, BAND_ROWS):
        r1 = min(rows, r0 + BAND_ROWS)
        top, bottom = y_edges[r0], y_edges[r1]
        band = rgba[top:bottom].astype(np.float32)
        alpha = band[..., 3:4] / 255
        band[..., :3] *= alpha
        band[..., 3:4] = alpha
        # reduceat sums the runs that start at each index: rows first, then columns
        per_row = np.add.reduceat(band, y_edges[r0:r1] - top, axis=0, dtype=np.float64)
        sums[r0:r1] = np.add.reduceat(per_row, x_starts, axis=1)

    alpha_sum = sums[..., 3:4]
    rgb = np.divide(sums[..., :3], alpha_sum, out=np.zeros((rows, cols, 3)), where=alpha_sum > 0)
    pixel_count = np.outer(np.diff(y_edges), np.diff(x_edges))
    return rgb, alpha_sum[..., 0] / pixel_count * 255


def _box_blur_1d(a: np.ndarray, radius: int, axis: int) -> np.ndarray:
    """Fast O(N) edge-padded 1D box blur along `axis`."""
    if radius <= 0:
        return a
    pad_width = [(0, 0)] * a.ndim
    pad_width[axis] = (radius, radius)
    p = np.pad(a, pad_width, mode="edge")
    zero_shape = list(p.shape)
    zero_shape[axis] = 1
    cs = np.concatenate(
        [np.zeros(zero_shape, dtype=np.float64), np.cumsum(p, axis=axis, dtype=np.float64)],
        axis=axis,
    )
    win = 2 * radius + 1
    if axis == 0:
        return (cs[win:] - cs[:-win]) / win
    return (cs[:, win:] - cs[:, :-win]) / win


def local_mean(a: np.ndarray, char_aspect: float, ry: int = 2) -> np.ndarray:
    """Aspect-aware local mean (e.g. 5x9 cells when char_aspect=0.5) so the window is ~square in pixels."""
    rx = max(2, int(round(ry / max(char_aspect, 0.1))))
    return _box_blur_1d(_box_blur_1d(a, ry, axis=0), rx, axis=1)


def tone_map(lum: np.ndarray, alpha: np.ndarray, s: Settings) -> np.ndarray:
    """Turn luminance (0..1) into character density (0..1). Affects glyphs only."""
    d = lum * alpha                      # transparent cells fall to the emptiest glyph
    if s.detail:
        d = np.clip(d + s.detail * (d - local_mean(d, s.char_aspect)), 0, 1)
    if s.auto_contrast:
        lo, hi = np.percentile(d, (3, 97))
        if hi > lo:
            d = np.clip((d - lo) / (hi - lo), 0, 1)
    d = d ** s.gamma
    return 1 - d if s.invert else d


def _apply_edge_strokes(
    rgba: np.ndarray,
    chars: np.ndarray,
    density: np.ndarray,
    s: Settings,
) -> None:
    """Detect thin high-contrast strands/edges in sparse cells at 4x4 sub-cell resolution.

    Inspired by animated-ASCII-portrait's flyaway detection: thin strands that would
    otherwise average out to a space are oriented using the local 2nd-moment tensor
    and rendered as directional strokes (-, /, |, \\, ~).
    """
    rows, cols = chars.shape
    h, w = rgba.shape[:2]
    sub = 4
    sy = np.round(np.linspace(0, h - 1, rows * sub)).astype(np.intp)
    sx = np.round(np.linspace(0, w - 1, cols * sub)).astype(np.intp)
    patch = rgba[sy[:, None], sx[None, :]]

    sub_alpha = patch[..., 3].astype(np.float32) / 255.0
    sub_lum = (patch[..., :3].astype(np.float32) @ LUMA) / 255.0
    sub_d = sub_lum * sub_alpha

    # Reshape into (rows, sub, cols, sub) -> (rows, cols, sub, sub)
    cells_d = sub_d.reshape(rows, sub, cols, sub).transpose(0, 2, 1, 3)
    cells_a = sub_alpha.reshape(rows, sub, cols, sub).transpose(0, 2, 1, 3)

    if s.invert:
        # Light background: thin dark strands stand out below the cell's bright pixels
        ref = cells_d.max(axis=(2, 3), keepdims=True)
        active = (ref - cells_d > 0.22) & (cells_a > 0.5)
    else:
        # Dark background: thin bright strands stand out above the cell's dark pixels
        ref = cells_d.min(axis=(2, 3), keepdims=True)
        active = (cells_d - ref > 0.22) & (cells_a > 0.5)

    cover = active.mean(axis=(2, 3))
    candidates = np.argwhere((density < 0.14) & (cover >= 0.06) & (cover <= 0.55))
    if candidates.size == 0:
        return

    active_grid = active.transpose(0, 2, 1, 3).reshape(rows * sub, cols * sub)
    sh, sw = active_grid.shape

    for r, c in candidates:
        y0, y1 = max(0, (r - 1) * sub), min(sh, (r + 2) * sub)
        x0, x1 = max(0, (c - 1) * sub), min(sw, (c + 2) * sub)
        ys, xs = np.nonzero(active_grid[y0:y1, x0:x1])
        if ys.size < 2:
            continue
        X = xs.astype(np.float64) * s.char_aspect
        Y = ys.astype(np.float64)
        mx, my = X.mean(), Y.mean()
        cxx = float(np.mean(X * X) - mx * mx)
        cyy = float(np.mean(Y * Y) - my * my)
        cxy = float(np.mean(X * Y) - mx * my)

        spread = math.hypot(cxx - cyy, 2.0 * cxy) / (cxx + cyy + 1e-6)
        ch = "~"
        if spread > 0.35:
            angle = 0.5 * math.atan2(2.0 * cxy, cxx - cyy)
            a = angle % math.pi
            if a < math.pi / 8 or a > 7 * math.pi / 8:
                ch = "-"
            elif a < 3 * math.pi / 8:
                ch = "\\"
            elif a < 5 * math.pi / 8:
                ch = "|"
            else:
                ch = "/"

        chars[r, c] = ch
        density[r, c] = float(np.clip(cover[r, c] * 1.5, 0.22, 0.65))


def convert(rgba: np.ndarray, s: Settings) -> AsciiArt:
    if len(s.ramp) < 2:
        raise ValueError("The character ramp needs at least two characters.")
    if s.color_sampling not in ("center", "mean"):
        raise ValueError("color_sampling must be 'center' or 'mean'.")

    h, w = rgba.shape[:2]
    rows, cols = grid_shape(w, h, s.columns, s.char_aspect)
    y_edges, x_edges = cell_edges(h, rows), cell_edges(w, cols)

    mean_rgb, mean_alpha = region_stats(rgba, y_edges, x_edges)

    # tone -> character
    density = tone_map(mean_rgb @ LUMA / 255, mean_alpha / 255, s).astype(np.float32)
    ramp = np.array(list(s.ramp))
    chars = ramp[np.rint(density * (len(ramp) - 1)).astype(np.intp)]

    if s.edge_strokes:
        _apply_edge_strokes(rgba, chars, density, s)

    lines = tuple("".join(row) for row in chars)

    # hover color: untouched source values
    if s.color_sampling == "center":
        cy = (y_edges[:-1] + y_edges[1:] - 1) // 2
        cx = (x_edges[:-1] + x_edges[1:] - 1) // 2
        colors = rgba[cy[:, None], cx[None, :]]
    else:
        colors = np.rint(np.dstack([mean_rgb, mean_alpha])).astype(np.uint8)

    return AsciiArt(
        lines,
        np.ascontiguousarray(colors),
        x_edges,
        y_edges,
        (w, h),
        s.char_aspect,
        np.ascontiguousarray(density),
    )
