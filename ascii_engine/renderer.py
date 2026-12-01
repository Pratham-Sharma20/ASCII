"""Package an AsciiArt into a self-contained HTML page for st.components.v1.html."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from .convert import AsciiArt

_TEMPLATE = (Path(__file__).with_name("viewer.html")).read_text(encoding="utf-8")

THEMES = {
    "dark": {"bg": "#111111", "ink": "#d6d6d6", "muted": "#8a8a8a", "rule": "#2a2a2a"},
    "light": {"bg": "#f2f2ef", "ink": "#1c1c1c", "muted": "#6b6b6b", "rule": "#d8d8d4"},
}
READOUT_HEIGHT = 56


def build_viewer(
    art: AsciiArt,
    *,
    display_width: int,
    theme: str,
    keep_revealed: bool,
    shaded: bool = True,
    hover_radius: int = 50,
):
    """Return (html, iframe_height). Colors travel as one packed RGBA byte string."""
    t = THEMES[theme]
    if art.densities is not None:
        tone_bytes = np.rint(np.clip(art.densities, 0, 1) * 255).astype(np.uint8).tobytes()
    else:
        tone_bytes = np.full((art.rows, art.cols), 255, dtype=np.uint8).tobytes()

    payload = {
        "cols": art.cols,
        "rows": art.rows,
        "aspect": art.char_aspect,
        "width": display_width,
        "lines": art.lines,
        "rgba": base64.b64encode(art.colors.tobytes()).decode("ascii"),
        "tones": base64.b64encode(tone_bytes).decode("ascii"),
        "xe": art.x_edges.tolist(),
        "ye": art.y_edges.tolist(),
        "keep": keep_revealed,
        "shaded": shaded,
        "hoverRadius": hover_radius,
        "theme": theme,
        "bg": t["bg"],
        "ink": t["ink"],
    }
    # "</" inside a <script> block could end it early; ASCII art contains plenty of "/"
    data = json.dumps(payload, separators=(",", ":")).replace("</", "<\\/")

    html = _TEMPLATE.replace("/*__PAYLOAD__*/null", data)
    for key, value in t.items():
        html = html.replace(f"__{key.upper()}__", value)

    canvas_height = display_width * art.rows / (art.cols * art.char_aspect)
    return html, int(canvas_height) + READOUT_HEIGHT
