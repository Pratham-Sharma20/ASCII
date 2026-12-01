import numpy as np
import pytest

from ascii_engine import RAMPS, ImageLoadError, Settings, build_viewer, convert, load_rgba
from ascii_engine.convert import cell_edges, grid_shape, local_mean


def gradient(h=60, w=90):
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    img[..., 3] = 255
    return img


def test_edges_tile_without_gaps():
    for length, n in [(1659, 180), (2212, 97), (10, 10), (7, 3)]:
        e = cell_edges(length, n)
        assert e[0] == 0 and e[-1] == length
        assert (np.diff(e) >= 1).all()


def test_grid_keeps_aspect_ratio():
    rows, cols = grid_shape(1659, 2212, 180, 0.5)
    assert abs((cols * 0.5) / rows - 1659 / 2212) < 0.01


def test_center_color_is_exact_source_pixel():
    img = gradient()
    art = convert(img, Settings(columns=30, color_sampling="center"))
    for r, c in [(0, 0), (3, 7), (art.rows - 1, art.cols - 1)]:
        x0, y0, x1, y1 = art.source_box(r, c)
        assert (art.colors[r, c] == img[(y0 + y1 - 1) // 2, (x0 + x1 - 1) // 2]).all()


def test_mean_color_matches_region_average():
    img = gradient()
    art = convert(img, Settings(columns=30, color_sampling="mean"))
    x0, y0, x1, y1 = art.source_box(2, 5)
    expected = np.rint(img[y0:y1, x0:x1, :3].reshape(-1, 3).mean(axis=0))
    assert np.abs(art.colors[2, 5, :3].astype(float) - expected).max() <= 1


def test_every_character_has_a_color_and_a_box():
    art = convert(gradient(), Settings(columns=40))
    assert art.colors.shape == (art.rows, art.cols, 4)
    assert all(len(line) == art.cols for line in art.lines)


def test_black_is_empty_white_is_dense():
    black = np.zeros((20, 20, 4), np.uint8); black[..., 3] = 255
    white = np.full((20, 20, 4), 255, np.uint8)
    s = Settings(columns=5, auto_contrast=False, detail=0)
    assert set(convert(black, s).text) <= {" ", "\n"}
    assert set(convert(white, s).text) <= {s.ramp[-1], "\n"}


def test_transparent_pixels_do_not_leak_color():
    img = np.zeros((20, 20, 4), np.uint8)
    img[:, :10] = (200, 10, 10, 255)
    img[:, 10:, :3] = 255   # white but fully transparent
    art = convert(img, Settings(columns=2, char_aspect=1.0, color_sampling="mean"))
    assert tuple(art.colors[0, 0]) == (200, 10, 10, 255)
    assert art.colors[0, 1, 3] == 0


def test_bad_inputs_raise_friendly_errors():
    for bad in (b"", b"not an image", b"\x89PNG\r\n\x1a\n" + b"\x00" * 20):
        with pytest.raises(ImageLoadError):
            load_rgba(bad)


def test_portrait_ramp_and_densities_present():
    assert "Portrait (16)" in RAMPS
    art = convert(gradient(), Settings(columns=30, ramp=RAMPS["Portrait (16)"], detail=1.4))
    assert art.densities is not None
    assert art.densities.shape == (art.rows, art.cols)
    assert float(art.densities.min()) >= 0.0 and float(art.densities.max()) <= 1.0
    html, _ = build_viewer(art, display_width=600, theme="dark", keep_revealed=False, shaded=True)
    assert '"tones":' in html and '"shaded":true' in html and '"hoverRadius":50' in html


def test_local_mean_preserves_constant_field():
    field = np.full((12, 24), 0.42, dtype=np.float64)
    blurred = local_mean(field, char_aspect=0.5)
    assert np.allclose(blurred, 0.42)


def test_edge_strokes_detect_thin_horizontal_line():
    # White background with a thin 1px horizontal dark line (1/16 cell height) -> '-' strokes
    img = np.full((80, 80, 4), 255, dtype=np.uint8)
    img[37, 16:64, :3] = 0
    art = convert(
        img,
        Settings(columns=10, char_aspect=0.5, auto_contrast=False, detail=0.0, invert=True, edge_strokes=True),
    )
    assert "-" in art.text
