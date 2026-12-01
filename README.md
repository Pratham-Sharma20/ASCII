# ASCII Reveal

Turns an uploaded image into monochrome ASCII art. Hovering a character shows the original
color of the source pixels it was generated from. Only that character changes, and it goes
back to monochrome when the cursor leaves.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Run the tests with `pytest`.

## Layout

```
app.py                    Streamlit UI: upload, controls, caching
ascii_engine/
  loader.py               safe decode to an untouched RGBA array
  convert.py              grid cutting, region stats, tone mapping, char + color maps
  renderer.py             packs the result into a self-contained HTML page
  viewer.html             canvas renderer and hover logic (plain JS, no dependencies)
tests/test_convert.py     mapping and sampling checks
```

## How pixels map to characters

The image is cut into `rows x cols` rectangles. Cell `(r, c)` covers source pixels
`y_edges[r]:y_edges[r+1]`, `x_edges[c]:x_edges[c+1]`. Cells tile the image with no gaps or
overlap, so every character has exactly one source region and every pixel feeds one character.
The hover readout prints that region's coordinates.

- **Rows** are derived from the glyph aspect (default 0.5, width / height) so the output keeps
  the image's proportions in a monospace font.
- **Character choice** uses the area-averaged luminance (Rec. 709) of the cell, then optional
  contrast stretch, detail boost and gamma. These only affect which glyph is picked.
- **Hover color** is never tone-mapped. Two sampling strategies:
  - *Center pixel* (default): the RGBA value of the pixel at the middle of the cell, exact.
  - *Region mean*: the alpha-weighted mean RGB of all pixels in the cell, rounded to 8 bits.
- **Alpha** is kept. Transparent pixels don't contribute color and show up as empty glyphs.
- The only geometric change on load is applying the EXIF orientation tag. There is no resize,
  ICC conversion or color correction.

## Performance

Conversion is vectorized (`np.add.reduceat` over row bands, so big photos don't need a full
float copy). The browser draws the whole artwork to one canvas once. Hovering repaints a
single clipped cell and does no DOM work, so tens of thousands of characters stay responsive.
Colors reach the browser as one packed RGBA byte string indexed by `row * cols + col`.

## Notes

- Colors on hover are the true source values, so a dark color on the dark background is dim.
  Switch to the light background to see dark areas clearly.
- On the light background the tone mapping flips automatically so dense characters still
  cover the dark parts of the picture.
- "Keep colors after hover" leaves visited characters colored until you press Clear.
