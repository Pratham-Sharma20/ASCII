"""Streamlit front end: upload -> ASCII conversion -> interactive color reveal."""
import hashlib

import streamlit as st
import streamlit.components.v1 as components

from ascii_engine import RAMPS, ImageLoadError, Settings, build_viewer, convert, load_rgba

st.set_page_config(page_title="ASCII Reveal", layout="wide")


@st.cache_resource(max_entries=2, show_spinner="Decoding image...")
def decode(data: bytes):
    return load_rgba(data)


@st.cache_data(max_entries=8, show_spinner="Converting...")
def build(file_key: str, _rgba, settings: Settings):
    # file_key stands in for the (unhashed) pixel array when Streamlit builds the cache key
    return convert(_rgba, settings)


st.title("ASCII Reveal")
st.caption("Your image as monochrome ASCII. Hover a character to see the original color of the pixels it came from.")

upload = st.file_uploader("Image", type=["png", "jpg", "jpeg", "webp", "bmp", "gif", "tif", "tiff"])
if upload is None:
    st.info("Upload an image to begin.")
    st.stop()

data = upload.getvalue()
try:
    rgba = decode(data)
except ImageLoadError as err:
    st.error(f"Couldn't open {upload.name}: {err} Try uploading it again or export it as PNG or JPEG.")
    st.stop()

with st.sidebar:
    st.header("Resolution")
    columns = st.slider("Characters per row", 40, 500, 220, step=10)
    aspect = st.slider("Glyph width / height", 0.35, 0.80, 0.50, step=0.01,
                       help="Monospace glyphs are taller than wide. 0.5 suits most fonts.")

    st.header("Characters")
    ramp_name = st.selectbox("Density ramp", [*RAMPS, "Custom"])
    ramp = RAMPS.get(ramp_name) or st.text_input("Custom ramp, sparse to dense", value=" .:-=+*#%@")
    edge_strokes = st.checkbox(
        "Sub-cell edge strokes",
        value=True,
        help="Detects thin hair strands and fine edges at 4x4 sub-cell resolution and draws directional strokes (- / | \\).",
    )

    st.header("Tone")
    auto_contrast = st.checkbox("Stretch contrast", value=True)
    gamma = st.slider("Gamma", 0.4, 2.5, 1.0, step=0.05, help="Below 1 brightens, above 1 darkens.")
    detail = st.slider("Detail boost", 0.0, 3.0, 1.4, step=0.1,
                       help="Sharpens local contrast in the character choice only. Hover colors are never touched.")
    invert = st.checkbox("Invert tones", value=False)

    st.header("Hover color")
    sampling_label = st.radio("Sampled from", ["Center pixel", "Region mean"],
                              help="Center pixel returns an exact source value. Region mean averages every "
                                   "source pixel behind the character (alpha-weighted).")

    st.header("Display")
    theme = st.radio("Background", ["dark", "light"], horizontal=True)
    width = st.slider("Width (px)", 600, 1600, 900, step=50)
    shaded = st.checkbox("Shaded monochrome", value=True,
                         help="Modulates monochrome character brightness by cell tone for smoother gradients.")
    keep = st.checkbox("Keep colors after hover", value=False)

if len(set(ramp)) < 2:
    st.error("The custom ramp needs at least two different characters.")
    st.stop()

settings = Settings(
    columns=columns,
    char_aspect=aspect,
    ramp=ramp,
    color_sampling="center" if sampling_label == "Center pixel" else "mean",
    auto_contrast=auto_contrast,
    gamma=gamma,
    detail=detail,
    # dense characters mean "bright" on a dark page and "dark" on a light page
    invert=invert != (theme == "light"),
    edge_strokes=edge_strokes,
)

art = build(hashlib.sha1(data).hexdigest(), rgba, settings)
html, height = build_viewer(art, display_width=width, theme=theme, keep_revealed=keep, shaded=shaded)

src_w, src_h = art.source_size
x0, y0, x1, y1 = art.source_box(0, 0)
st.caption(f"{src_w} x {src_h} px source, {art.cols} x {art.rows} characters, about {x1 - x0} x {y1 - y0} source px per character.")

# st.iframe replaces the deprecated components.html on current Streamlit releases
if hasattr(st, "iframe"):
    st.iframe(html, height=height)
else:
    components.html(html, height=height, scrolling=True)

left, right = st.columns([1, 4])
left.download_button("Download .txt", art.text, file_name="ascii_art.txt", mime="text/plain")
with right.expander("Original image"):
    st.image(data)
