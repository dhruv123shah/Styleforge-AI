"""StyleForge AI - Streamlit version of the style-transfer app (for free hosting on
Streamlit Community Cloud). Uses the same model files as the Flask app in app.py."""
import io
import sys
from pathlib import Path

import streamlit as st
import torch
from PIL import Image
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from utils.models import VGGEncoder, Decoder  # noqa: E402
from utils.utils import adaptive_instance_normalization  # noqa: E402

IMAGE_SIZE = 512          # shorter side, same as the Flask app
MAX_LONG_SIDE = 1024      # keeps memory use predictable for very wide/tall images

SAMPLE_CONTENT = {
    "Golden Gate Bridge": "content_data/golden_gate.jpg",
    "Chicago skyline": "content_data/chicago.jpg",
    "Sailboat": "content_data/sailboat.jpg",
    "New York": "content_data/newyork.jpg",
    "Flowers": "content_data/flowers.jpg",
    "Modern building": "content_data/modern.jpg",
}
SAMPLE_STYLES = {
    "Pencil sketch": "style_data/sketch.png",
    "Matisse - Woman with a Hat": "style_data/woman_with_hat_matisse.jpg",
    "Mondrian - Composition": "style_data/mondrian_cropped.jpg",
    "Brushstrokes": "style_data/brushstrokes.jpg",
    "The Reservoir at Poitiers": "style_data/the_resevoir_at_poitiers.jpg",
    "Flower of Life": "style_data/flower_of_life.jpg",
    "Contrast of Forms": "style_data/contrast_of_forms.jpg",
    "Scene de Rue": "style_data/scene_de_rue.jpg",
}

st.set_page_config(page_title="StyleForge AI - Neural Style Transfer", page_icon="🎨", layout="wide")


@st.cache_resource(show_spinner="Loading the AI models...")
def load_models():
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = VGGEncoder(str(BASE_DIR / "vgg_normalised.pth")).to(device).eval()
    decoder = Decoder().to(device)
    decoder.load_state_dict(torch.load(BASE_DIR / "experiment" / "final_exp" / "decoder_final.pth",
                                       map_location=device))
    decoder.eval()
    return encoder, decoder, device


def prepare(image: Image.Image) -> Image.Image:
    image = image.convert("RGB")
    w, h = image.size
    scale = IMAGE_SIZE / min(w, h)
    if max(w, h) * scale > MAX_LONG_SIDE:
        scale = MAX_LONG_SIDE / max(w, h)
    return image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.LANCZOS)


def stylize(content: Image.Image, style: Image.Image, alpha: float) -> Image.Image:
    encoder, decoder, device = load_models()
    to_tensor = transforms.ToTensor()
    c = to_tensor(prepare(content)).unsqueeze(0).to(device)
    s = to_tensor(prepare(style)).unsqueeze(0).to(device)
    with torch.no_grad():
        c_feats = encoder(c, is_test=True)
        s_feats = encoder(s, is_test=True)
        t = adaptive_instance_normalization(c_feats, s_feats)
        t = alpha * t + (1 - alpha) * c_feats
        out = decoder(t).cpu().squeeze(0).clamp(0, 1)
    return transforms.ToPILImage()(out)


def image_picker(label, samples, key):
    st.subheader(label)
    source = st.radio("Source", ["Sample", "Upload"], horizontal=True, key=f"{key}_src",
                      label_visibility="collapsed")
    if source == "Upload":
        file = st.file_uploader(f"Upload a {label.lower()}", type=["png", "jpg", "jpeg"], key=f"{key}_file")
        image = Image.open(file) if file else None
    else:
        name = st.selectbox(f"Choose a sample {label.lower()}", list(samples), key=f"{key}_sample")
        image = Image.open(BASE_DIR / samples[name])
    if image is not None:
        st.image(image, use_container_width=True)
    return image


st.title("🎨 StyleForge AI")
st.markdown("Repaint any photo in the style of an artwork with **neural style transfer** "
            "(AdaIN: Adaptive Instance Normalization).")

col_content, col_style = st.columns(2)
with col_content:
    content_image = image_picker("Content image", SAMPLE_CONTENT, "content")
with col_style:
    style_image = image_picker("Style image", SAMPLE_STYLES, "style")

alpha = st.slider("Style strength", 0.0, 1.0, 1.0, 0.1,
                  help="0 keeps the original photo, 1 applies the full style.")

if st.button("✨ Transfer Style", type="primary", use_container_width=True,
             disabled=content_image is None or style_image is None):
    with st.spinner("Painting your image..."):
        try:
            st.session_state.result = stylize(content_image, style_image, alpha)
        except Exception as exc:
            st.session_state.result = None
            st.error(f"Style transfer failed: {exc}")

result = st.session_state.get("result")
if result is not None:
    st.subheader("Result")
    st.image(result, use_container_width=True)
    buf = io.BytesIO()
    result.save(buf, format="PNG")
    st.download_button("Download result", buf.getvalue(), file_name="styleforge_result.png",
                       mime="image/png")

with st.expander("How does it work?"):
    st.markdown(
        "- A pretrained **VGG-19** network extracts features from both images.\n"
        "- **AdaIN** shifts the photo's features to match the style's mean and variance.\n"
        "- A **decoder** trained for this project (on COCO 2017 photos and paintings) turns the "
        "result back into an image.\n\n"
        "Method: Huang & Belongie, *Arbitrary Style Transfer in Real-time with Adaptive Instance "
        "Normalization*, ICCV 2017."
    )
