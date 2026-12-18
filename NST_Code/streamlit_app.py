"""StyleForge AI - Streamlit version of the style-transfer app (for free hosting on
Streamlit Community Cloud). Uses the same model files and visual design as the Flask app."""
import base64
import html
import io
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
import torch
from PIL import Image
from torchvision import transforms

BASE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE_DIR))
from utils.models import VGGEncoder, Decoder  # noqa: E402
from utils.utils import adaptive_instance_normalization  # noqa: E402

IMAGE_SIZE = 512          # shorter side, same as the Flask app
MAX_LONG_SIDE = 1024      # keeps memory use predictable for very wide/tall images
GITHUB_URL = "https://github.com/dhruv123shah"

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
EXAMPLES = [
    ("examples/golden_gate.jpg", "examples/sketch.png", "examples/stylized_golden_gate_sketch.jpg",
     "Golden Gate Bridge", "Pencil sketch"),
    ("examples/chicago.jpg", "examples/woman_with_hat_matisse.jpg", "examples/stylized_chicago_matisse.jpg",
     "Chicago skyline", "Matisse, Woman with a Hat"),
]
FAQS = [
    ("1. Is it a pretrained model?",
     "No. The VGG-19 encoder is pretrained, but the decoder that paints the result was trained for this "
     "project with the AdaIN (Adaptive Instance Normalization) method."),
    ("2. Is it a free platform?", "Yes. It is a free demo project; uploaded images are only used to create your result."),
    ("3. Which styles of painting can be used?",
     "You can use almost any painting style image (impressionist, abstract, cubist, watercolor, sketch, and more) "
     "as the style reference."),
    ("4. Tech stack of the project?", "Python, PyTorch, Streamlit (and a Flask version for running locally)."),
    ("5. Which dataset / how big data?",
     "The decoder was trained on photos from the COCO 2017 dataset (content) and a collection of paintings (styles)."),
]

st.set_page_config(page_title="StyleForge AI - Neural Style Transfer", page_icon="🎨", layout="wide",
                   initial_sidebar_state="collapsed")

# ----------------------------------------------------------------------------- styling
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Orbitron:wght@400;700&family=Inter:wght@300;400;600&display=swap');
@import url('https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.0.0/css/all.min.css');

html, body, .stApp, .stApp p, .stApp label, .stApp span, .stApp div, .stApp button { font-family: 'Inter', sans-serif; }
.stApp {
    background-color: #0f172a; color: #e2e8f0;
    background-image: linear-gradient(rgba(15, 23, 42, 0.9), rgba(15, 23, 42, 0.95)),
        url('https://images.unsplash.com/photo-1620641788421-7a1c342ea42e?q=80&w=1974&auto=format&fit=crop');
    background-size: cover; background-attachment: fixed; background-position: center;
}
header[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
.block-container { padding-top: 4.5rem !important; padding-bottom: 0 !important; max-width: 1140px !important; position: relative; z-index: 1; }
.stHtml, iframe[height="0"] { position: absolute; }

/* ambient effects */
.orb { position: fixed; border-radius: 50%; filter: blur(100px); z-index: 0; opacity: 0.4; pointer-events: none;
       animation: floatOrb 15s infinite ease-in-out alternate; }
.orb-1 { top: -10%; left: -10%; width: 600px; height: 600px; background: radial-gradient(circle, #4f46e5, transparent 70%); }
.orb-2 { bottom: -10%; right: -10%; width: 500px; height: 500px; background: radial-gradient(circle, #c084fc, transparent 70%); animation-delay: -5s; }
.orb-3 { top: 40%; left: 40%; width: 300px; height: 300px; background: radial-gradient(circle, #f472b6, transparent 70%); animation-delay: -10s; opacity: 0.2; }
@keyframes floatOrb { 0% { transform: translate(0, 0) scale(1); } 100% { transform: translate(50px, 50px) scale(1.1); } }
.scanlines { position: fixed; inset: 0; pointer-events: none; z-index: 9998; opacity: 0.6;
    background: linear-gradient(to bottom, rgba(255,255,255,0), rgba(255,255,255,0) 50%, rgba(0,0,0,0.2) 50%, rgba(0,0,0,0.2));
    background-size: 100% 4px; }

/* navbar */
.sf-nav { position: fixed; top: 0; left: 0; right: 0; z-index: 999; background: rgba(15, 23, 42, 0.8);
          backdrop-filter: blur(10px); border-bottom: 1px solid rgba(255,255,255,0.05); }
.sf-nav-inner { max-width: 1140px; margin: 0 auto; padding: 0.8rem 1.5rem; display: flex; align-items: center; justify-content: space-between; }
.sf-brand { font-family: 'Orbitron', sans-serif !important; font-weight: 700; font-size: 1.5rem;
            background: linear-gradient(to right, #818cf8, #c084fc); -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.sf-brand i { -webkit-text-fill-color: #a78bfa; margin-right: 0.5rem; }
.sf-links a { color: #e2e8f0 !important; text-decoration: none !important; font-weight: 500; margin-left: 1.5rem; position: relative; transition: color .3s; }
.sf-links a:hover { color: #818cf8 !important; }
.sf-links a::after { content: ''; position: absolute; width: 0; height: 2px; bottom: -3px; left: 0; background: #818cf8; transition: width .3s; }
.sf-links a:hover::after { width: 100%; }

/* header */
.sf-header { text-align: center; padding: 3rem 0 2.5rem; }
.sf-header h1 { font-family: 'Orbitron', sans-serif !important; font-weight: 700; font-size: 3.5rem; margin: 0 0 1rem 0; padding: 0;
    background: linear-gradient(to right, #818cf8, #c084fc, #f472b6); -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    text-shadow: 0 0 30px rgba(192, 132, 252, 0.3); }
.sf-typing { display: inline-block; font-size: 1.25rem; color: #94a3b8; white-space: nowrap; overflow: hidden; width: 0;
    border-right: 2px solid rgba(255,255,255,0.75); animation: typing 3.5s steps(40, end) forwards, blink-caret .75s step-end infinite; }
@keyframes typing { from { width: 0 } to { width: 26.5ch } }
@keyframes blink-caret { from, to { border-color: transparent } 50% { border-color: rgba(255,255,255,0.75); } }

/* glass cards (bordered containers) */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(30, 41, 59, 0.6) !important; backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.1) !important; border-radius: 20px !important;
    box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5); transition: border-color .3s ease; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover { border-color: rgba(129, 140, 248, 0.3) !important; }
.sf-card-header { font-family: 'Orbitron', sans-serif !important; letter-spacing: 1px; text-transform: uppercase; font-size: 0.9rem;
    color: #f8fafc; text-align: center; padding: 0.9rem; background: rgba(255,255,255,0.05);
    border-bottom: 1px solid rgba(255,255,255,0.1); border-radius: 20px 20px 0 0; }
div[data-testid="stVerticalBlockBorderWrapper"] .sf-card-header { margin: -1rem -1rem 0.25rem -1rem; }
.sf-card-header.success { background: linear-gradient(135deg, #10b981 0%, #059669 100%); font-weight: 700; }
.sf-preview { width: 100%; height: 300px; background: #0f172a; border: 2px dashed #334155; border-radius: 10px;
    display: flex; align-items: center; justify-content: center; color: #64748b; font-size: 1.2rem; overflow: hidden; margin-bottom: 0.25rem; }
.sf-preview img { width: 100%; height: 100%; object-fit: contain; }
.stApp [data-testid="stImage"] img { border-radius: 12px; }

/* inputs */
div[data-testid="stRadio"] label p { color: #cbd5e1 !important; }
div[data-baseweb="select"] > div { background: #1e293b !important; border: 1px solid #334155 !important; color: #f8fafc !important; }
section[data-testid="stFileUploaderDropzone"] { background: #1e293b !important; border: 1px dashed #334155 !important; border-radius: 10px !important; }
section[data-testid="stFileUploaderDropzone"] button { background: #334155 !important; color: #f8fafc !important; border: none !important; }

/* slider */
.sf-slider-label { font-family: 'Orbitron', sans-serif !important; letter-spacing: 1px; color: #a855f7; font-weight: 700;
    text-align: center; margin: 2rem 0 0.25rem 0; }
div[data-testid="stSlider"] div[role="slider"] { background: #fff !important; width: 24px !important; height: 24px !important;
    border: 3px solid #1e293b !important; box-shadow: 0 0 10px #c084fc, 0 0 20px #818cf8 !important; }
div[data-testid="stSliderThumbValue"] { font-family: 'Orbitron', sans-serif !important; color: #fff !important;
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%); padding: 2px 10px; border-radius: 15px; }

/* buttons */
div[data-testid="stElementContainer"]:has(> div[data-testid="stButton"]),
div[data-testid="stElementContainer"]:has(> div[data-testid="stDownloadButton"]) { width: 100% !important; }
div[data-testid="stButton"], div[data-testid="stDownloadButton"] { display: flex !important; justify-content: center !important; width: 100%; }
button[data-testid="stBaseButton-primary"] {
    background: linear-gradient(135deg, #6366f1 0%, #a855f7 100%) !important; border: none !important; border-radius: 50px !important;
    padding: 15px 50px !important; min-height: 3.6rem; width: auto !important; animation: glowing 2s infinite; transition: all .3s; }
button[data-testid="stBaseButton-primary"] p { font-family: 'Orbitron', sans-serif !important; font-size: 1.2rem !important;
    text-transform: uppercase; letter-spacing: 2px; color: #fff !important; }
button[data-testid="stBaseButton-primary"]:hover { background: linear-gradient(135deg, #4f46e5 0%, #9333ea 100%) !important; }
button[data-testid="stBaseButton-primary"]:disabled { opacity: 0.5; animation: none; }
@keyframes glowing { 0% { box-shadow: 0 0 5px #a855f7; } 50% { box-shadow: 0 0 20px #a855f7, 0 0 10px #6366f1; } 100% { box-shadow: 0 0 5px #a855f7; } }
div[data-testid="stDownloadButton"] button { background: transparent !important; border: 1px solid #f8fafc !important; border-radius: 8px !important; width: auto !important; padding: 0.5rem 1.5rem !important; margin-top: 0.5rem; }
div[data-testid="stDownloadButton"] button:hover { background: #f8fafc !important; }
div[data-testid="stDownloadButton"] button:hover p { color: #0f172a !important; }

/* loader overlay */
.sf-loader { position: fixed; inset: 0; z-index: 9999; background: rgba(15, 23, 42, 0.9); backdrop-filter: blur(5px);
    display: flex; flex-direction: column; align-items: center; justify-content: center; }
.sf-loader h3 { font-family: 'Orbitron', sans-serif !important; letter-spacing: 2px; color: #fff; margin: 1.5rem 0 0.25rem; }
.sf-loader p { color: #64748b; }
.cyber-spinner { width: 80px; height: 80px; border: 4px solid transparent; border-top: 4px solid #818cf8; border-right: 4px solid #c084fc;
    border-radius: 50%; animation: spin 1s linear infinite; box-shadow: 0 0 15px rgba(129, 140, 248, 0.5); }
@keyframes spin { to { transform: rotate(360deg); } }

/* sections: examples, faq, footer */
.sf-section { margin-top: 4rem; background: rgba(30, 41, 59, 0.6); backdrop-filter: blur(12px); border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px; box-shadow: 0 25px 50px -12px rgba(0,0,0,0.5); overflow: hidden; }
.sf-section .sf-card-header { border-radius: 0; }
.sf-section-body { padding: 1.5rem; }
.sf-muted { color: #94a3b8; text-align: center; margin-bottom: 1.5rem; }
.example-flow { display: flex; align-items: center; gap: 1.5rem; padding: 1.25rem; margin-bottom: 1.5rem; border-radius: 18px;
    background: rgba(15, 23, 42, 0.45); border: 1px solid rgba(255, 255, 255, 0.08); }
.example-inputs { flex: 1; display: grid; gap: 1rem; }
.example-output { flex: 1; }
.example-arrow { color: #a5b4fc; font-size: 1.75rem; font-weight: 700; }
.example-role { font-size: 0.82rem; font-weight: 700; letter-spacing: 0.08em; color: #cbd5e1; margin-bottom: 0.45rem; text-transform: uppercase; text-align: center; }
.example-image { width: 100%; height: 220px; object-fit: contain; border-radius: 10px; border: 1px solid rgba(255,255,255,0.12); background: rgba(15,23,42,0.8); }
@media (max-width: 768px) { .example-flow { flex-direction: column; } .example-arrow { transform: rotate(90deg); } .sf-header h1 { font-size: 2.3rem; } .sf-links { display: none; } }
.faq-item { background: rgba(30, 41, 59, 0.6); border: 1px solid rgba(255,255,255,0.1); border-radius: 12px; margin-bottom: 0.75rem; overflow: hidden; }
.faq-item summary { cursor: pointer; list-style: none; padding: 1rem 1.25rem; background: rgba(15, 23, 42, 0.75); color: #e2e8f0; font-weight: 600; }
.faq-item summary::-webkit-details-marker { display: none; }
.faq-item summary::after { content: '\\25BE'; float: right; color: #94a3b8; transition: transform .2s; }
.faq-item[open] summary { background: rgba(129, 140, 248, 0.2); color: #f8fafc; }
.faq-item[open] summary::after { transform: rotate(180deg); }
.faq-item div { padding: 1rem 1.25rem; color: #94a3b8; }
.sf-footer { margin-top: 5rem; padding: 4rem 1rem 2rem; background: rgba(15, 23, 42, 0.95); border-top: 1px solid rgba(255,255,255,0.05);
    color: #94a3b8; border-radius: 20px 20px 0 0; }
.sf-footer-grid { display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 2rem; }
@media (max-width: 768px) { .sf-footer-grid { grid-template-columns: 1fr; } }
.sf-footer h5 { color: #f8fafc; font-family: 'Orbitron', sans-serif !important; margin-bottom: 1.5rem; font-size: 1.1rem; }
.sf-footer a.footer-link { color: #94a3b8 !important; text-decoration: none !important; display: block; margin-bottom: 0.8rem; transition: color .3s; }
.sf-footer a.footer-link:hover { color: #818cf8 !important; }
.social-icon { width: 40px; height: 40px; display: inline-flex; align-items: center; justify-content: center; background: rgba(255,255,255,0.05);
    border-radius: 50%; color: #f8fafc !important; text-decoration: none !important; transition: all .3s; }
.social-icon:hover { background: #818cf8; }
.sf-copy { text-align: center; font-size: 0.85rem; border-top: 1px solid rgba(255,255,255,0.1); margin-top: 2rem; padding-top: 1.5rem; }
.sf-anchor { position: relative; top: -80px; }
::-webkit-scrollbar { width: 10px; } ::-webkit-scrollbar-track { background: #0f172a; }
::-webkit-scrollbar-thumb { background: #334155; border-radius: 5px; } ::-webkit-scrollbar-thumb:hover { background: #818cf8; }
</style>
<div class="orb orb-1"></div><div class="orb orb-2"></div><div class="orb orb-3"></div><div class="scanlines"></div>
"""

# Animated neural-network particles behind the page (same effect as the Flask page).
PARTICLES_JS = """
<script>
(function () {
  const doc = window.parent.document;
  if (doc.getElementById('neuralCanvas')) return;
  const canvas = doc.createElement('canvas');
  canvas.id = 'neuralCanvas';
  canvas.style.cssText = 'position:fixed;top:0;left:0;width:100%;height:100%;z-index:0;pointer-events:none;';
  doc.body.prepend(canvas);
  const ctx = canvas.getContext('2d');
  const win = window.parent;
  let width, height, particles = [];
  const mouse = { x: null, y: null, radius: 150 };
  function resize() { width = canvas.width = win.innerWidth; height = canvas.height = win.innerHeight; }
  win.addEventListener('mousemove', e => { mouse.x = e.clientX; mouse.y = e.clientY; });
  win.addEventListener('mouseout', () => { mouse.x = null; mouse.y = null; });
  class Particle {
    constructor() {
      this.x = Math.random() * width; this.y = Math.random() * height;
      this.vx = (Math.random() - 0.5) * 0.5; this.vy = (Math.random() - 0.5) * 0.5;
      this.size = Math.random() * 3 + 1.5; this.hue = Math.floor(Math.random() * 10) * 36;
      this.density = (Math.random() * 30) + 1;
    }
    update() {
      this.x += this.vx; this.y += this.vy;
      if (mouse.x != null) {
        const dx = mouse.x - this.x, dy = mouse.y - this.y, d = Math.sqrt(dx * dx + dy * dy);
        if (d < mouse.radius && d > 0) {
          const f = (mouse.radius - d) / mouse.radius;
          this.x -= dx / d * f * this.density; this.y -= dy / d * f * this.density;
        }
      }
      if (this.x < 0 || this.x > width) this.vx *= -1;
      if (this.y < 0 || this.y > height) this.vy *= -1;
      this.hue = (this.hue + 0.2) % 360;
    }
    draw() { ctx.fillStyle = `hsla(${this.hue}, 70%, 60%, 0.3)`; ctx.beginPath();
             ctx.arc(this.x, this.y, this.size, 0, Math.PI * 2); ctx.fill(); }
  }
  function init() { particles = []; const n = Math.floor(win.innerWidth / 15); for (let i = 0; i < n; i++) particles.push(new Particle()); }
  function animate() {
    ctx.clearRect(0, 0, width, height);
    particles.forEach((p, i) => {
      p.update(); p.draw();
      for (let j = i + 1; j < particles.length; j++) {
        const p2 = particles[j], d = Math.hypot(p.x - p2.x, p.y - p2.y);
        if (d < 100) { ctx.strokeStyle = `hsla(${p.hue}, 70%, 60%, ${0.15 * (1 - d / 100)})`; ctx.lineWidth = 1;
          ctx.beginPath(); ctx.moveTo(p.x, p.y); ctx.lineTo(p2.x, p2.y); ctx.stroke(); }
      }
    });
    win.requestAnimationFrame(animate);
  }
  win.addEventListener('resize', () => { resize(); init(); });
  resize(); init(); animate();
})();
</script>
"""


# ----------------------------------------------------------------------------- model
@st.cache_resource(show_spinner=False)
def load_models():
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder = VGGEncoder(str(BASE_DIR / "vgg_normalised.pth")).to(device).eval()
    decoder = Decoder().to(device)
    decoder.load_state_dict(torch.load(BASE_DIR / "experiment" / "final_exp" / "decoder_final.pth",
                                       map_location=device, weights_only=True))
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


# ----------------------------------------------------------------------------- html helpers
def data_uri(image: Image.Image, max_side: int = 900) -> str:
    img = image.convert("RGB")
    img.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@st.cache_data(show_spinner=False)
def file_uri(rel_path: str, max_side: int = 700) -> str:
    return data_uri(Image.open(BASE_DIR / rel_path), max_side)


def html_block(markup: str):
    st.markdown(markup, unsafe_allow_html=True)


def image_card(title, samples, key, placeholder):
    with st.container(border=True):
        html_block(f'<div class="sf-card-header">{title}</div>')
        source = st.radio("Image source", ["Sample", "Upload"], horizontal=True, key=f"{key}_src",
                          label_visibility="collapsed")
        image = None
        if source == "Upload":
            file = st.file_uploader(f"Upload {placeholder.lower()}", type=["png", "jpg", "jpeg"], key=f"{key}_file",
                                    label_visibility="collapsed")
            if file is not None:
                try:
                    image = Image.open(file)
                    image.load()
                except Exception:
                    st.error("That file is not a valid image.")
                    image = None
        else:
            name = st.selectbox(f"Sample {placeholder.lower()}", list(samples), key=f"{key}_sample",
                                label_visibility="collapsed")
            image = Image.open(BASE_DIR / samples[name])
        inner = (f'<img src="{data_uri(image)}" alt="{html.escape(title)}">' if image is not None
                 else f"<span>Select {placeholder}</span>")
        html_block(f'<div class="sf-preview">{inner}</div>')
    return image


# ----------------------------------------------------------------------------- page
html_block(CSS)
components.html(PARTICLES_JS, height=0)

html_block("""
<div class="sf-nav"><div class="sf-nav-inner">
  <span class="sf-brand"><i class="fas fa-brain"></i>StyleForge AI</span>
  <span class="sf-links"><a href="#top">Home</a><a href="#try">Try It</a><a href="#examples">Examples</a><a href="#faq">FAQ</a></span>
</div></div>
<div class="sf-anchor" id="top"></div>
<div class="sf-header">
  <h1>STYLEFORGE AI</h1>
  <span class="sf-typing">Redefine Reality with AI-Powered Artistry</span>
</div>
<div class="sf-anchor" id="try"></div>
""")

col_content, col_style = st.columns(2, gap="large")
with col_content:
    content_image = image_card("Content Source", SAMPLE_CONTENT, "content", "Content Image")
with col_style:
    style_image = image_card("Style Reference", SAMPLE_STYLES, "style", "Style Image")

_, mid, _ = st.columns([1, 4, 1])
with mid:
    html_block('<div class="sf-slider-label">STYLE STRENGTH</div>')
    alpha = st.slider("Style strength", 0.0, 1.0, 1.0, 0.1, label_visibility="collapsed",
                      help="0 keeps the original photo, 1 applies the full style.")
    st.write("")
    clicked = st.button("Transfer Style", type="primary",
                        disabled=content_image is None or style_image is None)

if clicked:
    loader = st.empty()
    loader.markdown('<div class="sf-loader"><div class="cyber-spinner"></div><h3>PROCESSING</h3>'
                    '<p>Neural Network is dreaming...</p></div>', unsafe_allow_html=True)
    try:
        st.session_state.result = stylize(content_image, style_image, alpha)
        st.session_state.result_error = None
    except Exception as exc:
        st.session_state.result = None
        st.session_state.result_error = str(exc)
    finally:
        loader.empty()

if st.session_state.get("result_error"):
    st.error(f"Style transfer failed: {st.session_state.result_error}")

result = st.session_state.get("result")
if result is not None:
    _, mid, _ = st.columns([1, 4, 1])
    with mid:
        with st.container(border=True):
            html_block('<div class="sf-card-header success">Stylized Result</div>')
            st.image(result, width="stretch")
            buf = io.BytesIO()
            result.save(buf, format="PNG")
            st.download_button("Download Result", buf.getvalue(), file_name="styleforge_result.png", mime="image/png")

# Examples
flows = "".join(f"""
<div class="example-flow">
  <div class="example-inputs">
    <div><div class="example-role">Content Image</div><img class="example-image" src="{file_uri(c)}" alt="{html.escape(cn)}"></div>
    <div><div class="example-role">Style Image</div><img class="example-image" src="{file_uri(s)}" alt="{html.escape(sn)}"></div>
  </div>
  <div class="example-arrow"><i class="fas fa-arrow-right"></i></div>
  <div class="example-output"><div class="example-role">Output</div><img class="example-image" src="{file_uri(o)}" alt="Result"></div>
</div>""" for c, s, o, cn, sn in EXAMPLES)
html_block(f"""
<div class="sf-anchor" id="examples"></div>
<div class="sf-section"><div class="sf-card-header">Examples</div><div class="sf-section-body">
<p class="sf-muted">Each example shows the content image, the style below it, and the final output beside them.</p>
{flows}</div></div>""")

# FAQ
faq_items = "".join(f'<details class="faq-item"><summary>{html.escape(q)}</summary><div>{html.escape(a)}</div></details>'
                    for q, a in FAQS)
html_block(f"""
<div class="sf-anchor" id="faq"></div>
<div class="sf-section"><div class="sf-card-header">FAQs</div><div class="sf-section-body">{faq_items}</div></div>""")

# Footer
html_block(f"""
<div class="sf-footer"><div class="sf-footer-grid">
  <div>
    <h5><i class="fas fa-brain"></i> StyleForge AI</h5>
    <p>"Every artist dips his brush in his own soul, and paints his own nature into his pictures."</p>
    <p style="font-size:0.85rem">Real-time neural style transfer with Adaptive Instance Normalization (Huang &amp; Belongie, 2017).</p>
  </div>
  <div>
    <h5>Quick Links</h5>
    <a class="footer-link" href="#top">Home</a><a class="footer-link" href="#try">Try It</a>
    <a class="footer-link" href="#examples">Examples</a><a class="footer-link" href="#faq">FAQ</a>
  </div>
  <div>
    <h5>Source Code</h5>
    <a class="social-icon" href="{GITHUB_URL}" target="_blank" rel="noopener" aria-label="GitHub"><i class="fab fa-github"></i></a>
    <p style="font-size:0.85rem; margin-top:1rem">Built with Python, PyTorch and Streamlit.</p>
  </div>
</div>
<div class="sf-copy">&copy; 2026 StyleForge AI</div></div>
""")
