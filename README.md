# StyleForge AI: Neural Style Transfer

[![Live Demo](https://img.shields.io/badge/Live_Demo-Open_the_app-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://dhruv-styleforge-ai.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white) ![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&logo=streamlit&logoColor=white) [![CI](https://github.com/dhruv123shah/styleforge-ai/actions/workflows/ci.yml/badge.svg)](https://github.com/dhruv123shah/styleforge-ai/actions/workflows/ci.yml) ![AdaIN](https://img.shields.io/badge/AdaIN-8B5CF6?style=flat-square)

### Turn any photo into a painting in a few seconds

## What it does

Pick a **photo** (the content) and a **painting or sketch** (the style). StyleForge repaints your photo in that style, keeping the shapes of your photo but using the colours, brush strokes and textures of the artwork. A slider controls how strong the style is.

## Why it's fast

The original style transfer method from 2015 had to run hundreds of optimisation steps for every single image, which took minutes. StyleForge uses a newer method called **AdaIN** (Adaptive Instance Normalization, Huang & Belongie, 2017) that does it in **one pass**, so it takes about 2–3 seconds on a normal computer.

In simple terms:

1. A pretrained **VGG-19** network looks at both images and describes them as "features" (edges, textures, patterns).
2. **AdaIN** takes the features of your photo and gives them the average colour and texture "statistics" of the painting.
3. A **decoder**, trained for this project on thousands of COCO photos, turns those mixed features back into an image.

## Examples

| Content | Style | Result |
|---|---|---|
| ![](NST_Code/examples/golden_gate.jpg) | ![](NST_Code/examples/sketch.png) | ![](NST_Code/examples/stylized_golden_gate_sketch.jpg) |
| ![](NST_Code/examples/chicago.jpg) | ![](NST_Code/examples/woman_with_hat_matisse.jpg) | ![](NST_Code/examples/stylized_chicago_matisse.jpg) |

## Tech stack

| Part | Tools |
|---|---|
| Model | PyTorch, torchvision (VGG-19 encoder + trained decoder) |
| Web apps | Flask + Bootstrap 5 (local), Streamlit (online demo) |
| Training | COCO 2017 photos, 256 px crops |

## Try it

**Online:** open the [live demo](https://dhruv-styleforge-ai.streamlit.app/), choose a sample photo and style (or upload your own) and click the button. If the app is asleep, click the wake-up button and wait about 30 seconds.

**On Windows (easiest):**

1. Double-click **`install.bat`**. It sets up Python 3.11 and installs everything
   (PyTorch is a large download; allow a few minutes).
2. Double-click **`run.bat`**. The app opens at http://localhost:5000.

Works on a normal CPU (about 2-3 seconds per image); an NVIDIA GPU is used automatically if available.

<details>
<summary><b>Streamlit version and free hosting</b></summary>

`NST_Code/streamlit_app.py` is a Streamlit version of the same app with built-in sample photos
and styles. It uses the same model files and is what runs on Streamlit Community Cloud.

Run it locally:

```bash
streamlit run NST_Code/streamlit_app.py
```

Deploy for free: on https://share.streamlit.io choose **Create app**, pick this repository,
branch `main`, main file `NST_Code/streamlit_app.py`, and Python 3.11. No secrets are needed.

</details>

<details>
<summary><b>Manual setup (any system)</b></summary>

```bash
python3.11 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cd NST_Code
python app.py
```

</details>

<details>
<summary><b>Project structure</b></summary>

```
NST_Code/
  app.py                         Flask web app
  streamlit_app.py               Streamlit version (used for free hosting)
  train.py                       Decoder training script
  utils/models.py                VGG-19 encoder and decoder
  utils/utils.py                 AdaIN, dataset and transforms
  vgg_normalised.pth             Pretrained VGG-19 weights
  experiment/final_exp/          Trained decoder (decoder_final.pth) and training options
  templates/index.html           Web page
  examples/                      Example inputs and results
  content_data/, style_data/     Sample images for training/testing
code.ipynb                       Notebook visualising VGG feature maps
Procfile                         Start command for hosting platforms (gunicorn)
```

</details>

<details>
<summary><b>Train your own decoder</b></summary>

```bash
cd NST_Code
python train.py --content_dir path/to/photos --style_dir path/to/paintings --epochs 20 --experiment my_run
```

The trained model in this repo was trained on COCO 2017 photos with 256 px crops
(see `experiment/final_exp/options.txt`).

</details>

## Tests

The AdaIN maths and the decoder are tested with small random tensors, so no trained weights are needed:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-dev.txt
pytest
```

## What I'd add next

- Mix two styles in one image
- Keep the original photo's colours as an option
- Video style transfer, frame by frame

## Credits

- Method: X. Huang and S. Belongie, *Arbitrary Style Transfer in Real-time with Adaptive
  Instance Normalization*, ICCV 2017.
- Example photos and paintings are commonly used style-transfer test images.
