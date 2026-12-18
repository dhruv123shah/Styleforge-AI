import os
import secrets
import uuid
from pathlib import Path

import torch
from flask import Flask, render_template, send_from_directory
from flask_wtf import FlaskForm
from PIL import Image, UnidentifiedImageError
from torchvision import transforms
from werkzeug.utils import secure_filename
from wtforms import FileField, FloatField, HiddenField, SubmitField

from utils.models import VGGEncoder, Decoder
from utils.utils import adaptive_instance_normalization

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / 'static' / 'uploads'
EXAMPLES_DIR = BASE_DIR / 'examples'
VGG_PATH = Path(os.environ.get('VGG_PATH', BASE_DIR / 'vgg_normalised.pth'))
DECODER_PATH = Path(os.environ.get('DECODER_PATH', BASE_DIR / 'experiment' / 'final_exp' / 'decoder_final.pth'))
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
IMAGE_SIZE = int(os.environ.get('IMAGE_SIZE', 512))

app = Flask(__name__)
app.config['SECRET_KEY'] = os.environ.get('SECRET_KEY') or secrets.token_hex(32)
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB per request
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


class UploadForm(FlaskForm):
    content = FileField('Content Image')
    style = FileField('Style Image')
    content_path = HiddenField()
    style_path = HiddenField()
    alpha = FloatField('Alpha', default=1.0)
    submit = SubmitField('Transfer Style')


device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# map_location lets weights saved on a GPU machine load on any computer.
encoder = VGGEncoder(str(VGG_PATH)).to(device)
decoder = Decoder().to(device)
decoder.load_state_dict(torch.load(DECODER_PATH, map_location=device, weights_only=True))
encoder.eval()
decoder.eval()

image_transform = transforms.Compose([
    transforms.Resize(IMAGE_SIZE),
    transforms.ToTensor(),
])


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


def style_transfer(content_image, style_image, alpha):
    content = image_transform(content_image).unsqueeze(0).to(device)
    style = image_transform(style_image).unsqueeze(0).to(device)

    with torch.no_grad():
        content_feats = encoder(content, is_test=True)
        style_feats = encoder(style, is_test=True)
        stylized_feats = adaptive_instance_normalization(content_feats, style_feats)
        stylized_feats = alpha * stylized_feats + (1 - alpha) * content_feats
        return decoder(stylized_feats)


def save_image(image, path):
    image = image.cpu().squeeze(0).clamp(0, 1)
    transforms.ToPILImage()(image).save(path)


def save_upload(file_storage):
    """Save an uploaded image under a unique name; returns the stored file name."""
    name = secure_filename(file_storage.filename)
    stored = f'{uuid.uuid4().hex[:8]}_{name}'
    file_storage.save(UPLOAD_DIR / stored)
    return stored


def existing_upload(name):
    """Only accept previously uploaded files that really are in the upload folder."""
    name = secure_filename(name or '')
    return name if name and (UPLOAD_DIR / name).is_file() else None


@app.route('/', methods=['GET', 'POST'])
def index():
    form = UploadForm()
    result_image = content_filename = style_filename = error = None

    if form.validate_on_submit():
        for field, path_field, label in ((form.content, form.content_path, 'content'),
                                         (form.style, form.style_path, 'style')):
            upload = field.data
            if upload and upload.filename:
                if not allowed_file(upload.filename):
                    error = f'The {label} image must be a PNG or JPG file.'
                    continue
                path_field.data = save_upload(upload)
            else:
                path_field.data = existing_upload(path_field.data)

        content_filename = form.content_path.data
        style_filename = form.style_path.data

        if not error:
            if not content_filename:
                error = 'Please upload a content image.'
            elif not style_filename:
                error = 'Please upload a style image.'

        if not error:
            try:
                content_image = Image.open(UPLOAD_DIR / content_filename).convert('RGB')
                style_image = Image.open(UPLOAD_DIR / style_filename).convert('RGB')
                alpha = min(max(float(form.alpha.data or 1.0), 0.0), 1.0)

                stylized = style_transfer(content_image, style_image, alpha)
                result_filename = f'stylized_{uuid.uuid4().hex[:8]}.jpg'
                save_image(stylized, UPLOAD_DIR / result_filename)
                result_image = result_filename
            except UnidentifiedImageError:
                error = 'One of the files is not a valid image.'
            except Exception as exc:
                app.logger.exception('Style transfer failed')
                error = f'Style transfer failed: {exc}'

    return render_template('index.html', form=form, result_image=result_image,
                           content_image=content_filename, style_image=style_filename, error=error)


@app.errorhandler(413)
def too_large(_):
    form = UploadForm()
    return render_template('index.html', form=form, result_image=None, content_image=None,
                           style_image=None, error='Images must be 10 MB or smaller in total.'), 413


@app.route('/uploads/<filename>')
def send_image(filename):
    return send_from_directory(UPLOAD_DIR, filename)


@app.route('/examples/<path:filename>')
def send_example(filename):
    return send_from_directory(EXAMPLES_DIR, filename)


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f'Running on http://127.0.0.1:{port}')
    app.run(host='127.0.0.1', port=port, debug=False)
