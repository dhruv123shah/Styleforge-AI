"""Tests for the core style transfer maths. Small random tensors, no model weights needed."""
import torch

from utils.models import Decoder
from utils.utils import adaptive_instance_normalization, calc_mean_std


def test_mean_and_std_have_one_value_per_channel():
    feat = torch.randn(2, 8, 16, 16)
    mean, std = calc_mean_std(feat)
    assert mean.shape == (2, 8, 1, 1)
    assert std.shape == (2, 8, 1, 1)
    assert torch.all(std > 0)


def test_adain_gives_content_the_style_statistics():
    torch.manual_seed(0)
    content = torch.randn(1, 4, 32, 32) * 3 + 5
    style = torch.randn(1, 4, 32, 32) * 0.5 - 2
    out = adaptive_instance_normalization(content, style)

    out_mean, out_std = calc_mean_std(out)
    style_mean, style_std = calc_mean_std(style)
    assert torch.allclose(out_mean, style_mean, atol=1e-4)
    assert torch.allclose(out_std, style_std, atol=1e-3)
    assert out.shape == content.shape


def test_adain_keeps_the_content_structure():
    # After AdaIN the pattern of the content (which pixels are high or low) is kept.
    torch.manual_seed(1)
    content = torch.randn(1, 1, 16, 16)
    style = torch.randn(1, 1, 16, 16) * 2 + 1
    out = adaptive_instance_normalization(content, style)
    correlation = torch.corrcoef(torch.stack([content.flatten(), out.flatten()]))[0, 1]
    assert correlation > 0.999


def test_decoder_turns_features_back_into_an_rgb_image():
    decoder = Decoder().eval()
    with torch.no_grad():
        image = decoder(torch.randn(1, 512, 8, 8))
    assert image.shape == (1, 3, 64, 64)  # 3 upsampling steps: 8 -> 64
