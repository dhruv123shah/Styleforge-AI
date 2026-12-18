"""Checks that every package and model file the style-transfer app needs can be loaded."""
import importlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "NST_Code"
sys.path.insert(0, str(CODE))
ok = True

print(f"Python {sys.version.split()[0]}")
for name in ["torch", "torchvision", "flask", "flask_wtf", "wtforms", "PIL", "numpy", "tqdm"]:
    try:
        importlib.import_module(name)
        print(f"[OK]   {name}")
    except Exception as exc:
        ok = False
        print(f"[FAIL] {name}: {exc}")

try:
    import torch
    from utils.models import VGGEncoder, Decoder
    VGGEncoder(str(CODE / "vgg_normalised.pth"))
    Decoder().load_state_dict(torch.load(CODE / "experiment" / "final_exp" / "decoder_final.pth", map_location="cpu", weights_only=True))
    print("[OK]   style-transfer models load")
    print("[OK]   NVIDIA GPU found - faster processing" if torch.cuda.is_available()
          else "[OK]   running on CPU (about 2-3 seconds per image)")
except Exception as exc:
    ok = False
    print(f"[FAIL] style-transfer models: {exc}")

print("\nRESULT:", "ALL REQUIRED PACKAGES OK" if ok else "SOME CHECKS FAILED")
