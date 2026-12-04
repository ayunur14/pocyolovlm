"""Download only native Transformers files, not duplicate ONNX weights."""
from pathlib import Path
import json
import os
import time

root = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(root / ".model-cache"))
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
from huggingface_hub import snapshot_download

config = json.loads((root / "local-config.json").read_text())
for attempt in range(5):
    try:
        print(snapshot_download(config["vlmModel"], allow_patterns=["*.json", "*.txt", "*.model", "*.safetensors"],
                                ignore_patterns=["onnx/*"], max_workers=2), flush=True)
        break
    except Exception as error:
        if attempt == 4:
            raise
        print(f"Download interrupted ({type(error).__name__}); resuming cached files, attempt {attempt + 2}/5", flush=True)
        time.sleep(2)
