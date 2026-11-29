"""Download pinned upstream inference source and safetensors. No remote code execution."""

import argparse
from pathlib import Path
import urllib.request

CODE = "67b630e67f6a18c9e9be918d9b4337c960db1e9a"
MODELS = {
    "mini": ("Kronos-mini", "f4e68697d9d5aed55cef5c96aabc3376bcad9f81"),
    "tokenizer": ("Kronos-Tokenizer-2k", "26966d0035065a0cae0ebad7af8ece35bc1fb51c"),
}


def download(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)
    print(path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    for file in ["model/__init__.py", "model/kronos.py", "model/module.py", "LICENSE"]:
        download(
            f"https://raw.githubusercontent.com/shiyu-coder/Kronos/{CODE}/{file}",
            root / file,
        )
    for key, (model, rev) in MODELS.items():
        for file in ["config.json", "model.safetensors"]:
            download(
                f"https://huggingface.co/NeoQuasar/{model}/resolve/{rev}/{file}",
                root / key / file,
            )
