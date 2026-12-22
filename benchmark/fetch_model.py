"""Download only the original top-level snapshot files and verify all ten."""
import hashlib
import json
from pathlib import Path

REVISION = "6cee5e81ee83917806bbde320786a8fb61efebee"


def verify(folder):
    weights = json.loads(Path(__file__).with_name("weights.json").read_text())
    for name, expected in weights.items():
        path = folder / name
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(2**20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise RuntimeError(f"Unexpected model file: {name}")
        print("OK", name)


if __name__ == "__main__":
    from huggingface_hub import hf_hub_download
    folder = Path("model")
    for name in json.loads(Path(__file__).with_name("weights.json").read_text()):
        hf_hub_download("openai/gpt-oss-20b", filename=name, revision=REVISION, local_dir=folder)
    verify(folder)
