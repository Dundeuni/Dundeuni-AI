"""Check the asset manifest without starting the GPU or making network requests."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ax_text.artifacts import verify_assets  # noqa: E402
from ax_text.settings import Settings  # noqa: E402


if __name__ == "__main__":
    verify_assets(Settings.from_env())
    print("All base, tokenizer and adapter SHA-256 checks passed")
