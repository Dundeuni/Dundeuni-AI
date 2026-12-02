"""Run the retained A.X31 classifier without any HTTP server or OCR."""
import argparse
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> None:
    """Load pinned weights and classify one supplied text without rewriting it."""
    parser = argparse.ArgumentParser(description="A.X31 text classification")
    parser.add_argument("--text", required=True)
    parser.add_argument("--base-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda_bf16"), default="auto")
    args = parser.parse_args()
    if not args.text.strip() or len(args.text) > 4000:
        parser.error("Text must be nonblank and at most 4000 characters")
    os.environ["AI_TEXT_PACKAGE_ROOT"] = str(ROOT)
    os.environ["AI_TEXT_DEVICE"] = args.device
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    if args.base_dir:
        os.environ["AI_TEXT_BASE_DIR"] = str(args.base_dir.resolve())
    from ax_text.engine import Engine

    engine = Engine()
    result = engine.predict(args.text)
    result.update(
        model_version=engine.policy["model_version"],
        policy_version=engine.policy["policy_version"],
        score_is_calibrated_probability=False,
    )
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
