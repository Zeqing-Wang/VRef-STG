"""Verify that the read-only source-model artifacts match preflight."""

import argparse
import json
from pathlib import Path

from training.vref.preflight import model_artifact_hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--preflight-report", required=True)
    args = parser.parse_args()
    report = json.loads(Path(args.preflight_report).read_text(encoding="utf-8"))
    expected = report["model_artifacts"]
    include_weights = any(
        name == "model.safetensors.index.json" or name.endswith(".safetensors")
        for name in expected
    )
    observed = model_artifact_hashes(report["model_path"], include_weights)
    if observed != expected:
        raise RuntimeError("source model artifacts changed after preflight")
    print("Source model artifacts are unchanged.")


if __name__ == "__main__":
    main()
