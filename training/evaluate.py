"""Test a finished run on its held-out fold, once.

    python training/evaluate.py results/mobilenet_v2_pilot/round1_...

Run this only when no setting will change any more. The epoch and threshold come from validation.
"""
import argparse
import json
import sys
import tomllib
from pathlib import Path

import torch

from dataset import HazelnutImages, load_split, select
from metrics import print_evaluation, save_evaluation
from model import predict_logits
from checkpoint import build_model, pick_device


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path, help="the folder of a finished training run")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    args = parser.parse_args()

    if not (args.run / "run.json").exists():
        sys.exit(f"This is not a training run: {args.run}")
    if json.loads((args.run / "run.json").read_text())["status"] != "completed":
        sys.exit("This training run did not finish, so it cannot be tested.")
    if (args.run / "test_metrics.json").exists():
        sys.exit("This run has already been tested. Repeated testing would make the test fold part of the tuning.")

    config = tomllib.loads((args.run / "config.toml").read_text())
    saved = torch.load(args.run / "best_model.pt", map_location="cpu", weights_only=True)
    if saved["split_fingerprint"] != config["split"]["fingerprint"] or saved["round"] != config["experiment"]["round"]:
        sys.exit("Stopped: the saved model does not belong to this configuration.")
    device = pick_device(args.device)
    records = select(load_split(saved["split_fingerprint"]), saved["round"], "test")
    model = build_model()
    model.load_state_dict(saved["state_dict"])
    logits = predict_logits(model.to(device), HazelnutImages(records, saved["image_size"]), device,
                            config["data"]["batch_size"])
    result = save_evaluation(args.run, "test", saved["round"], records, torch.sigmoid(logits), saved["threshold"])
    print_evaluation(result)
    print(f"\nSaved to {args.run}\nTest FINISHED. One round has only {len(records)} test images, so this is not a final result.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
