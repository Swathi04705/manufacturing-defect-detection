"""Train MobileNetV2 on one round of the supervised hazelnut split.

    python training/train.py --check     show the plan and test loading; trains and saves nothing
    python training/train.py             train the round named in the settings file
    python training/train.py --round 2   train another round with the same settings

Only the training and validation images are opened here. The test images are used by evaluate.py.
"""
import argparse
import csv
import json
import math
import platform
import random
import re
import sys
import time
import tomllib
from pathlib import Path

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

from dataset import PROJECT, SPLIT_FILE, Augment, HazelnutImages, load_split, select
from metrics import choose_threshold, draw_history, print_evaluation, save_evaluation, scores
from model import make_loss, predict_logits, set_trainable, training_mode
from checkpoint import GB, MemoryMonitor, build_model, normalise, pick_device, psutil, synchronize

DEFAULT_CONFIG = PROJECT / "configs" / "mobilenet_v2_pilot.toml"
RESULTS = PROJECT / "results"


def set_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds MPS


def read_settings(path, round_number=None):
    """The settings file as text, with only the round number replaced if another round is asked for."""
    text = path.read_text()
    if round_number is None:
        return text
    text, replaced = re.subn(r"^round = \d+", f"round = {round_number}", text, flags=re.MULTILINE)
    if replaced != 1:
        sys.exit(f"Expected exactly one 'round = ...' line in {path}, found {replaced}.")
    return text


def count(parameters):
    return sum(p.numel() for p in parameters)


def describe_memory(batch_size, device):
    """Compare free memory with what the hardware checkpoint measured for this batch size."""
    free = psutil.virtual_memory().available / GB
    path = RESULTS / "synthetic.json"
    rows = json.loads(path.read_text())["measurements"].get("batch_sizes", []) if path.exists() else []
    measured = next((r["gpu_memory_peak_gb"] for r in rows if r["batch_size"] == batch_size), None)
    if device.type != "mps":
        print(f"Memory: {free:.1f} GB free. Training on the CPU will be slower.")
    elif measured is None:
        print(f"Memory: {free:.1f} GB free. The hardware checkpoint did not measure batch {batch_size}.")
    else:
        print(f"Memory: {free:.1f} GB free. Batch {batch_size} peaked at {measured} GB in the hardware checkpoint.")
        if free < measured:
            print("WARNING: less memory is free than that. Close other apps first, or the Mac may slow down.")


def train_epoch(model, loader, loss_function, optimiser, device):
    training_mode(model)
    total, correct, seen = 0.0, 0, 0
    for images, labels in loader:
        images, labels = normalise(images).to(device), labels.to(device)
        optimiser.zero_grad(set_to_none=True)
        logits = model(images).squeeze(1)
        loss = loss_function(logits, labels)
        loss.backward()
        optimiser.step()
        total += float(loss.detach()) * len(labels)
        correct += int(((logits > 0) == (labels > 0.5)).sum())
        seen += len(labels)
    return total / seen, correct / seen


def fit(model, loader, validation, loss_function, config, device, folder):
    """Phase 1, then phase 2 with early stopping. Keeps the epoch with the lowest validation loss."""
    phase1, phase2 = config["phase1"], config["phase2"]
    history, best, waited = [], None, 0
    for epoch in range(1, phase1["epochs"] + phase2["max_epochs"] + 1):
        phase, settings = (1, phase1) if epoch <= phase1["epochs"] else (2, phase2)
        if epoch in (1, phase1["epochs"] + 1):
            learning = set_trainable(model, phase2["first_trainable_block"] if phase == 2 else None)
            optimiser = torch.optim.AdamW(learning, lr=settings["learning_rate"],
                                          weight_decay=config["optimiser"]["weight_decay"])
            waited = 0
            print(f"\nPhase {phase}: {count(learning):,} of {count(model.parameters()):,} weights learn")
        started = time.perf_counter()
        train_loss, train_accuracy = train_epoch(model, loader, loss_function, optimiser, device)
        logits = predict_logits(model, validation, device, config["data"]["batch_size"])
        synchronize(device)
        validation_loss = float(loss_function(logits.to(device), validation.labels.to(device)))
        if not (math.isfinite(train_loss) and math.isfinite(validation_loss)):
            sys.exit(f"Stopped at epoch {epoch}: the loss is no longer a valid number.")
        at_half = scores(validation.labels, torch.sigmoid(logits), 0.5)
        history.append({"epoch": epoch, "phase": phase, "train_loss": train_loss, "validation_loss": validation_loss,
                        "train_accuracy": train_accuracy, "validation_accuracy": at_half["accuracy"],
                        "validation_recall": at_half["recall"], "validation_f1": at_half["f1"],
                        "seconds": round(time.perf_counter() - started, 1)})
        with open(folder / "history.csv", "w", newline="") as file:
            writer = csv.DictWriter(file, history[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(history)

        improved = best is None or validation_loss < best["loss"]
        if improved:
            best = {"epoch": epoch, "loss": validation_loss,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        waited = 0 if improved else waited + 1
        print(f"  epoch {epoch:>2}  loss {train_loss:.3f} / {validation_loss:.3f}  accuracy {train_accuracy:.3f} / "
              f"{at_half['accuracy']:.3f}  recall {at_half['recall']:.3f}  {history[-1]['seconds']} s"
              f"{'  * best' if improved else ''}", flush=True)
        if phase == 2 and waited >= phase2["patience"]:
            print(f"  Stopped early: no lower validation loss for {waited} epochs.")
            break
    return history, best


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--round", type=int, help="round to train, 1 to 5 (default: the one in the settings file)")
    parser.add_argument("--device", choices=["mps", "cpu"], default="mps")
    parser.add_argument("--check", action="store_true", help="show the plan without training or saving")
    args = parser.parse_args()

    settings_text = read_settings(args.config, args.round)
    config = tomllib.loads(settings_text)
    experiment, data = config["experiment"], config["data"]
    round_number, batch_size = experiment["round"], data["batch_size"]
    device = pick_device(args.device)
    set_seeds(experiment["seed"])

    records = load_split(config["split"]["fingerprint"])
    print(f"Split {config['split']['fingerprint']} verified. Round {round_number} of the supervised experiment.")
    parts = {part: select(records, round_number, part) for part in ("train", "validation")}
    train = HazelnutImages(parts["train"], data["image_size"], Augment(**config["augmentation"]))
    validation = HazelnutImages(parts["validation"], data["image_size"])
    for name, images in (("Training", train), ("Validation", validation)):
        defective = int(images.labels.sum())
        print(f"{name}: {len(images) - defective} good and {defective} defective images")
    held_out = len(select(records, round_number, "test"))
    print(f"Test: {held_out} images, not opened by this script")

    model = build_model(pretrained=True).to(device)
    loss_function, weight = make_loss(train.labels, device)
    print(f"Each defective training image counts {weight:.1f} times as much as a good one.")
    describe_memory(batch_size, device)

    if args.check:
        total = count(model.parameters())
        print(f"Phase 1: {config['phase1']['epochs']} epochs, {count(set_trainable(model)):,} of {total:,} weights learn")
        learning = set_trainable(model, config["phase2"]["first_trainable_block"])
        print(f"Phase 2: up to {config['phase2']['max_epochs']} epochs, {count(learning):,} of {total:,} weights learn")
        image, _ = train[0]
        logits = predict_logits(model, validation, device, batch_size)
        ok = image.shape == (3, data["image_size"], data["image_size"]) and bool(torch.isfinite(logits).all())
        print(f"\nCheck {'PASSED' if ok else 'FAILED'}. Nothing was trained or saved.")
        return 0 if ok else 1

    folder = RESULTS / experiment["name"] / f"round{round_number}_{time.strftime('%Y%m%d_%H%M%S')}"
    folder.mkdir(parents=True)
    (folder / "config.toml").write_text(settings_text)
    run = {"status": "started", "protocol": "B: supervised cross-validation. Not the official MVTec AD protocol.",
           "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "split_fingerprint": config["split"]["fingerprint"],
           "split_file": SPLIT_FILE.name, "device": device.type,
           "versions": {"python": platform.python_version(), "torch": torch.__version__,
                        "torchvision": torchvision.__version__, "macos": platform.mac_ver()[0]},
           "images": {part: len(members) for part, members in parts.items()}, "defective_weight": weight}

    def save_run(**changes):
        run.update(changes)
        (folder / "run.json").write_text(json.dumps(run, indent=2) + "\n")

    save_run()
    loader = DataLoader(train, batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(experiment["seed"]))
    started = time.perf_counter()
    try:
        with MemoryMonitor(device) as memory:
            history, best = fit(model, loader, validation, loss_function, config, device, folder)
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        save_run(status="stopped: out of memory")
        sys.exit(f"\nStopped: not enough GPU memory for batch {batch_size}. Close other apps and run again. "
                 "If that does not help, set batch_size = 4 in the config, which starts a new experiment.")
    minutes = (time.perf_counter() - started) / 60

    model.load_state_dict(best["state"])
    probabilities = torch.sigmoid(predict_logits(model, validation, device, batch_size))
    threshold = choose_threshold(validation.labels, probabilities)
    torch.save({"architecture": "mobilenet_v2", "image_size": data["image_size"], "classes": ["normal", "defective"],
                "threshold": threshold, "round": round_number, "split_fingerprint": config["split"]["fingerprint"],
                "epoch": best["epoch"], "state_dict": best["state"]}, folder / "best_model.pt")
    always_good = 1 - float(validation.labels.mean())
    draw_history(history, best["epoch"], config["phase1"]["epochs"], always_good, round_number, folder / "training_curves.png")
    result = save_evaluation(folder, "validation", round_number, parts["validation"], probabilities, threshold)
    save_run(status="completed", minutes=round(minutes, 1), epochs_run=len(history), best_epoch=best["epoch"],
             threshold=threshold, memory=memory.summary())

    print(f"\nTraining took {minutes:.1f} minutes. The model of epoch {best['epoch']} was kept.")
    print_evaluation(result)
    print("  These images chose the epoch and the threshold, so expect lower scores on new images.")
    print(f"\nMemory: {memory.summary()}\nSaved to {folder}\n\nTraining FINISHED. The test images were not used.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
