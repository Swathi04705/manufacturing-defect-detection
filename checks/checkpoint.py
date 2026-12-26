"""MPS hardware checkpoint: MobileNetV2 training, memory, saving and CPU inference.

    python checks/checkpoint.py synthetic   stage 1: generated images, works offline
    python checks/checkpoint.py real        stage 2: a small set of real photographs
    python checks/checkpoint.py verdict     combine both stages into one result

Memory, speed and batch size are measured and reported. They are never pass conditions.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import psutil
import torch
import torchvision
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "results"
MODELS = PROJECT / "models"
PILOT = PROJECT / "data" / "pilot"
MANIFEST = PROJECT / "checks" / "pilot_manifest.json"

SEED = 42
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
CPU_TOLERANCE = 0.01  # largest accepted difference between MPS and CPU probabilities
GB = 1024 ** 3


# ---------------------------------------------------------------- reporting

class Report:
    """Collects pass/fail checks and measurements, and saves them as JSON."""

    def __init__(self, stage, device):
        self.path = RESULTS / f"{stage}.json"
        self.data = {
            "stage": stage,
            "completed": False,
            "device": device.type,
            "started": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
            "environment": {
                "macos": platform.mac_ver()[0], "machine": platform.machine(),
                "python": platform.python_version(), "torch": torch.__version__,
                "torchvision": torchvision.__version__, "numpy": np.__version__,
                "total_memory_gb": round(psutil.virtual_memory().total / GB, 1),
            },
            "checks": [], "measurements": {},
        }
        self.save()  # replaces an old result, so a crash cannot leave a stale pass behind

    def check(self, name, passed, detail):
        self.data["checks"].append({"name": name, "passed": bool(passed), "detail": detail})
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}", flush=True)
        self.save()

    def measure(self, name, value):
        self.data["measurements"][name] = value
        self.save()

    def save(self):
        RESULTS.mkdir(exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=2))

    def finish(self):
        self.data["completed"] = True
        self.save()
        ok = all(c["passed"] for c in self.data["checks"])
        print(f"\nStage '{self.data['stage']}' {'PASSED' if ok else 'FAILED'}. Details: {self.path}")
        if self.data["device"] != "mps":
            print("This run used the CPU, so it does not count as an MPS checkpoint.")
        return 0 if ok else 1


class MemoryMonitor:
    """Samples memory in the background while a block of training runs."""

    def __init__(self, device):
        self.device = device
        self.process = psutil.Process()
        self._stop = threading.Event()

    def _sample(self):
        self.peak_process = max(self.peak_process, self.process.memory_info().rss)
        self.lowest_available = min(self.lowest_available, psutil.virtual_memory().available)
        if self.device.type == "mps":
            self.peak_gpu = max(self.peak_gpu, torch.mps.driver_allocated_memory())

    def _run(self):
        while not self._stop.wait(0.1):
            self._sample()

    def __enter__(self):
        self.peak_process = self.peak_gpu = 0
        self.available_before = self.lowest_available = psutil.virtual_memory().available
        self.swap_before = psutil.swap_memory().used
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._sample()
        self._stop.set()
        self._thread.join()
        self.swap_after = psutil.swap_memory().used

    def summary(self):
        return {
            "gpu_memory_peak_gb": round(self.peak_gpu / GB, 2) if self.device.type == "mps" else None,
            "process_memory_peak_gb": round(self.peak_process / GB, 2),
            "available_before_gb": round(self.available_before / GB, 2),
            "available_lowest_gb": round(self.lowest_available / GB, 2),
            "swap_change_gb": round((self.swap_after - self.swap_before) / GB, 2),
        }


# ---------------------------------------------------------------- model helpers

def pick_device(name):
    if name == "mps":
        if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
            sys.exit("PYTORCH_ENABLE_MPS_FALLBACK is on, which would hide unsupported operations. "
                     "Run `source env.sh` and try again.")
        if not torch.backends.mps.is_available():
            sys.exit("The MPS GPU is not available. Run checks/verify_environment.py first.")
    return torch.device(name)


def build_model(pretrained=False):
    model = mobilenet_v2(weights=None)
    if pretrained:
        model.load_state_dict(pretrained_weights())
    model.classifier[1] = nn.Linear(model.last_channel, 1)  # one output: P(defective)
    return model


def pretrained_weights():
    """ImageNet weights, stored in the project folder and checked against their published hash."""
    from fetch_pilot_images import download

    url = MobileNet_V2_Weights.IMAGENET1K_V2.url
    path = MODELS / url.rsplit("/", 1)[-1]
    if not path.exists():
        print(f"Downloading pretrained MobileNetV2 weights (about 14 MB) from {url}")
        MODELS.mkdir(exist_ok=True)
        path.write_bytes(download(url))
    expected = path.stem.rsplit("-", 1)[-1]
    if not hashlib.sha256(path.read_bytes()).hexdigest().startswith(expected):
        path.unlink()
        sys.exit("The pretrained weights were damaged in transit and have been removed. Please run again.")
    return torch.load(path, map_location="cpu", weights_only=True)


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()


def normalise(images):
    """uint8 images in N x 3 x H x W become normalised floats."""
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    return (images.float() / 255 - mean) / std


def train_step(model, optimiser, images, labels, device):
    """One optimisation step. Returns the loss as a tensor still on the device."""
    images, labels = images.to(device), labels.to(device)
    optimiser.zero_grad(set_to_none=True)
    loss = nn.functional.binary_cross_entropy_with_logits(model(images).squeeze(1), labels)
    loss.backward()
    optimiser.step()
    return loss.detach()


@torch.no_grad()
def predict(model, images, device, batch_size=16):
    model.eval()
    parts = [torch.sigmoid(model(images[i:i + batch_size].to(device)).squeeze(1)).cpu()
             for i in range(0, len(images), batch_size)]
    return torch.cat(parts)


def grad_cam(model, image, device):
    """Heatmap of the areas behind the 'defective' score, from the last convolution layer."""
    model.eval()
    activations = model.features(image.unsqueeze(0).to(device))
    activations.retain_grad()
    pooled = nn.functional.adaptive_avg_pool2d(activations, 1).flatten(1)
    model.zero_grad(set_to_none=True)
    model.classifier(pooled).sum().backward()
    weights = activations.grad.mean(dim=(2, 3), keepdim=True)
    raw = torch.relu((weights * activations).sum(1, keepdim=True)).detach().cpu()
    heatmap = nn.functional.interpolate(raw, size=image.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
    return heatmap / heatmap.max().clamp_min(1e-12)


def check_grad_cam(report, model, inputs, pictures, probabilities, device, output):
    """Try the images with the highest defect scores and save the first usable overlay."""
    for index in torch.argsort(probabilities, descending=True)[:5].tolist():
        heatmap = grad_cam(model, inputs[index], device)
        valid = bool(torch.isfinite(heatmap).all()) and heatmap.max() > 0 and heatmap.std() > 0
        if valid:
            break
    picture = pictures[index].permute(1, 2, 0).numpy().astype(np.float32)
    heat = heatmap.nan_to_num().numpy()
    colour = np.stack([heat, np.clip(1 - np.abs(2 * heat - 1), 0, 1), 1 - heat], axis=-1) * 255
    overlay = np.concatenate([picture, 0.55 * picture + 0.45 * colour], axis=1)
    Image.fromarray(overlay.clip(0, 255).astype(np.uint8)).save(output)
    report.check("Grad-CAM heatmap", valid, f"saved to {output.relative_to(PROJECT)}")


def check_saving(report, model, inputs, probabilities, name):
    """Save the model, then reload and run it on the CPU in a completely new process."""
    MODELS.mkdir(exist_ok=True)
    model_path, probe_path = MODELS / f"{name}.pt", RESULTS / f"{name}_probe.pt"
    torch.save({"architecture": "mobilenet_v2", "image_size": IMAGE_SIZE,
                "classes": ["normal", "defective"],
                "state_dict": {k: v.cpu() for k, v in model.state_dict().items()}}, model_path)
    torch.save({"inputs": inputs, "probabilities": probabilities}, probe_path)
    result = run_worker("_cpu", "--model", str(model_path), "--probe", str(probe_path))
    if "error" in result:
        report.check("Save, reload and CPU inference", False, result["error"])
        return
    report.measure("cpu_inference", {**result, "model_file_mb": round(model_path.stat().st_size / 1e6, 1)})
    report.check("Save and reload in a new CPU process", True,
                 f"{model_path.relative_to(PROJECT)}, {result['cpu_ms_per_image']} ms per image on the CPU")
    report.check("CPU and training-device predictions agree", result["largest_difference"] < CPU_TOLERANCE,
                 f"largest probability difference {result['largest_difference']:.6f} (must be under {CPU_TOLERANCE})")


def run_worker(command, *arguments):
    """Run part of this script in a new process and return the JSON on its last output line."""
    done = subprocess.run([sys.executable, str(Path(__file__).resolve()), command, *arguments],
                          capture_output=True, text=True)
    try:
        return json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return {"error": (done.stderr.strip() or f"worker exited with code {done.returncode}")[-1500:]}


def cpu_worker(args):
    torch.manual_seed(SEED)
    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    probe = torch.load(args.probe, map_location="cpu", weights_only=True)
    model = build_model()
    model.load_state_dict(saved["state_dict"])
    cpu = torch.device("cpu")
    probabilities = predict(model, probe["inputs"], cpu)
    single = probe["inputs"][:1]
    predict(model, single, cpu)  # warm-up
    started = time.perf_counter()
    for _ in range(20):
        predict(model, single, cpu)
    milliseconds = (time.perf_counter() - started) / 20 * 1000
    print(json.dumps({"largest_difference": float((probabilities - probe["probabilities"]).abs().max()),
                      "cpu_ms_per_image": round(milliseconds, 1), "images_compared": len(probabilities)}))
    return 0


# ---------------------------------------------------------------- stage 1: synthetic images

def synthetic_images(count, seed):
    """Textured surfaces. Every second image gets a dark scratch or a spot, and is 'defective'."""
    rng = np.random.default_rng(seed)
    grid_y, grid_x = np.mgrid[0:IMAGE_SIZE, 0:IMAGE_SIZE].astype(np.float32)
    images = np.empty((count, 3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.uint8)
    labels = np.zeros(count, dtype=np.float32)
    for i in range(count):
        angle = rng.uniform(0, 2 * math.pi)
        light = (np.cos(angle) * grid_x + np.sin(angle) * grid_y) / IMAGE_SIZE * 25
        surface = rng.uniform(110, 170) + light + rng.normal(0, 8, grid_x.shape)
        if i % 2:
            labels[i] = 1
            x, y = rng.uniform(50, IMAGE_SIZE - 50, 2)
            if rng.random() < 0.5:
                mask = (grid_x - x) ** 2 + (grid_y - y) ** 2 < rng.uniform(10, 22) ** 2
            else:
                direction = rng.uniform(0, math.pi)
                along = (grid_x - x) * np.cos(direction) + (grid_y - y) * np.sin(direction)
                across = -(grid_x - x) * np.sin(direction) + (grid_y - y) * np.cos(direction)
                mask = (np.abs(across) < rng.uniform(3, 6)) & (np.abs(along) < rng.uniform(35, 60))
            surface = np.where(mask, surface - rng.uniform(60, 90), surface)
        tint = np.array([1.0, 0.92, 0.8], dtype=np.float32)[:, None, None]
        images[i] = (surface[None] * tint).clip(0, 255)
    return torch.from_numpy(images), torch.from_numpy(labels)


def forward_backward(state, inputs, labels, device, training, dtype=torch.float32):
    """Probabilities and gradients for one batch, without dropout, returned as CPU float64."""
    model = build_model()
    model.load_state_dict(state)
    model = model.to(device=device, dtype=dtype).train(training)
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0  # random on each device, so it would make them differ
    logits = model(inputs.to(device=device, dtype=dtype)).squeeze(1)
    nn.functional.binary_cross_entropy_with_logits(logits, labels.to(device=device, dtype=dtype)).backward()
    gradients = {n: p.grad.detach().cpu().double().flatten() for n, p in model.named_parameters()}
    return torch.sigmoid(logits).detach().cpu().double(), gradients


def compare_with_reference(result, reference):
    """Compare probabilities and gradients with a float64 CPU calculation."""
    probabilities, gradients = result
    true_probabilities, true_gradients = reference
    everything, truth = torch.cat(list(gradients.values())), torch.cat(list(true_gradients.values()))
    # Layers whose true gradient is practically zero hold only rounding noise, so they are left out.
    layers = {n: float(nn.functional.cosine_similarity(gradients[n], g, dim=0))
              for n, g in true_gradients.items() if g.norm() > 1e-3 * truth.norm()}
    worst = min(layers, key=layers.get)
    return {"probability_difference": float((probabilities - true_probabilities).abs().max()),
            "probability_spread": float(true_probabilities.max() - true_probabilities.min()),
            "similarity": float(nn.functional.cosine_similarity(everything, truth, dim=0)),
            "relative_error": float((everything - truth).norm() / truth.norm()),
            "worst_layer": worst, "worst_similarity": layers[worst], "layers_compared": len(layers)}


def matches_reference(c):
    # The spread shows that the model reacts to its input. Without that, a match means nothing.
    return (c["probability_spread"] > 0.01 and c["probability_difference"] < CPU_TOLERANCE
            and c["similarity"] > 0.99 and c["worst_similarity"] > 0.9)


def check_operations(report, device):
    """One training step with CPU fallback off, compared with an exact calculation on the CPU."""
    pictures, labels = synthetic_images(8, SEED)
    inputs = normalise(pictures)
    torch.manual_seed(SEED)
    state = build_model().state_dict()
    name = "Every operation runs on the device"
    try:
        result = forward_backward(state, inputs, labels, device, training=True)
    except NotImplementedError as error:
        report.check(name, False, str(error)[:300])
        sys.exit("Stopped: MobileNetV2 needs an operation this device does not support.")
    report.check(name, True, "forward and backward passes, CPU fallback off")
    reference = forward_backward(state, inputs, labels, torch.device("cpu"), True, torch.float64)
    comparison = compare_with_reference(result, reference)
    report.measure("cpu_comparison", comparison)
    report.check("Calculations match the CPU", matches_reference(comparison),
                 f"probability difference {comparison['probability_difference']:.6f}, gradient similarity "
                 f"{comparison['similarity']:.5f}, least similar layer {comparison['worst_similarity']:.5f}")

    torch.manual_seed(SEED)
    model = build_model().to(device).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    before = [p.detach().cpu().clone() for p in model.parameters()]
    for _ in range(3):
        train_step(model, optimiser, inputs, labels, device)
    changed = sum(not torch.equal(old, new.detach().cpu()) for old, new in zip(before, model.parameters()))
    report.check("The optimiser updates every layer", changed == len(before),
                 f"{changed} of {len(before)} weight tensors changed")


def check_learning(report, device, steps):
    pictures, labels = synthetic_images(192, SEED)
    inputs = normalise(pictures)
    train_x, train_y, test_x, test_y = inputs[:128], labels[:128], inputs[128:], labels[128:]
    torch.manual_seed(SEED)
    model = build_model().to(device).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    order = torch.Generator().manual_seed(SEED)
    losses = []
    while len(losses) < steps:
        for batch in torch.randperm(len(train_x), generator=order).split(16):
            losses.append(float(train_step(model, optimiser, train_x[batch], train_y[batch], device)))
            if len(losses) % 20 == 0:
                print(f"    step {len(losses)}: loss {np.mean(losses[-20:]):.3f}", flush=True)
            if len(losses) == steps:
                break
    first, last = float(np.mean(losses[:10])), float(np.mean(losses[-10:]))
    report.measure("learning", {"loss_first_10_steps": first, "loss_last_10_steps": last, "losses": losses})
    report.check("Loss falls during training", math.isfinite(last) and last < first / 2,
                 f"{first:.3f} to {last:.3f} over {steps} steps (must at least halve)")
    probabilities = predict(model, test_x, device)
    accuracy = float(((probabilities > 0.5) == (test_y > 0.5)).float().mean())
    needed = accuracy_above_chance(len(test_y), 0.5)
    report.check("Model recognises unseen synthetic images", accuracy >= needed,
                 f"{accuracy:.0%} of {len(test_y)} images (guessing gives 50%, luck is ruled out from {needed:.0%})")
    return model, test_x, pictures[128:], probabilities


def accuracy_above_chance(count, chance):
    """Lowest accuracy that guessing would reach less than 1% of the time."""
    tail = 0.0
    for correct in range(count, -1, -1):
        tail += math.comb(count, correct) * chance ** correct * (1 - chance) ** (count - correct)
        if tail >= 0.01:
            return (correct + 1) / count
    return 1.0


def batch_worker(args):
    """Measure one batch size in its own process, so that memory starts clean."""
    device = pick_device(args.device)
    pictures, labels = synthetic_images(args.batch_size, SEED)
    inputs = normalise(pictures)
    try:
        with MemoryMonitor(device) as memory:
            model = build_model().to(device).train()
            optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
            for _ in range(5):  # warm-up: the first steps include one-off compilation
                train_step(model, optimiser, inputs, labels, device)
            synchronize(device)
            started = time.perf_counter()
            for _ in range(args.steps):
                train_step(model, optimiser, inputs, labels, device)
            synchronize(device)
            seconds = time.perf_counter() - started
    except RuntimeError as error:
        if "out of memory" not in str(error).lower():
            raise
        print(json.dumps({"batch_size": args.batch_size, "fits": False}))
        return 0
    print(json.dumps({"batch_size": args.batch_size, "fits": True,
                      "images_per_second": round(args.steps * args.batch_size / seconds, 1), **memory.summary()}))
    return 0


def measure_batches(report, device, sizes, steps, ignore_guard):
    print("\nMeasuring batch sizes (these are measurements, not requirements)")
    print("  batch  images/s  GPU GB  process GB  lowest free GB  swap change GB")
    rows = []
    for size in sorted(sizes):
        previous = rows[-1] if rows else None
        if previous and not ignore_guard:
            used = previous["gpu_memory_peak_gb"] or previous["process_memory_peak_gb"]
            estimate = used * size / previous["batch_size"]
            free = psutil.virtual_memory().available / GB
            if estimate > free:
                print(f"  {size:>5}  not run: could need up to {estimate:.1f} GB and {free:.1f} GB is free now")
                report.measure("batch_sweep_stopped", {"batch_size": size, "estimate_gb": round(estimate, 2),
                                                       "available_gb": round(free, 2)})
                break
        row = run_worker("_batch", "--batch-size", str(size), "--steps", str(steps), "--device", device.type)
        if "error" in row:
            report.check(f"Batch {size} ran", False, row["error"])
            break
        if not row["fits"]:
            print(f"  {size:>5}  did not fit in memory")
            report.measure("batch_that_did_not_fit", size)
            break
        rows.append(row)
        gpu = "n/a" if row["gpu_memory_peak_gb"] is None else f"{row['gpu_memory_peak_gb']:.2f}"
        print(f"  {size:>5}  {row['images_per_second']:>8}  {gpu:>6}  {row['process_memory_peak_gb']:>10.2f}"
              f"  {row['available_lowest_gb']:>14.2f}  {row['swap_change_gb']:>14.2f}", flush=True)
    report.measure("batch_sizes", rows)
    if not rows:
        report.check("At least one batch size trains", False, "none of the requested sizes ran")
        return None
    # Smallest batch within 5% of the best speed: a larger one costs memory for little gain.
    best = max(r["images_per_second"] for r in rows)
    suggested = min(r["batch_size"] for r in rows if r["images_per_second"] >= 0.95 * best)
    report.measure("suggested_batch_size", suggested)
    print(f"  Suggested from these measurements: batch {suggested}. You can choose another with --batch-size.\n")
    return suggested


def measure_sustained(report, device, batch_size, minutes):
    """Train continuously and record speed over time. The MacBook Air has no fan."""
    if minutes <= 0:
        print("Continuous training was skipped (--minutes 0).")
        report.check("Continuous training", False, "skipped, so this stage is incomplete")
        return
    print(f"Continuous training for {minutes:g} minutes at batch {batch_size}. Keep the lid open.")
    pictures, labels = synthetic_images(batch_size, SEED)
    inputs = normalise(pictures)
    torch.manual_seed(SEED)
    model = build_model().to(device).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(5):
        train_step(model, optimiser, inputs, labels, device)
    synchronize(device)
    window = min(30.0, minutes * 60 / 4)
    speeds, finite, start = [], True, time.perf_counter()
    with MemoryMonitor(device) as memory:
        while time.perf_counter() - start < minutes * 60:
            began, images = time.perf_counter(), 0
            while time.perf_counter() - began < window:
                loss = float(train_step(model, optimiser, inputs, labels, device))
                finite = finite and math.isfinite(loss)
                images += batch_size
            speeds.append(round(images / (time.perf_counter() - began), 1))
            print(f"    {(time.perf_counter() - start) / 60:4.1f} min: {speeds[-1]} images/s", flush=True)
    slowdown = round((1 - float(np.mean(speeds[-2:])) / float(np.mean(speeds[:2]))) * 100, 1)
    report.measure("continuous_training", {"minutes": minutes, "batch_size": batch_size,
                                           "images_per_second_by_window": speeds,
                                           "slowdown_percent": slowdown, **memory.summary()})
    report.check("Continuous training stays stable", finite,
                 f"{minutes:g} minutes, speed changed by {-slowdown:+.1f}% from start to end")


def synthetic_stage(args):
    device = pick_device(args.device)
    report = Report("synthetic", device)
    print("Stage 1: synthetic images\n")
    check_operations(report, device)
    model, inputs, pictures, probabilities = check_learning(report, device, args.learning_steps)
    check_saving(report, model, inputs, probabilities, "synthetic_checkpoint")
    check_grad_cam(report, model, inputs, pictures, probabilities, device, RESULTS / "synthetic_gradcam.png")
    del model
    if device.type == "mps":
        torch.mps.empty_cache()
    suggested = measure_batches(report, device, args.batch_sizes, args.steps, args.ignore_memory_guard)
    batch_size = args.batch_size or suggested
    if batch_size:
        measure_sustained(report, device, batch_size, args.minutes)
    return report.finish()


# ---------------------------------------------------------------- stage 2: real photographs

class PilotImages(Dataset):
    def __init__(self, records, augment):
        self.records = records
        resize = [transforms.Resize((IMAGE_SIZE, IMAGE_SIZE))]
        flips = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip()] if augment else []
        self.picture = transforms.Compose(resize + flips + [transforms.PILToTensor()])

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(PILOT / record["file"]) as image:
            return self.picture(image.convert("RGB")), float(record["label"] == "defective")


def batch_size_for_real_stage(args):
    if args.batch_size:
        return args.batch_size
    path = RESULTS / "synthetic.json"
    size = json.loads(path.read_text())["measurements"].get("suggested_batch_size") if path.exists() else None
    if not size:
        sys.exit("Run the synthetic stage first, or choose a batch size with --batch-size.")
    return size


def real_stage(args):
    device = pick_device(args.device)
    records = json.loads(MANIFEST.read_text())["images"]
    missing = [r for r in records if not (PILOT / r["file"]).exists()]
    if missing:
        sys.exit(f"{len(missing)} images are missing. Run checks/fetch_pilot_images.py first.")
    batch_size = batch_size_for_real_stage(args)
    torch.manual_seed(SEED)
    model = build_model(pretrained=True).to(device)

    report = Report("real", device)
    train = [r for r in records if r["split"] == "train"]
    held_out = [r for r in records if r["split"] == "val"]
    shared = {r["leaf"] for r in train} & {r["leaf"] for r in held_out}
    print(f"Stage 2: real photographs, {len(train)} for training and {len(held_out)} held out, batch {batch_size}\n")
    report.check("No leaf is in both groups", not shared, f"{len(shared)} shared")

    loader = DataLoader(PilotImages(train, augment=True), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(SEED), num_workers=args.workers,
                        multiprocessing_context="spawn" if args.workers else None,
                        persistent_workers=args.workers > 0)
    held_out_set = PilotImages(held_out, augment=False)
    pictures = torch.stack([held_out_set[i][0] for i in range(len(held_out_set))])
    labels = torch.tensor([held_out_set[i][1] for i in range(len(held_out_set))])
    inputs = normalise(pictures)

    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
    # Count steps, not epochs, so that a large batch still gets enough weight updates to learn.
    epochs = math.ceil(args.steps / len(loader))
    history = []
    with MemoryMonitor(device) as memory:
        for epoch in range(1, epochs + 1):
            model.train()
            began, total = time.perf_counter(), 0.0
            for batch, target in loader:
                total += float(train_step(model, optimiser, normalise(batch), target.float(), device)) * len(batch)
            history.append({"epoch": epoch, "loss": total / len(train),
                            "seconds": round(time.perf_counter() - began, 1)})
            print(f"    epoch {epoch}: loss {history[-1]['loss']:.3f}, {history[-1]['seconds']} s", flush=True)
    report.measure("training", {"batch_size": batch_size, "workers": args.workers, "history": history,
                                **memory.summary()})
    first, last = history[0]["loss"], history[-1]["loss"]
    report.check("Loss falls on real photographs", math.isfinite(last) and last < first / 2,
                 f"{first:.3f} to {last:.3f} over {epochs} epochs (must at least halve)")

    probabilities = predict(model, inputs, device)
    correct = (probabilities > 0.5) == (labels > 0.5)
    accuracy, needed = float(correct.float().mean()), accuracy_above_chance(len(labels), 0.5)
    report.measure("held_out", {"accuracy": accuracy, "correct": int(correct.sum()), "images": len(labels)})
    report.check("Model recognises held-out photographs", accuracy >= needed,
                 f"{int(correct.sum())} of {len(labels)} correct (luck is ruled out from {math.ceil(needed * len(labels))})")
    check_saving(report, model, inputs, probabilities, "real_checkpoint")
    check_grad_cam(report, model, inputs, pictures, probabilities, device, RESULTS / "real_gradcam.png")
    return report.finish()


# ---------------------------------------------------------------- verdict

def verdict(args):
    stages = {}
    for name in ("synthetic", "real"):
        path = RESULTS / f"{name}.json"
        stages[name] = json.loads(path.read_text()) if path.exists() else None
    problems = []
    for name, data in stages.items():
        if data is None:
            problems.append(f"the {name} stage has not been run")
            continue
        if not data["completed"]:
            problems.append(f"the {name} stage did not finish")
        if data["device"] != "mps":
            problems.append(f"the {name} stage did not use the MPS GPU")
        problems += [f"{name}: {c['name']}" for c in data["checks"] if not c["passed"]]
    if all(stages.values()) and stages["synthetic"]["environment"] != stages["real"]["environment"]:
        problems.append("the two stages used different software versions")

    lines = ["# Hardware checkpoint result", "",
             f"**{'NOT PASSED' if problems else 'PASSED'}**", ""]
    lines += [f"- {p}" for p in problems] + ([""] if problems else [])
    for name, data in stages.items():
        if data is None:
            continue
        lines += [f"## Stage: {name}", "", f"Started {data['started']} on {data['device'].upper()}. "
                  + ", ".join(f"{k} {v}" for k, v in data["environment"].items()), "",
                  "| Check | Result | Detail |", "|---|---|---|"]
        lines += [f"| {c['name']} | {'Pass' if c['passed'] else 'FAIL'} | "
                  f"{' '.join(c['detail'].split()).replace('|', '/')} |" for c in data["checks"]]
        lines.append("")
        rows = data["measurements"].get("batch_sizes")
        if rows:
            lines += ["| Batch | Images/s | GPU memory GB | Process memory GB | Lowest free GB | Swap change GB |",
                      "|---|---|---|---|---|---|"]
            lines += [f"| {r['batch_size']} | {r['images_per_second']} | {r['gpu_memory_peak_gb']} | "
                      f"{r['process_memory_peak_gb']} | {r['available_lowest_gb']} | {r['swap_change_gb']} |"
                      for r in rows]
            lines.append("")
        training = data["measurements"].get("training")
        if training:
            lines += [f"Batch {training['batch_size']}: GPU memory peak {training['gpu_memory_peak_gb']} GB, "
                      f"lowest free memory {training['available_lowest_gb']} GB, "
                      f"swap change {training['swap_change_gb']} GB.", ""]
    output = RESULTS / "checkpoint_summary.md"
    RESULTS.mkdir(exist_ok=True)
    output.write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"Saved to {output}")
    return 1 if problems else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)

    stage1 = commands.add_parser("synthetic", help="stage 1: generated images")
    stage1.add_argument("--batch-sizes", type=int, nargs="+", default=[4, 8, 16, 32, 64],
                        help="batch sizes to measure")
    stage1.add_argument("--steps", type=int, default=30, help="timed steps for each batch size")
    stage1.add_argument("--learning-steps", type=int, default=160)
    stage1.add_argument("--minutes", type=float, default=10, help="length of the continuous training run")
    stage1.add_argument("--batch-size", type=int, help="batch size for continuous training (default: measured)")
    stage1.add_argument("--ignore-memory-guard", action="store_true",
                        help="also try batch sizes that look larger than the free memory")
    stage1.set_defaults(run=synthetic_stage)

    stage2 = commands.add_parser("real", help="stage 2: real photographs")
    stage2.add_argument("--steps", type=int, default=56, help="training steps, rounded up to whole epochs")
    stage2.add_argument("--batch-size", type=int, help="default: the size suggested by stage 1")
    stage2.add_argument("--workers", type=int, default=2, help="extra processes that load images")
    stage2.set_defaults(run=real_stage)

    commands.add_parser("verdict", help="combine both stages").set_defaults(run=verdict)

    batch = commands.add_parser("_batch")
    batch.add_argument("--batch-size", type=int, required=True)
    batch.add_argument("--steps", type=int, required=True)
    batch.set_defaults(run=batch_worker)
    cpu = commands.add_parser("_cpu")
    cpu.add_argument("--model", required=True)
    cpu.add_argument("--probe", required=True)
    cpu.set_defaults(run=cpu_worker)

    for command in (stage1, stage2, batch):
        command.add_argument("--device", choices=["mps", "cpu"], default="mps",
                             help="cpu is only for testing the script; it never counts as a pass")
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main())
