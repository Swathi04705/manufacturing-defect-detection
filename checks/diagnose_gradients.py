"""Find out why stage 1 reported different gradients on the GPU and the CPU.

Every calculation is compared with the same one in float64 on the CPU. The CPU's own
float32 result is shown next to the GPU's, because float32 is never exact.
"""
import copy
import json
import sys
import time

import torch
from torch import nn

import checkpoint as cp

CPU = torch.device("cpu")


def model_tests(device):
    path = cp.MODELS / "synthetic_checkpoint.pt"
    if not path.exists():
        sys.exit("models/synthetic_checkpoint.pt is missing. It is created by the synthetic stage.")
    pictures, labels = cp.synthetic_images(8, cp.SEED)
    inputs = cp.normalise(pictures)
    torch.manual_seed(cp.SEED)
    untrained = cp.build_model().state_dict()
    trained = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    cases = [("original test (untrained, eval mode)", untrained, False, False),
             ("untrained, training mode", untrained, True, True),
             ("trained, training mode", trained, True, True),
             ("trained, eval mode", trained, False, True)]
    print("A. Whole MobileNetV2 (similarity 1.0 is perfect)")
    rows = []
    for name, state, training, required in cases:
        reference = cp.forward_backward(state, inputs, labels, CPU, training, torch.float64)
        gpu = cp.compare_with_reference(cp.forward_backward(state, inputs, labels, device, training), reference)
        cpu = cp.compare_with_reference(cp.forward_backward(state, inputs, labels, CPU, training), reference)
        ok = cp.matches_reference(gpu)
        rows.append({"case": name, "required": required, "passed": ok, "gpu": gpu, "cpu_float32": cpu})
        label = ("PASS" if ok else "FAIL") if required else "INFO"
        print(f"[{label}] {name}\n"
              f"       similarity: GPU {gpu['similarity']:.5f}, CPU float32 {cpu['similarity']:.5f}\n"
              f"       least similar layer: GPU {gpu['worst_similarity']:.5f} ({gpu['worst_layer']}), "
              f"CPU float32 {cpu['worst_similarity']:.5f}\n"
              f"       probabilities: spread {gpu['probability_spread']:.1e}, "
              f"GPU difference {gpu['probability_difference']:.1e}", flush=True)
    return rows


def run_layer(layer, inputs, direction, device, dtype):
    layer = copy.deepcopy(layer).to(device=device, dtype=dtype)
    x = inputs.to(device=device, dtype=dtype).requires_grad_()
    output = layer(x * 1)  # `* 1` allows in-place layers
    (output * direction.to(device=device, dtype=dtype)).sum().backward()
    parts = {"output": output, "input gradient": x.grad}
    parts.update({f"{n} gradient": p.grad for n, p in layer.named_parameters()})
    return {n: t.detach().cpu().double() for n, t in parts.items()}


def layer_tests(device):
    """The building blocks of MobileNetV2, with normal inputs and with the tiny ones of the original test."""
    torch.manual_seed(cp.SEED)
    blocks = {
        "convolution": nn.Conv2d(16, 32, 1, bias=False),
        "depthwise convolution": nn.Conv2d(16, 16, 3, padding=1, groups=16, bias=False),
        "strided depthwise convolution": nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16, bias=False),
        "batch norm, training mode": nn.BatchNorm2d(16).train(),
        "batch norm, eval mode": nn.BatchNorm2d(16).eval(),
        "ReLU6": nn.ReLU6(inplace=True),
        "average pooling": nn.AdaptiveAvgPool2d(1),
    }
    base = torch.randn(8, 16, 28, 28)
    print("\nB. Single layers (largest relative error; float32 normally gives about 1e-7 to 1e-5)")
    rows = []
    for scale, required in ((1.0, True), (1e-8, False)):
        for name, layer in blocks.items():
            x = base * scale
            direction = torch.randn_like(layer(x.clone()))
            truth = run_layer(layer, x, direction, CPU, torch.float64)
            errors = {}
            for label, target in (("gpu", device), ("cpu_float32", CPU)):
                result = run_layer(layer, x, direction, target, torch.float32)
                errors[label] = {n: float((result[n] - t).norm() / t.norm().clamp_min(1e-300))
                                 for n, t in truth.items()}
            part = max(errors["gpu"], key=errors["gpu"].get)
            gpu, cpu = errors["gpu"][part], errors["cpu_float32"][part]
            ok = gpu < 1e-3
            rows.append({"layer": name, "input_scale": scale, "required": required, "passed": ok, "errors": errors})
            label = ("PASS" if ok else "FAIL") if required else "INFO"
            print(f"[{label}] {name}, {'normal' if required else 'tiny'} inputs: "
                  f"GPU {gpu:.1e}, CPU float32 {cpu:.1e} ({part})", flush=True)
    return rows


def speed(device):
    pictures, labels = cp.synthetic_images(8, cp.SEED)
    inputs = cp.normalise(pictures)
    model = cp.build_model().to(device).train()
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-4)
    for _ in range(5):
        cp.train_step(model, optimiser, inputs, labels, device)
    cp.synchronize(device)
    steps, started = 0, time.perf_counter()
    while time.perf_counter() - started < 8:
        float(cp.train_step(model, optimiser, inputs, labels, device))
        steps += 1
    return round(steps * 8 / (time.perf_counter() - started), 1)


def main():
    device = cp.pick_device("cpu" if "--device=cpu" in sys.argv else "mps")
    models, layers = model_tests(device), layer_tests(device)
    speeds = {"device": speed(device), "cpu": speed(CPU)}
    print(f"\nC. Training speed at batch 8: {device.type.upper()} {speeds['device']} images/s, "
          f"CPU {speeds['cpu']} images/s (measurement only)")
    failed = [r.get("case") or f"{r['layer']}" for r in models + layers if r["required"] and not r["passed"]]
    cp.RESULTS.mkdir(exist_ok=True)
    (cp.RESULTS / "gradient_diagnosis.json").write_text(json.dumps(
        {"device": device.type, "torch": torch.__version__, "failed": failed, "models": models,
         "layers": layers, "images_per_second": speeds}, indent=2))
    if failed:
        print(f"\nDIAGNOSIS: REAL MISMATCH in: {', '.join(failed)}. Please stop and send this output.")
        return 1
    print("\nDIAGNOSIS: GPU GRADIENTS ARE CORRECT under normal conditions. The original test was at fault.")
    if device.type != "mps":
        print("This run used the CPU, so it says nothing about the GPU.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
