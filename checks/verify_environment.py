"""Confirm that the environment is isolated, uses the pinned versions and can see the GPU."""
import platform
import sys
from pathlib import Path

import torch
import torchvision

PROJECT = Path(__file__).resolve().parents[1]


def inside_project(path):
    return Path(path).resolve().is_relative_to(PROJECT)


def main():
    checks = [
        ("Python is 3.12", sys.version_info[:2] == (3, 12), platform.python_version()),
        ("Python program is inside the project", inside_project(sys.executable), Path(sys.executable).resolve()),
        ("PyTorch is inside the project", inside_project(torch.__file__), torch.__file__),
        ("torchvision is inside the project", inside_project(torchvision.__file__), torchvision.__file__),
        ("No outside package folders are used",
         all(inside_project(p) for p in sys.path if "site-packages" in p),
         [p for p in sys.path if "site-packages" in p]),
        ("PyTorch is 2.8.0", torch.__version__.split("+")[0] == "2.8.0", torch.__version__),
        ("torchvision is 0.23.0", torchvision.__version__.split("+")[0] == "0.23.0", torchvision.__version__),
        ("Python runs natively on Apple silicon", platform.machine() == "arm64", platform.machine()),
        ("The MPS GPU is available", torch.backends.mps.is_available(), torch.backends.mps.is_available()),
    ]
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if all(ok for _, ok, _ in checks):
        print("\nEnvironment check PASSED.")
        return 0
    print("\nEnvironment check FAILED. Please stop here and send me this output.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
