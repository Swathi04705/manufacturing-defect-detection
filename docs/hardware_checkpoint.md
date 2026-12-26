# Defect detection: environment setup and hardware checkpoint

This phase answers one question: can this MacBook Air (M4, 16 GB) reliably train, save and run
MobileNetV2? It does not download MVTec AD, and it does not start the main project.

## What is in this folder

| File | Purpose |
|---|---|
| `pyproject.toml` | The project's dependencies, with exact versions |
| `uv.lock` | Exact version and checksum of every package, including indirect ones |
| `.python-version` | The exact Python version, 3.12.16 |
| `env.sh` | Keeps everything inside this folder, for the current Terminal window only |
| `checks/verify_environment.py` | Confirms versions, isolation and GPU access |
| `checks/checkpoint.py` | The hardware checkpoint |
| `checks/fetch_pilot_images.py` | Downloads the 160 small real photographs for stage 2 |
| `checks/pilot_manifest.json` | Source, licence, split and checksum of each of those photographs |
| `docs/evaluation_protocol.md` | Official MVTec AD benchmark versus our own experiment |

## How the isolation works

uv, Python, all packages and the download cache live in `.tools/`, `.uv/` and `.venv/` inside this
folder. Apple's Python 3.9 and its PyTorch are not used or changed. Nothing is added to Homebrew or to
your shell settings. To undo everything, move this folder to the Trash.

## Steps

Run one step at a time and stop if a step reports a failure.

### Step 1. Unpack the project

```bash
mkdir -p ~/Projects
unzip ~/Downloads/defect-detection.zip -d ~/Projects
cd ~/Projects/defect-detection
```

Creates a `Projects` folder, unpacks the files there and moves into the project. If Safari already
unpacked the zip, use `mv ~/Downloads/defect-detection ~/Projects/` instead of the `unzip` line.

### Step 2. Download the uv installer and check it

```bash
curl -LsSf -o uv-installer.sh https://github.com/astral-sh/uv/releases/download/0.14.0/uv-installer.sh
echo "1cf969be5fcc047c827961e3d01261692caa370a456a3c422cdb1e8baed247f3  uv-installer.sh" | shasum -a 256 -c
```

uv creates the environment and installs exact package versions. The first command only downloads the
official installer for version 0.14.0. The second confirms that it is the file these steps were tested
with.

**Expected:** `uv-installer.sh: OK`. If it says FAILED, stop.

### Step 3. Install uv inside the project

```bash
UV_UNMANAGED_INSTALL="$PWD/.tools" sh uv-installer.sh
source env.sh
uv --version
```

The first command installs uv into `.tools/` and leaves your shell settings alone. The second points
uv at this folder. The third confirms the version.

**Expected:** a line starting with `uv 0.14.0`.

`source env.sh` only lasts for the current window. In every new Terminal window, run this first:

```bash
cd ~/Projects/defect-detection && source env.sh
```

### Step 4. Install Python and the packages

```bash
uv python install 3.12.16
uv sync --locked
```

The first command places a private Python in `.uv/python/`. The second creates `.venv/` and installs
exactly what `uv.lock` lists. It refuses to continue if the lock file and `pyproject.toml` disagree.
The packages are a download of about 100 MB and take up about 0.5 GB once installed.

### Step 5. Verify the environment

```bash
.venv/bin/python checks/verify_environment.py
```

Changes nothing. It checks the versions, that everything loads from this folder, and that the GPU is
visible.

**Expected:** `Environment check PASSED.`

### Step 6. Stage 1, synthetic images

Plug in the charger, close heavy apps and keep the lid open.

```bash
caffeinate -i .venv/bin/python checks/checkpoint.py synthetic
```

`caffeinate -i` is part of macOS and stops the Mac from sleeping while the command runs. The script
works offline and does the following:

1. Runs one training step with CPU fallback off and compares it with the same step on the CPU.
2. Trains MobileNetV2 on generated surfaces with scratches and spots, then tests it on unseen ones.
3. Saves the model, reloads it in a new process and runs it on the CPU.
4. Creates a Grad-CAM heatmap.
5. Measures speed and memory at batch sizes 4, 8, 16, 32 and 64.
6. Trains continuously for 10 minutes and records any slowdown, because the Air has no fan.

No memory limit or batch size is required to pass. Before each larger batch, the script estimates its
memory from the previous measurement and skips it if that is more than the memory free at that moment.
Add `--ignore-memory-guard` to try it anyway, or choose your own sizes, for example
`--batch-sizes 8 24 48`. Press Control-C to stop at any time.

**Expected:** `Stage 'synthetic' PASSED.`

### Step 7. Look at the real-image source, then download it

```bash
.venv/bin/python checks/fetch_pilot_images.py --show
.venv/bin/python checks/fetch_pilot_images.py
```

The first command only prints the source, licence and size. The second downloads the images into
`data/pilot/` and checks each one.

They are 160 photographs (2.8 MB) of bell pepper leaves, 80 healthy and 80 diseased, from
[PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset). The licence is CC BY-SA 3.0. They
stand in for "normal" and "defective" because they are small, openly licensed and need no MVTec AD
download. They test the hardware and image loading only, and are not part of the project's results.
Every photograph shows a different leaf, so no leaf is in both training and testing.

### Step 8. Stage 2, real photographs

```bash
caffeinate -i .venv/bin/python checks/checkpoint.py real
```

Downloads the official pretrained MobileNetV2 weights once (about 14 MB, from PyTorch, into `models/`).
It then trains on 112 photographs, tests on the other 48, and repeats the saving, CPU and Grad-CAM
checks. It uses the batch size suggested by stage 1 unless you add `--batch-size`.

**Expected:** `Stage 'real' PASSED.`

### Step 9. Get the combined result

```bash
.venv/bin/python checks/checkpoint.py verdict
```

Reads both results and writes `results/checkpoint_summary.md`. It says **PASSED** only if both stages
finished on the MPS GPU and every check passed.

**Then stop here.** Share the summary and the two images in `results/` for review before the next phase.

## What counts as a pass

| Check | Pass condition | Why |
|---|---|---|
| Operations | None unsupported, with CPU fallback off | Slow CPU fallback would otherwise stay hidden |
| Same maths as the CPU | Probabilities within 0.01, gradient similarity above 0.99 | Catches silently wrong GPU results |
| Weight updates | Every layer changes | Catches layers that silently stop learning |
| Learning | Loss at least halves | Shows that training works |
| Unseen images | Better than guessing could reach 1% of the time | Shows it did not only memorise |
| Saving | Loads in a new CPU process, probabilities within 0.01 | Shows the model works without the GPU |
| Continuous training | Finishes with no invalid loss values | Shows stability when warm |
| Grad-CAM | A valid, non-flat heatmap | Shows the method runs. It does not prove the focus is right |

Speed, memory, swap and slowdown are reported only. macOS memory and swap figures cover the whole Mac,
so other open apps affect them.

## If something fails

Stop and share the full output. Do not upgrade PyTorch or turn on CPU fallback to get past an error.
