"""Download the small real-image set used by the second checkpoint stage.

160 photographs (about 2.8 MB) of bell pepper leaves, healthy or diseased, from
PlantVillage. Every file is checked against a recorded SHA-256 checksum.
This is not MVTec AD, and nothing here is used in the defect-detection results.
"""
import argparse
import hashlib
import json
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import certifi

PROJECT = Path(__file__).resolve().parents[1]
MANIFEST = PROJECT / "checks" / "pilot_manifest.json"
DESTINATION = PROJECT / "data" / "pilot"


def download(url, attempts=3):
    context = ssl.create_default_context(cafile=os.environ.get("SSL_CERT_FILE") or certifi.where())
    for attempt in range(1, attempts + 1):
        try:
            with urllib.request.urlopen(url, timeout=60, context=context) as response:
                return response.read()
        except OSError:
            if attempt == attempts:
                raise
            time.sleep(2 * attempt)


def is_valid(path, record):
    return path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"]


def fetch(record, base_url):
    target = DESTINATION / record["file"]
    if is_valid(target, record):
        return "already present"
    data = download(base_url + urllib.parse.quote(record["path"]))
    if hashlib.sha256(data).hexdigest() != record["sha256"]:
        raise ValueError(f"Checksum mismatch for {record['path']}")
    target.write_bytes(data)
    return "downloaded"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--show", action="store_true", help="describe the images without downloading them")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text())
    images = manifest["images"]
    print(f"{manifest['name']}\nSource:  {manifest['source']}\nLicence: {manifest['licence']}")
    print(f"Images:  {len(images)}, {sum(r['bytes'] for r in images) / 1e6:.1f} MB")
    print(f"Folder:  {DESTINATION}")
    if args.show:
        print("Nothing was downloaded.")
        return 0

    DESTINATION.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        outcomes = list(pool.map(lambda r: fetch(r, manifest["base_url"]), images))
    (DESTINATION / "SOURCE.txt").write_text(
        "\n".join(f"{k}: {manifest[k]}" for k in ("name", "source", "commit", "licence", "citation")) + "\n")
    print(f"{outcomes.count('downloaded')} downloaded, {outcomes.count('already present')} already present. "
          "All checksums match.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
