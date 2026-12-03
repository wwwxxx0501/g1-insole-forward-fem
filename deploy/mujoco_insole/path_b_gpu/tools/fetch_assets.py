"""Fetch fixed upstream G1 assets. A completed asset directory is reusable offline."""
import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
import time
import tempfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
MENAGERIE = "98a70c569c4c1b6da467a20012f766ee1f8dc521"
RL = "4960b84732b0c2ec593dccbfe963fda1bcd7b1e3"
MOTOR = "1eb6642e3f3fdfb7fb13a9794fd6a2dd93ea0e7d"
RAW = "https://raw.githubusercontent.com"
WALK = f"{RAW}/unitreerobotics/unitree_rl_lab/{RL}/deploy/robots/g1_29dof/config/policy/velocity/v0"
WALK_FILES = {
    "exported/policy.onnx": "610c27e463a8f666aa50a06346678c00b4df3859f10b54bcc1f817c28251406f",
    "params/deploy.yaml": "64b04c0596a7010f39f8ac6e9ec46dc750141063cdcf2d42c83ecc444e57bc63",
}


def fetch(url, path, digest=None, git_blob=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    def verify(data):
        result = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() if git_blob else hashlib.sha256(data).hexdigest()
        if digest and result != digest:
            raise ValueError(f"Content mismatch for {path}")
    if path.exists():
        verify(path.read_bytes())
        return
    for attempt in range(3):
        try:
            with urlopen(url, timeout=60) as response:
                data = response.read()
            verify(data)
            break
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(1 + attempt)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        f.write(data)
    Path(f.name).replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--assets", type=Path, default=ROOT / "assets")
    p.add_argument("--dances", action="store_true")
    args = p.parse_args()
    assets = args.assets.resolve()
    assets.mkdir(parents=True, exist_ok=True)
    model = assets / "unitree_g1"
    def fetch_model(row):
        file = row["path"]
        fetch(f"{RAW}/google-deepmind/mujoco_menagerie/{MENAGERIE}/unitree_g1/{file}", model / file, row["sha"], True)

    manifest = json.loads(Path(__file__).with_name("g1_assets.json").read_text())
    with ThreadPoolExecutor(max_workers=6) as workers:
        list(workers.map(fetch_model, manifest))
    if hashlib.sha256((model / "g1.xml").read_bytes()).hexdigest() != "106adfe8ad759da081d4eaef3a34fc28d6c4c99f3c7f4a385decbac402a51489":
        raise SystemExit("Unexpected G1 model revision")
    for remote, sha in WALK_FILES.items():
        fetch(f"{WALK}/{remote}", assets / "policy" / Path(remote).name, sha)
    fetch(f"{RAW}/unitreerobotics/unitree_rl_lab/{RL}/LICENCE", assets / "policy/LICENSE")
    if args.dances:
        for row in json.loads(Path(__file__).with_name("dance_assets.json").read_text()):
            rel = row["path"].split("/mimic/")[1]
            fetch(f"{RAW}/unitreerobotics/unitree_rl_lab/{RL}/{row['path']}", assets / "motions" / rel, row["sha"], True)
        fetch(f"{RAW}/unitreerobotics/unitree_mujoco/{MOTOR}/unitree_robots/g1/g1_29dof.xml", assets / "official_g1_29dof.xml", "423e28bd718b19f7a65cda539b6f794ddbb268b4b9bdbd85f4bd982b30729617")
        fetch(f"{RAW}/unitreerobotics/unitree_mujoco/{MOTOR}/LICENSE", assets / "unitree_mujoco-LICENSE")
    print(f"Assets ready in {assets}")


if __name__ == "__main__":
    main()
