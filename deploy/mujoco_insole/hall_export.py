"""Hall field names and channel order for bilateral walk recordings."""
import json


def hall_channels(folder):
    with (folder / "settings.json").open() as f:
        mode = json.load(f)["hall"]["output"]
    with (folder / "channel_ids.json").open() as f:
        ids = json.load(f)
    field = {"delta": "hall_delta_uT", "absolute": "hall_absolute_uT"}[mode]
    return mode, field, ids


def read_walk_hall(arrays, folder):
    """Pre-v0.2.2 absolute recordings used the delta key. Resolve from run settings."""
    mode, key, ids = hall_channels(folder)
    if "hall_output" in arrays:
        if str(arrays["hall_output"]) != mode or arrays["hall_ids"].tolist() != ids:
            raise ValueError("Hall metadata differs between walk.npz and the run configuration")
    elif mode == "absolute" and key not in arrays:
        key = "hall_delta_uT"
    hall = arrays[key]
    if hall.shape != (len(arrays["time_s"]), 2, len(ids), 3):
        raise ValueError("Hall array dimensions differ from timestamps or channel IDs")
    return hall, mode, ids


def require_demo_hall(folder):
    """The historical six-second movie and report use a fixed 112-chip delta fixture."""
    with (folder / "settings.json").open() as f:
        mode = json.load(f)["hall"]["output"]
    if mode != "delta":
        raise ValueError("The six-second demo requires delta mode; use the walking exporter for absolute fields")
