import argparse
import re
from pathlib import Path
import numpy as np
import pandas as pd

DEVICES = ("CHEST", "LEFT", "RIGHT")
AXES = (("ax", "ay", "az"), ("wx", "wy", "wz"))
PATTERN = re.compile(r"^(ID\d+)_(.+)_r(\d+)_(CHEST|LEFT|RIGHT)$", re.I)

def read_streams(path):
    df = pd.read_csv(path)
    required = {"timestamp_relative_s", "ax", "ay", "az", "wx", "wy", "wz"}
    if missing := required - set(df.columns):
        raise ValueError(f"{path}: missing columns {sorted(missing)}")
    if not np.isfinite(pd.to_numeric(df["timestamp_relative_s"], errors="coerce")).all():
        raise ValueError(f"{path}: invalid timestamps")
    df["t"] = (df["timestamp_relative_s"] * 1000).round().astype("int64")
    streams = {}
    for axes in AXES:
        part = df[["t", *axes]].dropna().sort_values("t").drop_duplicates("t")
        if len(part) < 2:
            raise ValueError(f"{path}: {axes} has fewer than two distinct timestamps")
        streams[axes] = (part["t"].to_numpy(), part[list(axes)].to_numpy())
    return streams

def merge(streams, hz):
    start = max(t[0] for t, _ in streams.values())
    end = min(t[-1] for t, _ in streams.values())
    if end <= start:
        raise ValueError("Sensor streams have no common time interval")
    step = 1000 // hz
    grid = np.arange(((start + step - 1) // step) * step, end + 1, step)
    data = {"timestamp_s": grid / 1000}
    for device in DEVICES:
        for axes in AXES:
            t, values = streams[device, axes]
            for i, axis in enumerate(axes):
                data[f"{device.lower()}_{axis}"] = np.interp(grid, t, values[:, i])
    return pd.DataFrame(data)

DESCRIPTION = {
    "ADL1": "standing", 
    "ADL2": "walking", 
    "ADL3": "running", 
    "ADL4": "jumping",
    "ADL5": "walking-upstairs", 
    "ADL6": "walking-downstairs", 
    "ADL7": "standing_sit-down_sitting",
    "ADL8": "sitting_stand-up_standing", 
    "ADL9": "walking-uphill", 
    "ADL10": "walking-downhill",
    "ADL11": "running-uphill", 
    "ADL12": "running-downhill", 
    "MO1": "walking-shooting", 
    "MO2": "walking-quick-shooting", 
    "MO3": "standing_kneel-down_kneeling-shooting",
    "MO4": "walking_kneel-down_kneeling-shooting", 
    "MO5": "running_kneel-down_kneeling-shooting",
    "MO6": "standing_prone-down_prone-shooting", 
    "MO7": "walking_prone-down_prone-shooting",
    "MO8": "running_prone-down_prone-shooting", 
    "MO9": "crawling",
    "FALL1": "standing_fall-forward_supine", 
    "FALL2": "standing_fall-forward_prone",
    "FALL3": "standing_fall-backward_supine", 
    "FALL4": "standing_fall-right_lying-right-side",
    "FALL5": "standing_fall-left_lying-left-side",
}
TRIAL_COLUMNS = ["subject_id", "activity", "with_rifle", "repetition", "start_index", "end_index", "label"]

def get_label(activity):
    base_activity = activity[:-1] if activity.endswith("R") else activity
    return DESCRIPTION.get(base_activity)

def main():
    parser = argparse.ArgumentParser(description="Prepare participant Parquets directly from raw device CSVs.")
    parser.add_argument("--root", type=Path, required=True, help="Directory containing raw device CSVs")
    parser.add_argument("--output", type=Path, required=True, help="Directory for participant Parquets")
    parser.add_argument("--trials", type=Path, help="Trial inventory path (default: OUTPUT/trials.csv)")
    parser.add_argument("--hz", type=int, choices=(50, 100), default=50)
    args = parser.parse_args()
    trials_path = args.trials or args.output / "trials.csv"

    subjects = {}
    for path in sorted(args.root.rglob("*.csv")):
        match = PATTERN.fullmatch(path.stem)
        if not match:
            continue
        subject, activity, repetition, device = match.groups()
        subject = subject.upper()
        activity = activity.upper().replace("_", "")
        trial = f"{subject}_{activity}_r{repetition}"
        paths = subjects.setdefault(subject, {}).setdefault(trial, {})
        device = device.upper()
        if device in paths:
            raise ValueError(f"Duplicate device recording: {trial}_{device}")
        paths[device] = path

    if not subjects:
        raise ValueError(f"No device recordings found in {args.root}")

    # Fail on incomplete recordings instead of silently changing the inventory.
    for subject, trials in subjects.items():
        for trial, paths in trials.items():
            missing = set(DEVICES) - paths.keys()
            if missing:
                raise ValueError(f"{trial}: missing devices {sorted(missing)}")
            activity, _ = trial.removeprefix(f"{subject}_").rsplit("_r", 1)
            if get_label(activity) is None:
                raise ValueError(f"{trial}: unknown activity {activity}")

    if trials_path.exists() or any(args.output.glob("*.parquet")):
        parser.error("Output already exists. Choose new paths to avoid overwriting data.")

    args.output.mkdir(parents=True, exist_ok=True)
    trials_path.parent.mkdir(parents=True, exist_ok=True)
    inventory = []
    for subject in sorted(subjects, key=lambda s: int(s[2:])):
        data = []
        offset = 0
        # Preserve the original Windows Path ordering on every OS.
        for trial, paths in sorted(subjects[subject].items(), key=lambda item: item[0].casefold()):
            activity, repetition = trial.removeprefix(f"{subject}_").rsplit("_r", 1)
            try:
                streams = {(device, axes): values
                           for device in DEVICES
                           for axes, values in read_streams(paths[device]).items()}
                frame = merge(streams, args.hz).drop(columns="timestamp_s")
                if frame.empty or not np.isfinite(frame.to_numpy()).all():
                    raise ValueError("Empty or non-finite synchronized measurements")
            except Exception as exc:
                raise ValueError(f"{trial}: {exc}") from exc

            end = offset + len(frame)
            inventory.append({"subject_id": subject,
                              "activity": activity.removesuffix("R"),
                              "with_rifle": activity.endswith("R"),
                              "repetition": int(repetition),
                              "start_index": offset,
                              "end_index": end,
                              "label": get_label(activity)})
            data.append(frame)
            offset = end

        pd.concat(data, ignore_index=True).to_parquet(
            args.output / f"{subject}.parquet", engine="pyarrow",
            compression="snappy", index=False)
        print(f"{subject}: {len(data)} trials, {offset} samples")

    pd.DataFrame(inventory, columns=TRIAL_COLUMNS).to_csv(trials_path, index=False)
    print(f"Created {len(inventory)} trials: {trials_path}")


if __name__ == "__main__":
    main()
