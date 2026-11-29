import argparse
from pathlib import Path
import pandas as pd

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
    "FALL1": "standing_frontal-fall_supine", 
    "FALL2": "standing_frontal-fall_prone",
    "FALL3": "standing_back-fall_supine", 
    "FALL4": "standing_right-fall_rightside",
    "FALL5": "standing_left-fall_leftside",
}
TRIAL_COLUMNS = ["subject_id", "activity", "with_rifle", "repetition", "start_index", "end_index", "label"]

def get_label(activity):
    base_activity = activity[:-1] if activity.endswith("R") else activity
    return DESCRIPTION.get(base_activity)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path)
    parser.add_argument("--hz", type=int, choices=[50, 100])
    parser.add_argument("--trials", type=Path)
    args = parser.parse_args()
    if args.trials:
        trials_path = args.trials
    elif args.root and args.hz:
        trials_path = args.root / "parquet" / f"{args.hz}hz" / "trials.csv"
    else:
        parser.error("Provide --trials or both --root and --hz")
    if trials_path.exists():
        trials = pd.read_csv(trials_path)
        if "with_rifle" in trials.columns:
            flag = trials["with_rifle"].astype("string").str.strip().str.lower()
            if not flag.isin({"true", "false", "1", "0", "yes", "no"}).all():
                raise ValueError("Invalid with_rifle values")
            rifle = flag.isin({"true", "1", "yes"})
            if (trials["activity"].astype(str).str.endswith("R") & ~rifle).any():
                raise ValueError("Activity R suffix contradicts with_rifle")
        else:
            rifle = trials["activity"].astype(str).str.endswith("R")
        trials["activity"] = trials["activity"].astype(str).str.removesuffix("R")
        trials["with_rifle"] = rifle
        trials["label"] = trials["activity"].map(get_label)
        trials = trials[TRIAL_COLUMNS]

        trials.to_csv(trials_path, index=False)
        print(f"Updated {len(trials)} trials: {trials_path}")
        print(f"Trials with no label: {trials['label'].isna().sum()}")
        return
    if not (args.root and args.hz):
        parser.error("Creating new trials requires --root and --hz")
    input_dir = args.root / "merged" / f"{args.hz}hz"
    output_dir = trials_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    trials = []
    for i in range(1, 16):
        subject = f"ID{i}"
        files = sorted((input_dir / subject).glob("*.csv"))
        if not files:
            print(f"{subject}: no files found")
            continue
        data = []
        offset = 0
        for file in files:
            df = pd.read_csv(file).drop(columns=["timestamp_s"], errors="ignore")
            name = file.stem.removeprefix(f"{subject}_")
            activity, repetition = name.rsplit("_", 1)
            repetition = int(repetition.removeprefix("r"))
            start = offset
            end = start + len(df)
            trials.append({"subject_id": subject, "activity": activity.removesuffix("R"), "with_rifle": activity.endswith("R"), "repetition": repetition, "start_index": start, "end_index": end, "label": get_label(activity)})
            data.append(df)
            offset = end
        pd.concat(data, ignore_index=True).to_parquet(output_dir / f"{subject}.parquet", engine="pyarrow", compression="snappy", index=False)
        print(f"{subject}: {len(files)} trials, {offset} samples")
    result = pd.DataFrame(trials, columns=TRIAL_COLUMNS)
    result.to_csv(trials_path, index=False)
    print(f"Created {len(result)} trials: {trials_path}")
    print(f"Trials with no label: {result['label'].isna().sum()}")

if __name__ == "__main__":
    main()
