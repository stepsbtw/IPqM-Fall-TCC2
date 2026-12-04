#!/usr/bin/env python3
"""Fit final RF models on all eligible windows and export them to the live service.

This is deployment training, not LOSO evaluation. No test metrics are produced.
"""
import argparse
import importlib.util
import json
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier

from service.server.features import DEVICES, FEATURE_SET, feature_names, extract_window, from_devices

ROOT = Path(__file__).resolve().parent
RAW = [f'{d}_{a}' for d in DEVICES for a in ('ax', 'ay', 'az', 'wx', 'wy', 'wz')]


def load_trainer():
    spec = importlib.util.spec_from_file_location('ipqm_training', ROOT / '4_train.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def validate_trial_inventory(frame, path):
    """Check the window offsets against the inventory of the supplied Parquets."""
    keys = ['subject_id', 'activity', 'with_rifle', 'repetition']
    trials = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = set(keys + ['start_index', 'end_index'])
    if not required <= set(trials):
        raise ValueError(f'{path}: missing {sorted(required - set(trials))}')
    for k in keys:
        trials[k] = trials[k].str.strip()
    flags = trials.with_rifle.str.lower()
    if not flags.isin({'true', 'false', '1', '0', 'yes', 'no'}).all():
        raise ValueError(f'{path}: invalid rifle metadata')
    trials['with_rifle'] = flags.isin({'true', '1', 'yes'})
    trials['repetition'] = trials.repetition.str.replace(r'\.0$', '', regex=True)
    if trials.duplicated(keys).any():
        raise ValueError(f'{path}: duplicate recording identities')
    for k in ('start_index', 'end_index'):
        v = pd.to_numeric(trials[k], errors='raise')
        if not np.isfinite(v).all() or not (v % 1 == 0).all():
            raise ValueError(f'{path}: invalid {k}')
        trials[k] = v.astype('int64')
    lengths = {}
    for subject, group in trials.groupby('subject_id'):
        group = group.sort_values('start_index')
        starts, ends = group.start_index.to_numpy(), group.end_index.to_numpy()
        if starts[0] < 0 or (ends <= starts).any() or (starts[1:] < ends[:-1]).any():
            raise ValueError(f'{subject}: invalid trial offsets')
        names = (group.subject_id + '_' + group.activity + group.with_rifle.map({True: 'R', False: ''}) + '_r' + group.repetition).str.casefold()
        if not names.is_monotonic_increasing:
            raise ValueError(f'{subject}: Parquet inventory is not in the original recording order. Rebuild with corrected 0_prepare.py.')
        lengths[subject] = int(ends[-1])
    if set(lengths) != set(frame.subject_id):
        raise ValueError('Windows and trial inventory contain different participants')
    aligned = frame[keys + ['start_index','end_index']].merge(
        trials[keys + ['start_index','end_index']], on=keys, how='left',
        suffixes=('_window','_trial'), validate='many_to_one')
    invalid = ~(aligned.start_index_window.ge(aligned.start_index_trial) &
                aligned.end_index_window.le(aligned.end_index_trial))
    if invalid.any():
        raise ValueError(f'{int(invalid.sum())} windows do not match trial offsets; use the inventory that was generated with these Parquets')
    first = aligned.groupby(keys, sort=False)[['start_index_window','start_index_trial']].min()
    if not first.start_index_window.eq(first.start_index_trial).all():
        raise ValueError('First window offsets differ from the trial inventory; regenerate windows from the matching Parquets and trials')
    print(f'Validated {len(frame):,} window bounds against {len(trials):,} trials', flush=True)
    return lengths


def features_for_windows(frame, parquet_dir, expected_lengths):
    """Use the service extractor on all streams once; select features later."""
    X = np.empty((len(frame), len(feature_names())), dtype=np.float32)
    for subject, rows in frame.groupby('subject_id', sort=False):
        raw = pd.read_parquet(parquet_dir / f'{subject}.parquet', columns=RAW)[RAW].to_numpy(dtype=np.float32)
        if len(raw) < expected_lengths[subject]:
            raise ValueError(f'{subject}: Parquet length {len(raw)} is shorter than the final recorded offset {expected_lengths[subject]}')
        samples = from_devices({d: raw[:, i*6:(i+1)*6] for i, d in enumerate(DEVICES)})
        for j, (a, b) in zip(rows.index, rows[['start_index','end_index']].itertuples(index=False, name=None)):
            if not 0 <= a < b <= len(samples):
                raise ValueError(f'{subject}: invalid indices [{a}, {b})')
            X[j] = extract_window(samples[a:b])
        print(f'{subject}: {len(rows):,} windows extracted', flush=True)
    return X


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows', type=Path, required=True)
    p.add_argument('--trials', type=Path, help='Trial inventory created with the supplied Parquets (default: trials.csv next to windows CSV)')
    p.add_argument('--parquet-dir', type=Path, required=True, help='50 Hz participant Parquet files')
    p.add_argument('--output', type=Path, default=ROOT / 'service/server/models')
    p.add_argument('--tasks', default='fall,posture,movement,shooting,new_flat', help='Comma-separated tasks or all')
    p.add_argument('--devices', default='all', help='Comma-separated devices, or all')
    p.add_argument('--ablate-devices', action='store_true', help='Train all seven nonempty device subsets')
    p.add_argument('--chest-acc-only', action='store_true', help='Train models without chest gyro (all other devices retain gyro)')
    p.add_argument('--trees', type=int, default=None)
    p.add_argument('--max-depth', type=int, default=None)
    p.add_argument('--min-samples-leaf', type=int, default=None)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--jobs', type=int, default=-1)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args(argv)
    trainer = load_trainer()
    definitions = trainer.read_task_definitions(args.windows)
    tasks = trainer._select_names(args.tasks, tuple(definitions), '--tasks')
    selected = trainer._select_names(args.devices, DEVICES, '--devices')
    if args.ablate_devices and set(selected) != set(DEVICES):
        p.error('--ablate-devices requires all devices')
    configs = ([ds for k in range(1, len(DEVICES)+1) for ds in combinations(DEVICES,k)]
               if args.ablate_devices else [tuple(d for d in DEVICES if d in selected)])
    if args.chest_acc_only:
        configs = [ds for ds in configs if 'chest' in ds]
        if not configs:
            p.error('--chest-acc-only requires chest')
    frame = trainer._load_windows(args.windows, tasks, 'DEPLOY', definitions)
    sizes = (frame.end_index - frame.start_index).unique()
    if len(sizes) != 1 or sizes[0] not in (100, 250):
        p.error('Service supports 100 or 250 samples at 50 Hz (2 or 5 seconds)')
    n = int(sizes[0]); seconds = n // 50
    subjects = sorted(frame.subject_id.unique(), key=trainer._subject_sort)
    if len(subjects) != 15:
        p.error('Final IPqM-Fall deployment expects all 15 participants')
    destinations = {}
    for ds in configs:
        modality = ('acc' if len(ds)==1 else 'chest_acc') if args.chest_acc_only else 'acc_gyro'
        for task in tasks:
            dest = args.output / '_'.join(ds) / modality / str(seconds) / 'RF' / task
            if dest.exists() and not args.overwrite:
                p.error(f'{dest} exists; use --overwrite or another output directory')
            destinations[ds,task] = dest
    print(f'Final fit: {len(subjects)} participants, {len(frame):,} windows; no held-out evaluation', flush=True)
    expected_lengths = validate_trial_inventory(frame, args.trials or args.windows.with_name('trials.csv'))
    X = features_for_windows(frame, args.parquet_dir, expected_lengths)
    full_names = feature_names()
    params = {'random_state': args.seed, 'n_jobs': args.jobs}
    params.update({k:v for k,v in {'n_estimators':args.trees,'max_depth':args.max_depth,'min_samples_leaf':args.min_samples_leaf}.items() if v is not None})
    for ds in configs:
        names = feature_names(FEATURE_SET, ds, args.chest_acc_only)
        subset = X[:, [full_names.index(name) for name in names]]
        for task in tasks:
            col, classes = definitions[task]
            y = frame[col].astype(str).to_numpy()
            mask = y != 'unknown'
            if len(set(y[mask])) < 2:
                raise ValueError(f'{task}: fewer than two eligible classes')
            model = RandomForestClassifier(**params).fit(subset[mask], y[mask])
            if set(model.classes_) != set(classes):
                raise ValueError(f'{task}: unexpected class order')
            dest = destinations[ds,task]; dest.mkdir(parents=True, exist_ok=True)
            manifest = {'model':'rf','task':task,'feature_set':FEATURE_SET,
                        'devices':list(ds),'device_sensors':{d: (['acc'] if args.chest_acc_only and d=='chest' else ['acc','gyro']) for d in ds},
                        'sample_rate_hz':50,'window_seconds':seconds,'window_samples':n,
                        'selected_indices':list(range(len(names))),'selected_names':names,
                        'model_classes':model.classes_.tolist(),
                        'fit_subjects':subjects,'fit_windows':int(mask.sum()),
                        'class_counts':{c:int((y==c).sum()) for c in classes},
                        'estimator_params':model.get_params(), 'sklearn_version':sklearn.__version__}
            joblib.dump(model, dest / 'model.joblib', compress=3)
            (dest / 'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
            print(f'{dest}: {mask.sum():,} windows, {len(names)} features, {len(classes)} classes',flush=True)


if __name__ == '__main__':
    main()
