import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CLASS_ORDER = {'flat': ('crawling',
          'lying-left-side',
          'prone',
          'lying-right-side',
          'supine',
          'prone-shooting',
          'fall-backward',
          'fall-forward',
          'fall-left',
          'fall-right',
          'jumping',
          'running',
          'running-downhill',
          'running-uphill',
          'kneel-down',
          'prone-down',
          'sit-down',
          'stand-up',
          'sitting',
          'standing',
          'kneeling-shooting',
          'walking',
          'walking-downhill',
          'walking-downstairs',
          'walking-uphill',
          'walking-upstairs',
          'walking-shooting',
          'walking-quick-shooting'),
 'fall': ('fall', 'non-fall'),
 'shooting': ('non-shooting', 'shooting')}

def _select_names(value, allowed, name):
    value = value.strip().lower()
    if value in ('all', 'both'):
        return list(allowed)
    selected = [part.strip() for part in value.split(',') if part.strip()]
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(allowed):
        raise ValueError(f'{name}: choose unique values from {list(allowed)}')
    return selected


def _sensor_layout(value, devices):
    """Wrists always use ACC+GYRO; only chest may omit GYRO."""
    devices = tuple(d for d in DEVICES if d in devices)
    value = value.strip().lower()
    layout = {d: ('acc', 'gyro') for d in devices}
    if ':' not in value and ';' not in value:
        selected = _select_names(value, SENSORS, '--sensors')
        if set(selected) == {'acc'}:
            if 'chest' not in devices:
                raise ValueError('ACC-only is available only for chest')
            layout['chest'] = ('acc',)
        elif set(selected) != set(SENSORS):
            raise ValueError('Use acc or acc,gyro')
    else:
        explicit = {}
        for entry in value.split(';'):
            device, sep, selection = entry.partition(':')
            device = device.strip()
            if not sep or device not in devices or device in explicit:
                raise ValueError('Invalid explicit sensor layout')
            chosen = _select_names(selection, SENSORS, '--sensors')
            explicit[device] = tuple(s for s in SENSORS if s in chosen)
        if set(explicit) != set(devices):
            raise ValueError('Explicit layout must cover all selected devices')
        layout = {d: explicit[d] for d in devices}
    for d, sensors in layout.items():
        allowed = (('acc',), SENSORS) if d == 'chest' else (SENSORS,)
        if sensors not in allowed:
            raise ValueError(f'Invalid sensors for {d}: {sensors}')
    return layout


def all_layouts():
    from itertools import combinations
    for n in range(1, len(DEVICES) + 1):
        for devices in combinations(DEVICES, n):
            yield _sensor_layout('all', devices)
            if 'chest' in devices:
                yield _sensor_layout('acc', devices)


def model_path(root, layout, task, no_mag=False):
    path = root / '-'.join(layout)
    if 'chest' in layout:
        path /= '-'.join(layout['chest'])
    if no_mag:
        path /= 'no_mag'
    return path / f'{task}.joblib'


def _sensor_layout_key(layout):
    choices = list(layout.values())
    if all(v == choices[0] for v in choices):
        return ','.join(choices[0])
    return ';'.join(f'{d}:{",".join(v)}' for d, v in layout.items())


DEVICES = ('chest', 'left', 'right')


SENSORS = ('acc', 'gyro')


TIME_STATS = ('mean', 'std', 'min', 'max', 'iqr', 'maxad', 'minad')


RAW = [f'{device}_{axis}' for device in DEVICES for axis in ('ax', 'ay', 'az', 'wx', 'wy', 'wz')]


MAG = [f'{device}_{sensor}_mag' for device in DEVICES for sensor in ('a', 'w')]


CHANNELS = RAW + MAG


def feature_spec():
    meta = []
    for stat in TIME_STATS:
        group = 'time'
        for device in DEVICES:
            for axis in ('ax', 'ay', 'az', 'wx', 'wy', 'wz'):
                sensor = 'acc' if axis.startswith('a') else 'gyro'
                meta.append((f'{device}_{axis}_{stat}', device, sensor, group, False))
        for device in DEVICES:
            for letter, sensor in (('a', 'acc'), ('w', 'gyro')):
                meta.append((f'{device}_{letter}_mag_{stat}', device, sensor, group, True))
    return meta


def extract_window(window):
    w = np.asarray(window, dtype=np.float64)
    n = len(w)
    if n < 8 or w.ndim != 2 or w.shape[1] != len(CHANNELS):
        raise ValueError('Each window requires at least 8 samples and 24 channels')
    centered = w - w.mean(axis=0)
    q25, q75 = np.percentile(w, [25, 75], axis=0)
    ad = np.abs(np.diff(w, axis=0))
    by_stat = {'mean': w.mean(axis=0), 'std': np.sqrt(np.mean(centered ** 2, axis=0)), 'min': w.min(axis=0), 'max': w.max(axis=0), 'iqr': q75 - q25, 'maxad': ad.max(axis=0), 'minad': ad.min(axis=0)}
    values = np.concatenate([by_stat[name] for name in TIME_STATS]).astype(np.float32)
    if values.shape != (len(TIME_STATS) * len(CHANNELS),) or not np.isfinite(values).all():
        raise ValueError('Invalid extracted feature vector')
    return values


def extract_subject(subject, rows, parquet_dir):
    frame = pd.read_parquet(parquet_dir / f'{subject}.parquet', columns=RAW)
    raw = frame[RAW].to_numpy(dtype=np.float32)
    if not np.isfinite(raw).all():
        raise ValueError(f'{subject}: non-finite IMU samples')
    mags = []
    for i in (0, 6, 12):
        mags += [np.linalg.norm(raw[:, i:i + 3], axis=1), np.linalg.norm(raw[:, i + 3:i + 6], axis=1)]
    samples = np.column_stack([raw, *mags])
    X = np.empty((len(rows), len(TIME_STATS) * len(CHANNELS)), dtype=np.float32)
    for k, (start, end) in enumerate(rows[['start_index', 'end_index']].itertuples(index=False, name=None)):
        start = int(start)
        end = int(end)
        if start < 0 or end <= start or end > len(samples):
            raise ValueError(f'{subject}: invalid window [{start}, {end})')
        X[k] = extract_window(samples[start:end])
    return X


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('task', nargs='?', choices=[*CLASS_ORDER, 'all'], default='all')
    parser.add_argument('--windows', type=Path, default=Path('dataset/windows_2_1.csv'))
    parser.add_argument('--parquet-dir', type=Path, default=Path('dataset/50hz'))
    parser.add_argument('--devices', default=None)
    parser.add_argument('--sensors', default=None,
                        help='acc means chest ACC only; wrists always ACC+GYRO')
    parser.add_argument('--all-layouts', action='store_true')
    parser.add_argument('--no-magnitudes', action='store_true')
    parser.add_argument('--both-magnitudes', action='store_true')
    parser.add_argument('--output', type=Path, help='Custom .joblib path for one model')
    parser.add_argument('--output-root', type=Path, default=Path('deployment/rf'))
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()

    if args.no_magnitudes and args.both_magnitudes:
        parser.error('Choose only one magnitude option')
    if args.all_layouts and (args.devices is not None or args.sensors is not None):
        parser.error('--all-layouts cannot be combined with --devices or --sensors')
    tasks = list(CLASS_ORDER) if args.task == 'all' else [args.task]
    batch = args.all_layouts or (args.task == 'all' and args.devices is None and args.sensors is None)
    layouts = list(all_layouts()) if batch else [
        _sensor_layout(args.sensors or 'all', _select_names(args.devices or 'all', DEVICES, '--devices'))]
    magnitude_options = (False, True) if args.both_magnitudes else (args.no_magnitudes,)
    if args.output and len(tasks) * len(layouts) * len(magnitude_options) != 1:
        parser.error('--output requires exactly one model; use --output-root for batches')
    if args.output and args.output.suffix != '.joblib':
        parser.error('--output must end in .joblib')

    jobs = []
    for layout in layouts:
        for no_mag in magnitude_options:
            for task in tasks:
                path = args.output or model_path(args.output_root, layout, task, no_mag)
                if path.exists() and not args.overwrite:
                    print(f'Skipping existing {path}')
                else:
                    jobs.append((layout, no_mag, task, path))
    if not jobs:
        print('No models to train.')
        return

    windows = pd.read_csv(args.windows).reset_index(drop=True)
    subjects = [f'ID{i}' for i in range(1, 16)]
    if set(windows.subject_id) != set(subjects):
        raise ValueError('Expected ID1 through ID15')
    if not (windows.end_index - windows.start_index).eq(100).all():
        raise ValueError('Expected 100 samples per window')

    labels = {}
    for task in dict.fromkeys(j[2] for j in jobs):
        column = task if task in windows else task + '_label'
        y = windows[column].fillna('unknown').astype(str).str.strip()
        if task == 'shooting':
            y = y.replace('event', 'unknown')
        classes = set(CLASS_ORDER[task])
        if set(y) - {'unknown', ''} != classes:
            raise ValueError(f'{task}: unexpected or missing training labels: {set(y) - {"unknown", ""}}')
        valid = y.isin(classes)
        if set(windows.loc[valid, 'subject_id']) != set(subjects):
            raise ValueError(f'{task}: every participant must contribute labeled windows')
        labels[task] = (valid.to_numpy(), y.to_numpy())

    # Extract features once and reuse across layouts and tasks.
    X = np.empty((len(windows), len(TIME_STATS) * len(CHANNELS)), dtype=np.float32)
    for subject in subjects:
        rows = windows.loc[windows.subject_id == subject]
        X[rows.index] = extract_subject(subject, rows, args.parquet_dir)
        print(f'{subject}: {len(rows)} windows', flush=True)

    spec = feature_spec()
    for i, (layout, no_mag, task, path) in enumerate(jobs, 1):
        mask = [i for i, (_, d, s, _, mag) in enumerate(spec)
                if s in layout.get(d, ()) and not (mag and no_mag)]
        valid, y = labels[task]
        model = make_pipeline(StandardScaler(), RandomForestClassifier(
            n_estimators=100, criterion='gini', max_features='sqrt',
            random_state=42, n_jobs=-1))
        print(f'[{i}/{len(jobs)}] Training {path} ({len(mask)} features)', flush=True)
        model.fit(X[np.ix_(valid, mask)], y[valid])
        config = dict(devices=','.join(layout), sensors=_sensor_layout_key(layout),
                      magnitude='no_mag' if no_mag else 'mag')
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix('.tmp')
        joblib.dump(dict(model=model, task=task, classes=list(CLASS_ORDER[task]),
                         model_classes=list(model.classes_), model_type='rf',
                         feature_indices=mask, feature_names=[spec[i][0] for i in mask],
                         raw_channels=RAW, channels=CHANNELS, time_stats=TIME_STATS,
                         configuration=config, hz=50, window_samples=100,
                         subjects=subjects, n_train=int(valid.sum())), temporary)
        temporary.replace(path)
        print(f'Saved {path}', flush=True)


if __name__ == '__main__':
    main()
