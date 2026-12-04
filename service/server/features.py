"""Seven temporal descriptors used by IPqM-Fall's final RF experiments."""
import numpy as np

DEVICES = ('chest', 'left', 'right')
TIME_STATS = ('mean', 'std', 'min', 'max', 'iqr', 'maxad', 'minad')
FEATURE_SET = 'time_v2'


def channels(devices=DEVICES, chest_acc_only=False):
    raw = [f'{d}_{a}' for d in devices for a in
           (('ax', 'ay', 'az') if chest_acc_only and d == 'chest' else
            ('ax', 'ay', 'az', 'wx', 'wy', 'wz'))]
    mag = [f'{d}_{s}_mag' for d in devices for s in
           (('a',) if chest_acc_only and d == 'chest' else ('a', 'w'))]
    return raw + mag


def feature_names(feature_set=FEATURE_SET, devices=DEVICES, chest_acc_only=False):
    if feature_set != FEATURE_SET:
        raise ValueError(f'Unsupported feature set: {feature_set}; train fresh deployment models')
    return [f'{c}_{stat}' for stat in TIME_STATS for c in channels(devices, chest_acc_only)]


def extract_window(window, hz=50, feature_set=FEATURE_SET, devices=DEVICES, chest_acc_only=False):
    names = feature_names(feature_set, devices, chest_acc_only)
    w = np.asarray(window, dtype=np.float64)
    if w.ndim != 2 or w.shape[1] != len(channels(devices, chest_acc_only)) or len(w) < 8:
        raise ValueError('Invalid window dimensions')
    centered = w - w.mean(axis=0)
    q25, q75 = np.percentile(w, [25, 75], axis=0)
    ad = np.abs(np.diff(w, axis=0))
    by_stat = {'mean': w.mean(axis=0), 'std': np.sqrt(np.mean(centered ** 2, axis=0)),
               'min': w.min(axis=0), 'max': w.max(axis=0), 'iqr': q75 - q25,
               'maxad': ad.max(axis=0), 'minad': ad.min(axis=0)}
    values = np.concatenate([by_stat[s] for s in TIME_STATS]).astype(np.float32)
    if values.shape != (len(names),) or not np.isfinite(values).all():
        raise ValueError('Invalid feature vector')
    return values


def from_devices(readings, devices=DEVICES, chest_acc_only=False):
    n = len(readings[devices[0]])
    arrays, mags = [], []
    for d in devices:
        x = np.asarray(readings[d], dtype=np.float32)
        width = 3 if chest_acc_only and d == 'chest' else 6
        if x.shape != (n, width) or not np.isfinite(x).all():
            raise ValueError(f'Expected finite {d} N x {width} samples')
        arrays.append(x)
        for i in range(0, width, 3):
            mags.append(np.linalg.norm(x[:, i:i+3], axis=1))
    return np.column_stack([*arrays, *mags])
