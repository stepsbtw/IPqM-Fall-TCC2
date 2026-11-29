import argparse
from pathlib import Path
import numpy as np
import pandas as pd
KEYS = ['subject_id', 'activity', 'with_rifle', 'repetition']
FIELDS = KEYS + ['peak_s', 'start_s', 'end_s', 'context_start_s', 'context_end_s']
CHANNELS = [f'{p}_{s}{a}' for p in ('chest', 'left', 'right') for s in ('a', 'w') for a in 'xyz']

def normalize(df, path):
    missing = {'subject_id', 'activity', 'repetition', 'peak_s', 'start_s', 'end_s'} - set(df.columns)
    if missing:
        raise ValueError(f'{path}: missing columns {sorted(missing)}')
    df['subject_id'] = df['subject_id'].astype('string').str.strip()
    df['activity'] = df['activity'].astype('string').str.strip()
    df['repetition'] = df['repetition'].astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    suffix = df['activity'].str.endswith('R')
    if 'with_rifle' in df:
        flag = df['with_rifle'].astype('string').str.strip().str.lower()
        if not flag.isin({'true', 'false', '1', '0', 'yes', 'no'}).all():
            raise ValueError(f'{path}: invalid with_rifle values')
        rifle = flag.isin({'true', '1', 'yes'})
        if (suffix & ~rifle).any():
            raise ValueError(f'{path}: rifle metadata conflict')
    else:
        rifle = suffix
    df['with_rifle'] = rifle
    df['activity'] = df['activity'].str.removesuffix('R')
    if df.duplicated(KEYS).any():
        raise ValueError(f'{path}: duplicate recording identifiers')
    return df


def normalize_recordings(frame, path):
    columns = {'peak_s', 'start_s', 'end_s'}
    copy = frame.copy()
    for column in columns:
        if column not in copy:
            copy[column] = 0
    return normalize(copy, path).drop(columns=list(columns - set(frame.columns)))


def prepare_falls(df):
    missing = {'context_start_s', 'context_end_s'} - set(df.columns)
    if missing:
        raise ValueError(f'Falls missing columns: {sorted(missing)}')
    for i, row in df.iterrows():
        c0, c1, peak = (float(row['context_start_s']), float(row['context_end_s']), float(row['peak_s']))
        if not np.isfinite([c0, c1, peak]).all() or not c0 <= peak < c1:
            raise ValueError(f'Invalid fall context/peak: {tuple((row[k] for k in KEYS))}')
        a, b = (max(c0, peak - 0.5), min(c1, peak + 0.5))
        if a >= b:
            raise ValueError(f'Empty fall anchor: {tuple((row[k] for k in KEYS))}')
        df.loc[i, ['start_s', 'end_s']] = [round(a, 6), round(b, 6)]
    return df[FIELDS]

def prepare_transitions(df):
    for field in ('context_start_s', 'context_end_s'):
        if field not in df:
            df[field] = np.nan
    for i, row in df.iterrows():
        c0, c1 = (row['context_start_s'], row['context_end_s'])
        if pd.isna(c0) and pd.isna(c1):
            c0, c1 = (row['start_s'], row['end_s'])
        elif pd.isna(c0) or pd.isna(c1):
            raise ValueError(f'Incomplete transition context: {tuple((row[k] for k in KEYS))}')
        c0, c1, peak = (float(c0), float(c1), float(row['peak_s']))
        if not np.isfinite([c0, c1, peak]).all() or not c0 <= peak < c1:
            raise ValueError(f'Invalid transition context/peak: {tuple((row[k] for k in KEYS))}')
        a, b = (max(c0, peak - 0.5), min(c1, peak + 0.5))
        if a >= b:
            raise ValueError(f'Empty transition core: {tuple((row[k] for k in KEYS))}')
        df.loc[i, ['context_start_s', 'context_end_s']] = [c0, c1]
        df.loc[i, ['start_s', 'end_s']] = [round(a, 6), round(b, 6)]
    return df[FIELDS]

def atomic_save(path, df):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    df.to_csv(temp, index=False, float_format='%.6f')
    temp.replace(path)

class Reviewer:

    def __init__(self, args, falls, transitions):
        import matplotlib.pyplot as plt
        self.plt = plt
        self.args = args
        self.trials = normalize_recordings(pd.read_csv(args.trials), args.trials)
        self.falls, self.transitions = (falls, transitions)
        self.items = []
        for kind, df in [('fall', falls), ('transition', transitions)]:
            for i, row in df.iterrows():
                key = tuple((row[k] for k in KEYS))
                matching = self.trials[(self.trials[KEYS] == pd.Series(key, index=KEYS)).all(axis=1)]
                if matching.empty:
                    raise ValueError(f'Annotation missing from trials: {key}')
                self.items.append((kind, i, key, int(matching.start_index.min()), int(matching.end_index.max())))
        self.items.sort(key=lambda x: (x[2][1], x[2][0], int(x[2][2])))
        if args.activity:
            self.items = [x for x in self.items if x[2][1] == args.activity]
        if args.subject:
            self.items = [x for x in self.items if x[2][0] == args.subject]
        if not self.items:
            raise ValueError('No annotations match filters')
        self.pos, self.clicks, self.cached_subject = (0, [], None)
        self.fig, self.axes = plt.subplots(3, 2, figsize=(15, 9), sharex=True)
        self.fig.subplots_adjust(top=0.84, hspace=0.32, bottom=0.08)
        self.fig.canvas.mpl_connect('button_press_event', self.click)
        self.fig.canvas.mpl_connect('key_press_event', self.key)
        self.fig.canvas.mpl_connect('close_event', lambda _: self.save())
        self.draw()

    def current(self):
        kind, i, key, first, last = self.items[self.pos]
        frame = self.falls if kind == 'fall' else self.transitions
        return (kind, i, key, first, last, frame.loc[i])

    def save(self):
        self.falls = prepare_falls(self.falls)
        self.transitions = prepare_transitions(self.transitions)
        atomic_save(self.args.falls_annotations, self.falls)
        atomic_save(self.args.transitions_annotations, self.transitions)

    def draw(self):
        kind, i, key, first, last, row = self.current()
        if self.cached_subject != key[0]:
            self.cache = pd.read_parquet(self.args.parquet_dir / f'{key[0]}.parquet', columns=CHANNELS)
            self.cached_subject = key[0]
        data = self.cache.iloc[first:last].to_numpy(dtype=float)
        time = np.arange(len(data)) / self.args.hz
        peak = float(row.peak_s)
        c0, c1 = (float(row.context_start_s), float(row.context_end_s))
        regions = [(c0, c1, 'steelblue'), (float(row.start_s), float(row.end_s), 'darkorange')]
        for j, ax in enumerate(self.axes.flat):
            ax.clear()
            signal = data[:, 3 * j:3 * j + 3]
            for k, axis in enumerate('XYZ'):
                ax.plot(time, signal[:, k], lw=0.7, label=axis)
            ax.plot(time, np.linalg.norm(signal, axis=1), color='black', lw=1, label='Magnitude')
            for left, right, color in regions:
                ax.axvspan(left, right, color=color, alpha=0.18)
                ax.axvline(left, color=color, ls='--')
                ax.axvline(right, color=color, ls='--')
            ax.axvline(peak, color='red', ls=':')
            ax.set_title(f"{('CHEST', 'LEFT', 'RIGHT')[j // 2]} {('ACC', 'GYRO')[j % 2]}")
            ax.grid(alpha=0.2)
        self.axes[-1, 0].set_xlabel('Seconds')
        self.axes[-1, 1].set_xlabel('Seconds')
        self.axes[-1, 1].set_xlim(0, len(data) / self.args.hz)
        desc = f'context=[{row.context_start_s:.2f},{row.context_end_s:.2f})  core=[{row.start_s:.2f},{row.end_s:.2f})'
        action = 'CONTEXT'
        self.fig.suptitle(f'{self.pos + 1}/{len(self.items)}  {key}  peak={peak:.2f}  {desc}\nClick TWO timestamps to edit {action}. N/P navigate, S save, Q quit.', fontsize=11)
        self.fig.canvas.draw_idle()

    def click(self, event):
        if event.inaxes not in self.axes.flat or event.xdata is None or event.button != 1:
            return
        self.clicks.append(float(event.xdata))
        if len(self.clicks) < 2:
            return
        a, b = sorted(self.clicks)
        self.clicks.clear()
        kind, i, key, first, last, row = self.current()
        duration = (last - first) / self.args.hz
        a = max(0, round(a * self.args.hz) / self.args.hz)
        b = min(duration, round(b * self.args.hz) / self.args.hz)
        if a >= b:
            return
        frame = self.falls if kind == 'fall' else self.transitions
        if not a <= float(row.peak_s) < b:
            print('Context must contain peak')
            return
        frame.loc[i, ['context_start_s', 'context_end_s']] = [a, b]
        self.save()
        self.draw()

    def key(self, event):
        key = (event.key or '').lower()
        if key == 's':
            self.save()
        elif key == 'q':
            self.plt.close(self.fig)
        elif key in ('n', 'p'):
            self.save()
            self.clicks.clear()
            self.pos = max(0, min(len(self.items) - 1, self.pos + (-1 if key == 'p' else 1)))
            self.draw()

def main():
    parser = argparse.ArgumentParser(description='Review and save temporal annotations for falls and transitions')
    parser.add_argument('--trials', type=Path)
    parser.add_argument('--parquet-dir', type=Path)
    parser.add_argument('--falls-annotations', type=Path, required=True)
    parser.add_argument('--transitions-annotations', type=Path, required=True)
    parser.add_argument('--hz', type=int, default=50)
    parser.add_argument('--subject')
    parser.add_argument('--activity')
    parser.add_argument('--prepare-only', action='store_true', help='Save anchors in both CSVs without opening plots')
    args = parser.parse_args()
    if args.hz <= 0:
        parser.error('--hz must be positive')
    falls = prepare_falls(normalize(pd.read_csv(args.falls_annotations), args.falls_annotations))
    transitions = prepare_transitions(normalize(pd.read_csv(args.transitions_annotations), args.transitions_annotations))
    if args.prepare_only:
        atomic_save(args.falls_annotations, falls)
        atomic_save(args.transitions_annotations, transitions)
        print(f'Saved {len(falls)} falls and {len(transitions)} transitions; all transitions anchored: {len(transitions)}')
        return
    if args.trials is None or args.parquet_dir is None:
        parser.error('--trials and --parquet-dir are required for interactive review')
    reviewer = Reviewer(args, falls, transitions)
    reviewer.plt.show()
if __name__ == '__main__':
    main()
