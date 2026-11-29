import argparse
import csv
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
KEYS = ['subject_id', 'activity', 'with_rifle', 'repetition']
DEVICES = ('chest', 'left', 'right')
CHANNELS = [f'{device}_{sensor}{axis}' for device in DEVICES for sensor in ('a', 'w') for axis in 'xyz']

def subject_id(value):
    value = str(value).strip().removesuffix('.0')
    number = value.removeprefix('ID')
    return f'ID{int(number)}' if number.isdigit() else value

def base_activity(code):
    code = str(code).strip()
    return code[:-1] if code.endswith('R') else code

def read_metadata(path, key_column, required_columns, key_function):
    if path is None:
        return {}
    result = {}
    with Path(path).open(encoding='utf-8-sig', newline='') as file:
        reader = csv.reader(file)
        header = [field.strip() for field in next(reader)]
        missing = set(required_columns) - set(header)
        if missing:
            raise ValueError(f'{path}: missing columns {sorted(missing)}')
        for line_number, fields in enumerate(reader, start=2):
            if not fields or not any((value.strip() for value in fields)):
                continue
            while len(fields) > len(header) and (not fields[-1].strip()):
                fields.pop()
            if len(fields) != len(header):
                raise ValueError(f'{path}:{line_number}: expected {len(header)} columns, got {len(fields)}')
            item = dict(zip(header, (value.strip() for value in fields)))
            key = key_function(item[key_column])
            if key in result:
                raise ValueError(f'{path}: duplicate {key_column}={key}')
            result[key] = item
    return result

def participant_details(person):
    details = []
    if person.get('height'):
        details.append(f"Height: {float(person['height']):g} m")
    if person.get('weight'):
        details.append(f"Weight: {float(person['weight']):g} kg")
    if person.get('gender'):
        details.append(f"Gender: {person['gender']}")
    return ', '.join(details)

def plot_subject(subject, rows, parquet_dir, output, hz, dpi, activities, participants):
    frame = pd.read_parquet(parquet_dir / f'{subject}.parquet', columns=CHANNELS)
    values = frame.to_numpy(dtype=float)
    person = participants.get(subject, {})
    exported = 0
    for (activity, with_rifle, repetition), group in rows.groupby(['activity', 'with_rifle', 'repetition'], sort=False):
        group = group.sort_values('start_index').reset_index(drop=True)
        starts = group['start_index'].to_numpy(dtype=int)
        ends = group['end_index'].to_numpy(dtype=int)
        if not 0 <= starts[0] < ends[-1] <= len(values):
            raise ValueError(f'Invalid Parquet bounds: {subject} {activity} r{repetition}')
        if np.any(starts >= ends) or np.any(starts[1:] != ends[:-1]):
            raise ValueError(f'Gap or overlap: {subject} {activity} r{repetition}')
        first, last = (int(starts[0]), int(ends[-1]))
        data = values[first:last]
        times = np.arange(len(data)) / hz
        boundaries = (starts - first) / hz
        widths = (ends - starts) / hz
        labels = group['label'].astype(str).tolist()
        unique_labels = list(dict.fromkeys(labels))
        palette = plt.get_cmap('tab20')
        colors = {name: palette(i % 20) for i, name in enumerate(unique_labels)}
        fig, axes = plt.subplots(3, 2, figsize=(15, 9), sharex=True)
        fig.subplots_adjust(left=0.07, right=0.98, bottom=0.17, top=0.8, hspace=0.34, wspace=0.18)
        for panel, ax in enumerate(axes.flat):
            xyz = data[:, panel * 3:panel * 3 + 3]
            for axis_index, axis_name in enumerate('XYZ'):
                ax.plot(times, xyz[:, axis_index], lw=0.7, label=axis_name)
            ax.plot(times, np.linalg.norm(xyz, axis=1), color='black', lw=1, label='Magnitude')
            for left, width, label in zip(boundaries, widths, labels):
                ax.axvspan(left, left + width, color=colors[label], alpha=0.15, lw=0)
            for boundary in boundaries[1:]:
                ax.axvline(boundary, color='gray', ls='--', lw=0.7, alpha=0.7)
            sensor = 'Accelerometer' if panel % 2 == 0 else 'Gyroscope'
            ax.set_title(f'{DEVICES[panel // 2].upper()} — {sensor}', fontsize=10)
            ax.grid(alpha=0.2)
            if panel == 0:
                ax.legend(loc='upper right', fontsize=7, ncol=4)
        for ax in axes[-1]:
            ax.set_xlabel('Seconds since trial start')
        axes[-1, -1].set_xlim(0, len(data) / hz)
        info = activities.get(base_activity(activity), {})
        activity_name = info.get('activity', '')
        title = f'{subject} | {activity}'
        if activity_name:
            title += f' — {activity_name}'
        title += f' | r{repetition}'
        if with_rifle:
            title += ' | With rifle'
        details = []
        repetitions = info.get('repetitions', '')
        duration = info.get('duration_s', '')
        if repetitions and duration:
            details.append(f'Protocol: {repetitions} × {duration} s')
        if person:
            details.append(participant_details(person))
        title_lines = [title]
        if details:
            title_lines.append('  |  '.join(filter(None, details)))
        if info.get('description'):
            title_lines.append(info['description'])
        fig.suptitle('\n'.join(title_lines), fontsize=10, y=0.98)
        fig.legend(handles=[Patch(facecolor=colors[name], alpha=0.5, label=name) for name in unique_labels], loc='lower center', bbox_to_anchor=(0.5, 0.025), ncol=min(3, len(unique_labels)), fontsize=8, frameon=False)
        destination = output / activity / f'{subject}_{activity}{"R" if with_rifle else ""}_r{repetition}.png'
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(destination, dpi=dpi)
        plt.close(fig)
        exported += 1
    return (subject, exported)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', required=True, type=Path)
    parser.add_argument('--parquet-dir', required=True, type=Path)
    parser.add_argument('--activity-description', type=Path)
    parser.add_argument('--participants-description', type=Path)
    parser.add_argument('--hz', type=float, default=50)
    parser.add_argument('--output', type=Path, default=Path('output/figures'))
    parser.add_argument('--dpi', type=int, default=100)
    parser.add_argument('--jobs', type=int, default=1)
    args = parser.parse_args()
    if args.hz <= 0 or args.dpi <= 0 or args.jobs < 1:
        parser.error('--hz, --dpi and --jobs must be positive')
    trials = pd.read_csv(args.trials)
    required = set(KEYS + ['start_index', 'end_index', 'label'])
    if (missing := (required - set(trials.columns))):
        parser.error(f'Missing columns: {sorted(missing)}')
    trials['subject_id'] = trials['subject_id'].map(subject_id)
    trials['activity'] = trials['activity'].astype(str).str.strip()
    flag = trials['with_rifle'].astype('string').str.strip().str.lower()
    if not flag.isin({'true', 'false', '1', '0', 'yes', 'no'}).all():
        parser.error('Invalid with_rifle column')
    trials['with_rifle'] = flag.isin({'true', '1', 'yes'})
    trials['repetition'] = trials['repetition'].astype(str).str.strip().str.replace('\\.0$', '', regex=True)
    if trials[['start_index', 'end_index']].isna().any().any():
        parser.error('Missing sample indices')
    activities = read_metadata(args.activity_description, 'code', ['code', 'activity', 'repetitions', 'duration_s', 'description'], lambda value: value.strip())
    participants = read_metadata(args.participants_description, 'subject_id', ['subject_id', 'height', 'weight', 'gender'], subject_id)
    tasks = list(trials.groupby('subject_id', sort=True))
    total = 0
    if args.jobs == 1:
        for subject, rows in tasks:
            _, count = plot_subject(subject, rows, args.parquet_dir, args.output, args.hz, args.dpi, activities, participants)
            total += count
            print(f'{subject}: {count} figures', flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.jobs) as executor:
            futures = [executor.submit(plot_subject, subject, rows, args.parquet_dir, args.output, args.hz, args.dpi, activities, participants) for subject, rows in tasks]
            for future in as_completed(futures):
                subject, count = future.result()
                total += count
                print(f'{subject}: {count} figures', flush=True)
    print(f'Exported {total} figures to {args.output}')
if __name__ == '__main__':
    main()
