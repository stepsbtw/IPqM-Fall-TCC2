import argparse
from pathlib import Path
import pandas as pd

KEYS = ['subject_id', 'activity', 'with_rifle', 'repetition']


def load(path):
    df = pd.read_csv(path)
    required = {'subject_id', 'activity', 'repetition'}
    if missing := required - set(df.columns):
        raise ValueError(f'{path}: missing keys {sorted(missing)}')
    df['subject_id'] = df['subject_id'].astype('string').str.strip()
    df['activity'] = df['activity'].astype('string').str.strip()
    df['repetition'] = df['repetition'].astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    suffix = df['activity'].str.endswith('R')
    if 'with_rifle' in df.columns:
        flag = df['with_rifle'].astype('string').str.strip().str.lower()
        if not flag.isin({'true', 'false', '1', '0', 'yes', 'no'}).all():
            raise ValueError(f'{path}: invalid with_rifle')
        rifle = flag.isin({'true', '1', 'yes'})
        if (suffix & ~rifle).any():
            raise ValueError(f'{path}: rifle suffix contradicts with_rifle')
    else:
        rifle = suffix
    df['activity'] = df['activity'].str.removesuffix('R')
    df['with_rifle'] = rifle
    return df


def annotations(path, fields):
    df = load(path)
    missing = set(fields) - set(df.columns)
    if missing or df.duplicated(KEYS).any():
        raise ValueError(f'{path}: missing columns {sorted(missing)} or duplicate keys')
    return df.set_index(KEYS).to_dict('index')


DESCRIPTIONS = {
    'ADL1': 'standing', 
    'ADL2': 'walking', 
    'ADL3': 'running', 
    'ADL4': 'jumping',
    'ADL5': 'walking-upstairs', 
    'ADL6': 'walking-downstairs',
    'ADL7': 'standing_sit-down_sitting', 
    'ADL8': 'sitting_stand-up_standing',
    'ADL9': 'walking-uphill', 
    'ADL10': 'walking-downhill',
    'ADL11': 'running-uphill', 
    'ADL12': 'running-downhill',
    'MO1': 'walking-shooting', 
    'MO2': 'walking-quick-shooting',
    'MO3': 'standing_kneel-down_kneeling-shooting',
    'MO4': 'walking_kneel-down_kneeling-shooting',
    'MO5': 'running_kneel-down_kneeling-shooting',
    'MO6': 'standing_prone-down_prone-shooting',
    'MO7': 'walking_prone-down_prone-shooting',
    'MO8': 'running_prone-down_prone-shooting', 
    'MO9': 'crawling',
    'FALL1': 'standing_frontal-fall_supine',
    'FALL2': 'standing_frontal-fall_prone',
    'FALL3': 'standing_back-fall_supine',
    'FALL4': 'standing_right-fall_rightside',
    'FALL5': 'standing_left-fall_leftside',
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trials', required=True, type=Path)
    parser.add_argument('--falls-annotations', required=True, type=Path)
    parser.add_argument('--transitions-annotations', required=True, type=Path)
    parser.add_argument('--hz', type=int, default=50)
    parser.add_argument('--output', type=Path, default=Path('trials_split.csv'))
    args = parser.parse_args()
    if args.hz <= 0:
        parser.error('--hz must be positive')
    if args.output.resolve() in {args.trials.resolve(), args.falls_annotations.resolve(), args.transitions_annotations.resolve()}:
        parser.error('Output must not overwrite an input file')
    trials = load(args.trials)
    if missing := {'start_index', 'end_index', 'label'} - set(trials.columns):
        parser.error(f'Missing trial columns: {sorted(missing)}')
    fields = ['peak_s', 'start_s', 'end_s', 'context_start_s', 'context_end_s']
    falls = annotations(args.falls_annotations, fields)
    transitions = annotations(args.transitions_annotations, fields)
    if falls.keys() & transitions.keys():
        raise ValueError('Fall and transition annotation keys overlap')
    groups = []
    for key, group in trials.groupby(KEYS, sort=False):
        group = group.sort_values('start_index')
        starts = group.start_index.astype(int).to_numpy()
        ends = group.end_index.astype(int).to_numpy()
        if (starts >= ends).any() or (starts[1:] != ends[:-1]).any():
            raise ValueError(f'Non-contiguous or invalid source trial: {key}')
        groups.append((key, int(starts[0]), int(ends[-1])))
    source_keys = {key for key, _, _ in groups}
    if extra := (set(falls) | set(transitions)) - source_keys:
        raise ValueError(f'Annotations not found in trials: {list(extra)[:5]}')
    output_rows = []
    counts = {'falls': 0, 'transitions': 0, 'whole': 0}
    for key, first, last in groups:
        subject, activity, with_rifle, repetition = key
        description = DESCRIPTIONS.get(activity.removesuffix('R'))
        if activity == 'ADL13':
            continue
        if description is None:
            raise ValueError(f'Unknown activity: {key}')
        stages = description.split('_')

        def index(seconds):
            value = first + round(float(seconds) * args.hz)
            if not first <= value <= last:
                raise ValueError(f'{key}: timestamp outside trial')
            return value

        def add(a, b, labels):
            if a >= b:
                return
            output_rows.append({
                'subject_id': subject, 'activity': activity, 'with_rifle': bool(with_rifle), 'repetition': int(repetition),
                'start_index': a, 'end_index': b,
                'label': labels[0] if len(labels) == 1 else labels[1],
            })

        if key in falls or key in transitions:
            if len(stages) != 3:
                raise ValueError(f'{key}: expected a three-stage description')
            ann = falls[key] if key in falls else transitions[key]
            c0, c1 = index(ann['context_start_s']), index(ann['context_end_s'])
            i0, i1 = index(ann['start_s']), index(ann['end_s'])
            peak = index(ann['peak_s'])
            if not first <= c0 <= i0 <= peak < i1 <= c1 <= last:
                raise ValueError(f'{key}: invalid saved core/context/peak')
            add(first, c0, [stages[0]])
            add(c0, i0, [stages[1]])
            add(i0, i1, [stages[1]])
            add(i1, c1, [stages[1]])
            add(c1, last, [stages[2]])
            counts['falls' if key in falls else 'transitions'] += 1
        else:
            if len(stages) != 1:
                raise ValueError(f'{key}: transition/fall annotation is missing')
            add(first, last, [description])
            counts['whole'] += 1
    result = pd.DataFrame(output_rows, columns=[*KEYS, 'start_index', 'end_index', 'label'])
    bounds = {key: (first, last) for key, first, last in groups}
    for key, group in result.groupby(KEYS, sort=False):
        group = group.sort_values('start_index')
        source = bounds[(key[0], key[1], bool(key[2]), str(key[3]))]
        if (group.start_index.iloc[0] != source[0] or group.end_index.iloc[-1] != source[1]
                or not (group.start_index.iloc[1:].to_numpy() == group.end_index.iloc[:-1].to_numpy()).all()):
            raise ValueError(f'Output gap or overlap: {key}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f'{len(groups) - sum(key[1] == "ADL13" for key, _, _ in groups)} retained recordings -> {len(result)} segments; {counts}; {args.output}')


if __name__ == '__main__':
    main()
