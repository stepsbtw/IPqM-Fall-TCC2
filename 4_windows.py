import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

GROUPS = {'upright-stationary': ('standing', 'sitting', 'kneeling-shooting'), 'walking': ('walking', 'walking-uphill', 'walking-downhill', 'walking-shooting', 'walking-quick-shooting', 'walking-upstairs', 'walking-downstairs'), 'running': ('running', 'running-uphill', 'running-downhill'), 'down-stationary': ('supine', 'prone', 'prone-shooting', 'leftside', 'rightside'), 'down-moving': ('crawling',), 'fall': ('frontal-fall', 'back-fall', 'right-fall', 'left-fall'), 'non-fall-event': ('prone-down', 'kneel-down', 'sit-down', 'stand-up'), 'jumping': ('jumping',)}
PRIMARY = {old: new for new, labels in GROUPS.items() for old in labels}
SHOOTING = {'walking-shooting', 'walking-quick-shooting', 'kneeling-shooting', 'prone-shooting'}
UPRIGHT = {'upright-stationary', 'walking', 'running'}
DOWN = {'down-stationary', 'down-moving'}
MOVING = {'walking', 'running', 'down-moving'}
TRANSITIONS = {'frontal-fall', 'back-fall', 'right-fall', 'left-fall', 'prone-down', 'kneel-down', 'sit-down', 'stand-up'}
PRIORITIES = {'activity': ['fall', 'jumping', 'non-fall-event', 'down-moving', 'running', 'walking', 'down-stationary', 'upright-stationary'], 'shooting': ['shooting', 'non-shooting', 'unknown'], 'posture': ['down', 'upright', 'unknown'], 'movement': ['moving', 'stationary', 'unknown'], 'fall': ['fall', 'non-fall'], 'transition': ['transition', 'non-transition']}
KEYS = ('subject_id', 'activity', 'with_rifle', 'repetition')
COLUMNS = ['subject_id', 'activity', 'with_rifle', 'repetition', 'start_index', 'end_index', 'label_fractions', 'transition_label', 'fall_label', 'posture_label', 'movement_label', 'shooting_label', 'upright_moving_label', 'flat_label', 'new_flat_label']

LABEL_MAP = {'standing': ('upright-stationary-non-shooting-standing', 'upright-stationary-non-shooting'), 'walking-downhill': ('walking-non-shooting-downhill', 'walking-non-shooting'), 'running-uphill': ('running-non-shooting-uphill', 'running-non-shooting'), 'running-downhill': ('running-non-shooting-downhill', 'running-non-shooting'), 'running': ('running-non-shooting', 'running-non-shooting'), 'jumping': ('jumping-non-shooting', 'jumping-non-shooting'), 'walking-upstairs': ('walking-non-shooting-upstairs', 'walking-non-shooting'), 'walking-downstairs': ('walking-non-shooting-downstairs', 'walking-non-shooting'), 'sit-down': ('transition-sit-down', 'transition'), 'sitting': ('upright-stationary-non-shooting-sitting', 'upright-stationary-non-shooting'), 'stand-up': ('transition-stand-up', 'transition'), 'walking-uphill': ('walking-non-shooting-uphill', 'walking-non-shooting'), 'frontal-fall': ('fall-frontal', 'fall'), 'supine': ('down-stationary-non-shooting-supine', 'down-stationary-non-shooting'), 'prone': ('down-stationary-non-shooting-prone', 'down-stationary-non-shooting'), 'back-fall': ('fall-back', 'fall'), 'right-fall': ('fall-right', 'fall'), 'rightside': ('down-stationary-non-shooting-right-side', 'down-stationary-non-shooting'), 'kneel-down': ('transition-kneel-down', 'transition'), 'kneeling-shooting': ('upright-stationary-shooting-kneeling', 'upright-stationary-shooting'), 'prone-down': ('transition-prone-down', 'transition'), 'prone-shooting': ('down-stationary-shooting-prone', 'down-stationary-shooting'), 'crawling': ('down-moving-non-shooting-crawling', 'down-moving-non-shooting'), 'walking': ('walking-non-shooting', 'walking-non-shooting'), 'walking-shooting': ('walking-shooting', 'walking-shooting'), 'walking-quick-shooting': ('walking-shooting-quick', 'walking-shooting'), 'left-fall': ('fall-left', 'fall'), 'leftside': ('down-stationary-non-shooting-left-side', 'down-stationary-non-shooting')}

def detailed_winner(counts):
    # Resolve ties consistently with event priority; retain detailed class.
    priority = {'fall': 0, 'non-fall-event': 1}
    return min(counts, key=lambda label: (-counts[label], priority.get(PRIMARY[label], 2), label))



def rifle_flag(value):
    text = str(value).strip().lower()
    if text in ('true', '1', 'yes'):
        return True
    if text in ('false', '0', 'no'):
        return False
    raise ValueError(f'Invalid with_rifle: {value!r}')


def attributes(label, activity):
    primary = PRIMARY[label]
    shooting = 'shooting' if label in SHOOTING else 'unknown' if activity.startswith(('MO3', 'MO4', 'MO5', 'MO6', 'MO7', 'MO8')) and label in ('kneel-down', 'prone-down') else 'non-shooting'
    posture = 'upright' if primary in UPRIGHT or label == 'jumping' else 'down' if primary in DOWN else 'unknown'
    movement = 'unknown' if label in TRANSITIONS else 'moving' if primary in MOVING or label == 'jumping' else 'stationary'
    return {'activity': primary, 'shooting': shooting, 'posture': posture, 'movement': movement, 'fall': 'fall' if primary == 'fall' else 'non-fall', 'transition': 'transition' if primary == 'non-fall-event' else 'non-transition'}


def winner(counts, dimension):
    best = max(counts.values())
    ties = {label for label, count in counts.items() if count == best}
    for label in PRIORITIES[dimension]:
        if label in ties:
            return label
    raise ValueError(f'Unrecognized labels in {dimension}: {ties}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--trials', type=Path, required=True)
    p.add_argument('--output', type=Path, default=Path('windows_2_1.csv'))
    p.add_argument('--hz', type=int, default=50)
    p.add_argument('--window', type=float, default=2.0)
    p.add_argument('--step', type=float, default=1.0)
    args = p.parse_args()
    if args.hz <= 0 or args.window <= 0 or args.step <= 0:
        p.error('hz, window and step must be positive')
    size, stride = round(args.hz * args.window), round(args.hz * args.step)
    if size < 1 or stride < 1 or abs(size / args.hz - args.window) > 1e-9 or abs(stride / args.hz - args.step) > 1e-9:
        p.error('Window and step must be integer sample counts')
    trials = defaultdict(list)
    with args.trials.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if set((*KEYS, 'start_index', 'end_index', 'label')) - set(reader.fieldnames or []):
            p.error('Input must contain recording identity, indices and label')
        for line, row in enumerate(reader, 2):
            label = row['label'].strip()
            if label not in PRIMARY:
                raise ValueError(f'Line {line}: unmapped label {label!r}')
            start, end = int(row['start_index']), int(row['end_index'])
            if start < 0 or end <= start:
                raise ValueError(f'Line {line}: invalid segment [{start}, {end})')
            key = (row['subject_id'].strip(), row['activity'].strip(), rifle_flag(row['with_rifle']), int(row['repetition']))
            trials[key].append((start, end, label))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    written = 0
    with args.output.open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=COLUMNS)
        writer.writeheader()
        for (subject, activity, with_rifle, repetition), segments in sorted(trials.items()):
            trial = f'{subject}/{activity}/{with_rifle}/{repetition}'
            segments.sort()
            if any(left[1] != right[0] for left, right in zip(segments, segments[1:])):
                raise ValueError(f'{trial}: gaps or overlaps')
            cursor = 0
            for start in range(segments[0][0], segments[-1][1] - size + 1, stride):
                end = start + size
                while segments[cursor][1] <= start:
                    cursor += 1
                votes = {dimension: defaultdict(int) for dimension in PRIORITIES}
                detailed = Counter()
                covered = 0
                j = cursor
                while j < len(segments) and segments[j][0] < end:
                    seg_start, seg_end, label = segments[j]
                    overlap = min(end, seg_end) - max(start, seg_start)
                    if overlap > 0:
                        for dimension, value in attributes(label, activity).items():
                            votes[dimension][value] += overlap
                        detailed[label] += overlap
                        covered += overlap
                    j += 1
                if covered != size:
                    raise ValueError(f'{trial}: incomplete window [{start}, {end})')
                result = {dimension: winner(votes[dimension], dimension) for dimension in PRIORITIES}
                chosen = detailed_winner(detailed)
                flat, new_flat = LABEL_MAP[chosen]
                upright_moving = PRIMARY[chosen] if PRIMARY[chosen] in ('walking', 'running', 'jumping') else 'unknown'
                counts[flat] += 1
                writer.writerow({
                    'subject_id': subject, 'activity': activity, 'with_rifle': with_rifle,
                    'repetition': repetition, 'start_index': start, 'end_index': end,
                    'label_fractions': json.dumps({k: round(v / size, 6) for k, v in sorted(detailed.items())}, separators=(',', ':')),
                    'transition_label': result['transition'], 'fall_label': result['fall'],
                    'posture_label': result['posture'], 'movement_label': result['movement'],
                    'shooting_label': result['shooting'], 'upright_moving_label': upright_moving,
                    'flat_label': flat, 'new_flat_label': new_flat,
                })
                written += 1
    print(f'{written:,} windows from {len(trials):,} recordings -> {args.output}')
    print('Flat classes:', dict(sorted(counts.items())))


if __name__ == '__main__':
    main()
