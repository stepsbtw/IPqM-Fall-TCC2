from __future__ import annotations
import sys
BASE_TASKS = ('transition', 'fall', 'posture', 'movement', 'shooting',
              'upright_moving', 'flat', 'new_flat')
BEHAVIOR_TASKS = ('posture', 'movement', 'shooting', 'posture_movement',
                  'posture_shooting', 'movement_shooting', 'posture_movement_shooting')
FALL_BEHAVIOR_TASKS = tuple('fall_' + task for task in BEHAVIOR_TASKS)
REFINED_TASKS = ('posture_movement_upright_moving', 'posture_movement_shooting_upright_moving', 'fall_posture_movement_upright_moving')
DIRECT_TASKS = (*REFINED_TASKS, *BASE_TASKS, *BEHAVIOR_TASKS[3:], *FALL_BEHAVIOR_TASKS, 'fall_transition',
                *(task + '_fall_transition_jumping' for task in BEHAVIOR_TASKS))


def build_combined_labels(frame):
    """Build targets in memory, without modifying the source CSV."""
    from itertools import combinations

    # Accept both current bare names and historical *_label columns.
    for task in BASE_TASKS:
        old = task + '_label'
        if task not in frame and old in frame:
            frame[task] = frame[old]
        if task in frame:
            frame[task] = (frame[task].astype('string').fillna('unknown')
                           .str.strip().replace('', 'unknown'))

    def put(name, labels):
        for column in (name, name + '_label'):
            if column in frame:
                existing = frame[column].astype('string').fillna('unknown').str.strip().replace('', 'unknown')
                if not existing.eq(labels).all():
                    raise ValueError(f'{column}: existing labels disagree with generated {name}')
        frame[name] = labels

    behavior = [t for t in ('posture', 'movement', 'shooting') if t in frame]
    behavioral_tasks = list(behavior)
    for size in (2, 3):
        for parts in combinations(behavior, size):
            name = '_'.join(parts)
            labels = frame[parts[0]].copy()
            for part in parts[1:]:
                labels = labels.str.cat(frame[part], sep='-')
            labels = labels.mask(frame[list(parts)].eq('unknown').any(axis=1), 'unknown')
            put(name, labels)
            behavioral_tasks.append(name)

    if {'fall', 'transition'}.issubset(frame.columns):
        fall, transition = frame['fall'], frame['transition']
        if not fall.isin(['fall', 'non-fall', 'unknown']).all() or not transition.isin(['transition', 'non-transition', 'unknown']).all():
            raise ValueError('Invalid binary fall/transition labels')
        if (fall.eq('fall') & transition.eq('transition')).any():
            raise ValueError('Falls and intentional transitions must be separate labels')
        ordinary = fall.eq('non-fall') & transition.eq('non-transition')
        intentional = fall.eq('non-fall') & transition.eq('transition')
        labels = fall.copy().where(fall.eq('fall'), 'unknown')
        labels = labels.mask(intentional, 'transition').mask(ordinary, 'non-fall-non-transition')
        put('fall_transition', labels)
        # Direct fall + behavior targets: all annotated intentional transitions
        # form the non-fall-event class, even if their behavior is known.
        # Ordinary unknown behaviors remain unknown; falls take priority.
        for task in behavioral_tasks:
            combined = labels.mask(ordinary, frame[task]).mask(intentional, 'non-fall-event')
            put('fall_' + task, combined)
        if 'upright_moving' in frame:
            if not frame['upright_moving'].isin(['walking', 'running', 'jumping', 'unknown']).all():
                raise ValueError('Invalid upright-moving labels')
            jumping = frame['upright_moving'].eq('jumping')
            if (jumping & ~ordinary).any():
                raise ValueError('Jumping must be separate from falls and transitions')
            for task in behavioral_tasks:
                combined = labels.mask(ordinary, frame[task]).mask(jumping, 'jumping')
                put(task + '_fall_transition_jumping', combined)
    # Refine only upright-moving; preserve all other classes and unknowns.
    if 'upright_moving' in frame:
        detail = frame['upright_moving']
        for base in ('posture_movement', 'posture_movement_shooting', 'fall_posture_movement'):
            if base not in frame:
                continue
            original = frame[base]
            mask = original.eq('upright-moving') | original.str.startswith('upright-moving-')
            refined = original.copy()
            refined.loc[mask] = detail.loc[mask] + original.loc[mask].str.slice(len('upright-moving'))
            refined = refined.mask(mask & detail.eq('unknown'), 'unknown')
            put(base + '_upright_moving', refined)
    return frame


# Permanent prediction-vector order, preserving the original experiments.
CLASS_ORDER = {'fall': ('fall', 'non-fall'),
 'fall_movement': ('fall', 'moving', 'non-fall-event', 'stationary'),
 'fall_movement_shooting': ('fall',
                            'moving-non-shooting',
                            'moving-shooting',
                            'non-fall-event',
                            'stationary-non-shooting',
                            'stationary-shooting'),
 'fall_posture': ('down', 'fall', 'non-fall-event', 'upright'),
 'fall_posture_movement': ('down-moving',
                           'down-stationary',
                           'fall',
                           'non-fall-event',
                           'upright-moving',
                           'upright-stationary'),
 'fall_posture_movement_shooting': ('down-moving-non-shooting',
                                    'down-stationary-non-shooting',
                                    'down-stationary-shooting',
                                    'fall',
                                    'non-fall-event',
                                    'upright-moving-non-shooting',
                                    'upright-moving-shooting',
                                    'upright-stationary-non-shooting',
                                    'upright-stationary-shooting'),
 'fall_posture_movement_upright_moving': ('down-moving',
                                          'down-stationary',
                                          'fall',
                                          'jumping',
                                          'non-fall-event',
                                          'running',
                                          'upright-stationary',
                                          'walking'),
 'fall_posture_shooting': ('down-non-shooting',
                           'down-shooting',
                           'fall',
                           'non-fall-event',
                           'upright-non-shooting',
                           'upright-shooting'),
 'fall_shooting': ('fall', 'non-fall-event', 'non-shooting', 'shooting'),
 'fall_transition': ('fall', 'non-fall-non-transition', 'transition'),
 'flat': ('crawling',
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
 'movement': ('moving', 'stationary'),
 'movement_fall_transition_jumping': ('fall', 'jumping', 'moving', 'stationary', 'transition'),
 'movement_shooting': ('moving-non-shooting',
                       'moving-shooting',
                       'stationary-non-shooting',
                       'stationary-shooting'),
 'movement_shooting_fall_transition_jumping': ('fall',
                                               'jumping',
                                               'moving-non-shooting',
                                               'moving-shooting',
                                               'stationary-non-shooting',
                                               'stationary-shooting',
                                               'transition'),
 'new_flat': ('down-moving',
              'down-stationary-non-shooting',
              'down-stationary-shooting',
              'fall',
              'jumping',
              'running',
              'transition',
              'upright-stationary-non-shooting',
              'upright-stationary-shooting',
              'walking-non-shooting',
              'walking-shooting'),
 'posture': ('down', 'upright'),
 'posture_fall_transition_jumping': ('down', 'fall', 'jumping', 'transition', 'upright'),
 'posture_movement': ('down-moving', 'down-stationary', 'upright-moving', 'upright-stationary'),
 'posture_movement_fall_transition_jumping': ('down-moving',
                                              'down-stationary',
                                              'fall',
                                              'jumping',
                                              'transition',
                                              'upright-moving',
                                              'upright-stationary'),
 'posture_movement_shooting': ('down-moving-non-shooting',
                               'down-stationary-non-shooting',
                               'down-stationary-shooting',
                               'upright-moving-non-shooting',
                               'upright-moving-shooting',
                               'upright-stationary-non-shooting',
                               'upright-stationary-shooting'),
 'posture_movement_shooting_fall_transition_jumping': ('down-moving-non-shooting',
                                                       'down-stationary-non-shooting',
                                                       'down-stationary-shooting',
                                                       'fall',
                                                       'jumping',
                                                       'transition',
                                                       'upright-moving-non-shooting',
                                                       'upright-moving-shooting',
                                                       'upright-stationary-non-shooting',
                                                       'upright-stationary-shooting'),
 'posture_movement_shooting_upright_moving': ('down-moving-non-shooting',
                                              'down-stationary-non-shooting',
                                              'down-stationary-shooting',
                                              'jumping-non-shooting',
                                              'running-non-shooting',
                                              'upright-stationary-non-shooting',
                                              'upright-stationary-shooting',
                                              'walking-non-shooting',
                                              'walking-shooting'),
 'posture_movement_upright_moving': ('down-moving',
                                     'down-stationary',
                                     'jumping',
                                     'running',
                                     'upright-stationary',
                                     'walking'),
 'posture_shooting': ('down-non-shooting',
                      'down-shooting',
                      'upright-non-shooting',
                      'upright-shooting'),
 'posture_shooting_fall_transition_jumping': ('down-non-shooting',
                                              'down-shooting',
                                              'fall',
                                              'jumping',
                                              'transition',
                                              'upright-non-shooting',
                                              'upright-shooting'),
 'shooting': ('non-shooting', 'shooting'),
 'shooting_fall_transition_jumping': ('fall', 'jumping', 'non-shooting', 'shooting', 'transition'),
 'transition': ('non-transition', 'transition'),
 'upright_moving': ('jumping', 'running', 'walking')}

def read_task_definitions(path):
    """Discover individual and generated targets; ignore window metadata."""
    import pandas as pd
    frame = build_combined_labels(pd.read_csv(path, dtype=str, keep_default_na=False))
    definitions = {}
    for task in DIRECT_TASKS:
        column = task if task in frame else task + '_label'
        if column not in frame:
            continue
        labels = frame[column].astype('string').fillna('unknown').str.strip()
        observed = set(labels) - {'', 'unknown'}
        classes = list(CLASS_ORDER[task])
        if observed != set(classes):
            raise ValueError(f'{task}: labels differ from fixed class order: missing={set(classes)-observed}, unexpected={observed-set(classes)}')
        if len(classes) < 2:
            raise ValueError(f'{column}: expected at least two known classes')
        definitions[task] = (column, classes)
    if not definitions:
        raise ValueError(f'{path}: no target columns')
    return dict(sorted(definitions.items()))


RESULT_KEYS = ('test_id', 'activity', 'with_rifle', 'repetition', 'start_index', 'end_index')
RESULT_CONFIG = ('devices', 'sensors', 'magnitude')
LGBM_VAL_FIELDS = ('test_id', 'task', 'iteration', *RESULT_CONFIG, 'train_loss', 'val1_id', 'val1_loss', 'val2_id', 'val2_loss')
LGBM_SELECTED_FIELDS = ('test_id', 'task', *RESULT_CONFIG, 'selected_iteration', 'val_loss')

def _select_names(value, allowed, name):
    value = value.strip().lower()
    if value in ('all', 'both'):
        return list(allowed)
    selected = [part.strip() for part in value.split(',') if part.strip()]
    if not selected or len(selected) != len(set(selected)) or set(selected) - set(allowed):
        raise ValueError(f'{name}: choose unique values from {list(allowed)}')
    return selected

def _sensor_layout(value, devices):
    """Uniform sensor selection, or explicit per-device selection."""
    modalities = ('acc', 'gyro')
    devices = tuple(d for d in ('chest', 'left', 'right') if d in devices)
    if ':' not in value and ';' not in value:
        selected = _select_names(value, modalities, '--sensors')
        return {d: tuple(s for s in modalities if s in selected) for d in devices}
    layout = {}
    for entry in value.strip().lower().split(';'):
        device, sep, selection = entry.partition(':')
        device = device.strip()
        if not sep or device not in devices or device in layout:
            raise ValueError('--sensors: use one device:acc,gyro entry per selected device, separated by semicolons')
        selected = _select_names(selection, modalities, '--sensors')
        layout[device] = tuple(s for s in modalities if s in selected)
    if set(layout) != set(devices):
        raise ValueError('--sensors: explicit layout must cover exactly the selected devices')
    return {d: layout[d] for d in devices}


def _sensor_layout_key(layout):
    choices = list(layout.values())
    if all(v == choices[0] for v in choices):
        return ','.join(choices[0])
    return ';'.join(f'{d}:{",".join(v)}' for d, v in layout.items())


def _add_ablation_arguments(parser):
    parser.add_argument('--ablate-devices', action='store_true', help='Run all 7 nonempty device subsets')
    parser.add_argument('--ablate-sensors', action='store_true', help='Run acc+gyro, acc only, and gyro only')
    parser.add_argument('--ablate-magnitude', action='store_true', help='Run XYZ+mag, XYZ only, and mag only')


def _ablation_configs(args, parser):
    from argparse import Namespace
    from itertools import product
    explicit_layout = ':' in args.sensors or ';' in args.sensors
    if explicit_layout and (args.ablate_devices or args.ablate_sensors):
        parser.error('Explicit per-device --sensors cannot be combined with --ablate-devices or --ablate-sensors; run layouts individually')
    _sensor_layout(args.sensors, _select_names(args.devices, ('chest', 'left', 'right'), '--devices'))
    if args.ablate_devices and set(_select_names(args.devices, ('chest', 'left', 'right'), '--devices')) != {'chest', 'left', 'right'}:
        parser.error('--ablate-devices cannot be combined with a restricted --devices selection')
    if args.ablate_sensors and set(_select_names(args.sensors, ('acc', 'gyro'), '--sensors')) != {'acc', 'gyro'}:
        parser.error('--ablate-sensors cannot be combined with a restricted --sensors selection')
    if args.ablate_magnitude and (args.no_magnitudes or args.magnitudes_only):
        parser.error('--ablate-magnitude cannot be combined with --no-magnitudes or --magnitudes-only')
    devices = ('all', 'chest', 'left', 'right', 'chest,left', 'chest,right', 'left,right') if args.ablate_devices else (args.devices,)
    sensors = ('all', 'acc', 'gyro') if args.ablate_sensors else (args.sensors,)
    magnitude = ((False, False), (True, False), (False, True)) if args.ablate_magnitude else ((args.no_magnitudes, args.magnitudes_only),)
    return [Namespace(**dict(vars(args), devices=d, sensors=s, no_magnitudes=m[0], magnitudes_only=m[1]))
            for d, s, m in product(devices, sensors, magnitude)]


def _run_ablations(args, parser, run):
    try:
        configs = _ablation_configs(args, parser)
    except ValueError as error:
        parser.error(str(error))
    for i, config in enumerate(configs, 1):
        print(f'\nConfiguration {i}/{len(configs)}: {_result_configuration(config)}', flush=True)
        run(config)


def _subject_sort(subject):
    subject = str(subject)
    if subject.startswith('ID') and subject[2:].isdigit():
        return (0, int(subject[2:]), subject)
    return (1, subject)

def _load_windows(path, tasks, role, definitions):
    import numpy as np
    import pandas as pd
    frame = build_combined_labels(pd.read_csv(path).reset_index(drop=True))
    identifiers = ('subject_id', 'activity', 'with_rifle', 'repetition', 'start_index', 'end_index')
    required = set(identifiers) | {definitions[task][0] for task in tasks}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f'{role} windows ({path}): missing columns {sorted(missing)}')
    if frame[list(identifiers)].isna().any().any():
        raise ValueError(f'{role} windows: missing identifiers')
    frame['subject_id'] = frame.subject_id.astype(str)
    flags = frame['with_rifle'].astype('string').str.strip().str.lower()
    if not flags.isin({'true', 'false', '1', '0', 'yes', 'no'}).all():
        raise ValueError(f'{role} windows: invalid with_rifle values')
    frame['with_rifle'] = flags.isin({'true', '1', 'yes'})
    frame['activity'] = frame['activity'].astype('string').str.strip()
    frame['repetition'] = frame['repetition'].astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    for column in ('start_index', 'end_index'):
        values = pd.to_numeric(frame[column], errors='coerce')
        if not np.isfinite(values).all() or not (values % 1 == 0).all():
            raise ValueError(f'{role} windows: invalid {column}')
        frame[column] = values.astype('int64')
    if not (frame.end_index > frame.start_index).all():
        raise ValueError(f'{role} windows: invalid start/end indices')
    if frame.duplicated(list(identifiers)).any():
        raise ValueError(f'{role} windows: duplicate windows')
    reserved = {'fold', 'task', 'true_label', 'pred_label', 'correct', 'window_seconds'}
    if reserved & set(frame.columns):
        raise ValueError(f'{role} windows: reserved columns {sorted(reserved & set(frame.columns))}')
    if (frame.end_index - frame.start_index).nunique() != 1:
        raise ValueError(f'{role} windows: expected a single window length')
    for task in tasks:
        column, classes = definitions[task]
        labels = frame[column].astype('string').fillna('unknown').str.strip().replace('', 'unknown')
        unexpected = set(labels) - set(classes) - {'unknown'}
        if unexpected:
            raise ValueError(f'{role}/{column}: classes absent from training CSV: {sorted(unexpected)}')
        frame[column] = labels
    return frame

def _prepare_windows(args, tasks, definitions):
    train = _load_windows(args.windows, tasks, 'TRAIN', definitions)
    test_path = args.test_windows or args.windows
    test = train if args.windows.resolve() == test_path.resolve() else _load_windows(test_path, tasks, 'TEST', definitions)
    train_size = int((train.end_index - train.start_index).iloc[0])
    test_size = int((test.end_index - test.start_index).iloc[0])
    if train_size != test_size:
        raise ValueError('Training and testing window sizes must match; only stride may change')
    for task in tasks:
        column, classes = definitions[task]
        print(f'{task}: classes = {classes}; unknown={int(train[column].eq("unknown").sum())}', flush=True)
    if args.test_windows is not None:
        step = round(args.hz)
        if abs(step / args.hz - 1) > 1e-09:
            raise ValueError('A 1-second stride must be an integer number of samples')
        diffs = test.sort_values(['subject_id', 'activity', 'with_rifle', 'repetition', 'start_index']).groupby(['subject_id', 'activity', 'with_rifle', 'repetition'], sort=False)['start_index'].diff().dropna()
        if not diffs.empty and (not (diffs == step).all()):
            raise ValueError(f'--test-windows requires a 1-second stride ({step} samples)')
    subjects = sorted(set(train.subject_id), key=_subject_sort)
    if len(subjects) != 15 or set(subjects) != set(test.subject_id):
        raise ValueError('Expected the same 15 participants in training and testing CSVs')
    _check_result_columns(args)
    return (train, test, subjects)

def _check_result_columns(args):
    import pandas as pd
    for folder in ('test', 'validation'):
        for result in (args.output / folder).glob('*.csv'):
            if result.stat().st_size and 'feature' in pd.read_csv(result, nrows=0).columns:
                raise ValueError(f'{result}: legacy feature column; use a new --output directory')


def _loso_folds(subjects, val_subjects=0):
    folds = {}
    for i, held_out in enumerate(subjects):
        validation = [subjects[(i + j) % len(subjects)] for j in range(1, val_subjects + 1)]
        training = [subject for subject in subjects if subject != held_out and subject not in validation]
        folds[held_out] = {'train': training, 'validation': validation, 'test': [held_out]}
    return folds

def _prediction_frame(windows, indices, task, classes, probabilities):
    import numpy as np
    columns = ['subject_id', 'activity', 'with_rifle', 'repetition', 'start_index', 'end_index']
    result = windows.iloc[indices][columns].rename(columns={'subject_id': 'test_id'}).copy()
    result.insert(0, 'task', task)
    probabilities = np.asarray(probabilities)
    if probabilities.shape != (len(result), len(classes)):
        raise ValueError(f'{task}: probability dimensions do not match class definitions')
    for i, name in enumerate(classes):
        result[f'prob_{name}'] = probabilities[:, i]
    return result

def _result_configuration(args, cnn=False):

    layout = _sensor_layout(args.sensors, _select_names(args.devices, ('chest', 'left', 'right'), '--devices'))
    devices = ','.join(layout)
    sensors = _sensor_layout_key(layout)
    magnitude = 'only_mag' if args.magnitudes_only else 'no_mag' if args.no_magnitudes else 'mag'
    return dict(zip(RESULT_CONFIG, (devices, sensors, magnitude)))

def _checkpoint_dir(args, task):
    cfg = _result_configuration(args, cnn=True)
    key = '__'.join(cfg[k].replace(',', '-').replace(':', '_').replace(';', '__') for k in RESULT_CONFIG)
    return args.output / 'models' / 'cnn1conv' / key / task


def _read_prediction_results(path):
    """Read consolidated predictions and remove globally empty legacy task columns."""
    import pandas as pd
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    keys = set(RESULT_KEYS + RESULT_CONFIG)
    if not keys.issubset(frame.columns):
        raise ValueError(f'Existing file {path} has a different schema; use a separate --output directory.')
    unused = [c for c in frame.columns if c not in keys and frame[c].str.strip().eq('').all()]
    if unused:
        frame = frame.drop(columns=unused)
        tmp = path.with_name('.' + path.name + '.tmp')
        frame.to_csv(tmp, index=False)
        tmp.replace(path)
    return frame


def _pending_folds(args, windows, folds, tasks, *, cnn=False):
    """Resume only complete fold/task outputs for the exact saved configuration."""
    import json
    import numpy as np
    import pandas as pd
    pending = {(sid, task) for sid in folds for task in tasks}
    if args.overwrite:
        return pending
    model = 'cnn1conv' if cnn else {'linearsvc': 'svc', 'lightgbm': 'lgbm'}.get(args.model, args.model)
    config = _result_configuration(args, cnn=cnn)

    def load(path):
        if not path.exists() or not path.stat().st_size:
            return pd.DataFrame()
        d = _read_prediction_results(path) if path.parent.name == 'test' else pd.read_csv(path, dtype=str, keep_default_na=False)
        for key, value in config.items():
            d = d.loc[d[key].eq(value)]
        return d

    if args.val_subjects:
        if cnn:
            raise ValueError('CNN validation uses _pending_cnn_inner')
        history = load(args.output / 'validation' / f'{model}_val.csv')
        selected = load(args.output / 'validation' / f'{model}_selected.csv')
        if not history.empty and not selected.empty:
            for (sid, task), g in history.groupby(['test_id', 'task']):
                if (sid, task) not in pending:
                    continue
                steps = pd.to_numeric(g['iteration'], errors='coerce')
                valid = len(g) == args.lgbm_n_estimators and set(steps) == set(range(1, args.lgbm_n_estimators + 1))
                valid &= np.isfinite(g[['train_loss', 'val1_loss', 'val2_loss']].apply(pd.to_numeric, errors='coerce').to_numpy()).all()
                valid &= all(g[f'val{i+1}_id'].eq(v).all() for i, v in enumerate(folds[sid]['validation']))
                q = selected.loc[selected.test_id.eq(sid) & selected.task.eq(task)]
                if valid and len(q) == 1:
                    chosen = pd.to_numeric(q['selected_iteration'], errors='coerce').iloc[0]
                    loss = pd.to_numeric(q.val_loss, errors='coerce').iloc[0]
                    if chosen in set(steps) and np.isfinite(loss):
                        pending.discard((sid, task))
    else:
        existing = load(args.output / 'test' / f'{model}.csv')
        if not existing.empty:
            keys = list(RESULT_KEYS)
            if existing.duplicated(keys).any():
                raise ValueError('Duplicate saved prediction keys for this configuration')
            reference = windows.rename(columns={'subject_id': 'test_id'})[keys].astype(str)
            saved = existing.set_index(keys)
            def valid_vector(value, n):
                try:
                    v = np.asarray(json.loads(value), dtype=float)
                    return v.shape == (n,) and np.isfinite(v).all()
                except (ValueError, TypeError):
                    return False
            for sid, g in reference.groupby('test_id'):
                index = pd.MultiIndex.from_frame(g[keys])
                aligned = saved.reindex(index)
                for task in tasks:
                    if task not in aligned or not aligned[task].map(lambda v: valid_vector(v, len(args.task_definitions[task][1]))).all():
                        continue
                    if cnn and args.save_models and not (_checkpoint_dir(args, task) / f'{sid}.pt').is_file():
                        continue
                    pending.discard((sid, task))
    print(f'Resume: {len(folds)*len(tasks)-len(pending)} complete, {len(pending)} fold/task jobs remaining', flush=True)
    return pending


def _save_wide_predictions(args, predictions, *, cnn=False, window_order=None, resume=False):
    import json
    import pandas as pd
    import numpy as np
    model = 'cnn1conv' if cnn else {'linearsvc': 'svc', 'lightgbm': 'lgbm'}.get(args.model, args.model)
    path = args.output / 'test' / f'{model}.csv'
    config = _result_configuration(args, cnn=cnn)
    if predictions.empty:
        raise ValueError('No predictions to save')
    required = set(RESULT_KEYS) | {'task'}
    if not required.issubset(predictions.columns):
        raise ValueError(f'Missing fields in predictions: {sorted(required - set(predictions.columns))}')
    result_tasks = tuple(dict.fromkeys(predictions['task']))
    ordered = list(RESULT_KEYS + RESULT_CONFIG + result_tasks)
    data = predictions.copy()
    for key in RESULT_KEYS:
        data[key] = data[key].astype(str)
    for col, value in config.items():
        data[col] = value
    class_order = {task: tuple(spec[1]) for task, spec in args.task_definitions.items()}
    encoded = []
    for task, group in data.groupby('task', sort=False):
        if task not in class_order:
            raise ValueError(f'Task {task!r} missing from class order')
        classes = class_order[task]
        missing = [f'prob_{c}' for c in classes if f'prob_{c}' not in group]
        if missing:
            raise ValueError(f'Task {task}: missing probability columns {missing}')
        arr = group[[f'prob_{c}' for c in classes]].to_numpy(dtype=float)
        if not np.isfinite(arr).all():
            raise ValueError(f'Task {task}: invalid probability/score')
        partial = group[list(RESULT_KEYS) + list(RESULT_CONFIG)].copy()
        for t in result_tasks:
            partial[t] = ''
        partial[task] = [json.dumps([float(v) for v in row], separators=(',', ':')) for row in arr]
        encoded.append(partial)
    incoming = pd.concat(encoded, ignore_index=True)
    key_cols = list(RESULT_KEYS) + list(RESULT_CONFIG)
    incoming[list(result_tasks)] = incoming[list(result_tasks)].mask(incoming[list(result_tasks)].eq(''))
    incoming = incoming.groupby(key_cols, sort=False, dropna=False)[list(result_tasks)].first().fillna('').reset_index()
    if window_order is not None:
        source = window_order.rename(columns={'subject_id': 'test_id'})[list(RESULT_KEYS)].astype(str).copy()
        if source.duplicated(list(RESULT_KEYS)).any():
            raise ValueError('The six identifiers are not unique in test windows')
        source['__source_order'] = range(len(source))
        incoming = incoming.merge(source, on=list(RESULT_KEYS), how='left', validate='many_to_one', sort=False)
        if incoming['__source_order'].isna().any():
            raise ValueError('A prediction window could not be found in original test CSV')
        incoming = incoming.sort_values('__source_order', kind='stable').drop(columns=['__source_order'])
    if path.exists() and path.stat().st_size > 0:
        existing = _read_prediction_results(path)
        existing_tasks = [c for c in existing.columns if c not in RESULT_KEYS + RESULT_CONFIG]
        result_tasks = tuple(dict.fromkeys([*existing_tasks, *result_tasks]))
        ordered = list(RESULT_KEYS + RESULT_CONFIG + result_tasks)
        existing = existing.reindex(columns=ordered, fill_value='')
        incoming = incoming.reindex(columns=ordered, fill_value='')
        if existing.duplicated(key_cols).any():
            raise ValueError(f'Existing file {path} has duplicate window/configuration keys')
        old_index = existing.set_index(key_cols)
        new_index = incoming.set_index(key_cols)
        for task in data.task.unique():
            overlapping = old_index.index.intersection(new_index.index[new_index[task].ne('')])
            occupied = old_index.loc[overlapping, task] != '' if len(overlapping) else []
            if len(overlapping) and occupied.any() and (not args.overwrite) and not resume:
                raise ValueError(f'{path}: already has {task} for this configuration. Use --overwrite to replace.')
            old_index.loc[overlapping, task] = new_index.loc[overlapping, task]
        extra = new_index.loc[~new_index.index.isin(old_index.index)]
        result = pd.concat([old_index, extra]).reset_index()[ordered]
    else:
        result = incoming[ordered]
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name('.' + path.name + '.tmp')
    result.to_csv(tmp, index=False)
    tmp.replace(path)
    print(f'Saved {len(result):,} consolidated prediction rows -> {path}')

def _replace_scoped_rows(path, incoming, keys):
    import pandas as pd
    path.parent.mkdir(parents=True, exist_ok=True)
    if incoming.empty:
        return
    if incoming.duplicated(list(keys)).any():
        raise ValueError(f'Duplicate rows within new results for {path}')
    if path.exists() and path.stat().st_size > 0:
        existing = pd.read_csv(path, dtype=str, keep_default_na=False)
        if list(existing.columns) != list(incoming.columns):
            raise ValueError(f'{path}: existing columns do not match new schema')
        k = list(keys)
        if existing.duplicated(k).any():
            raise ValueError(f'{path}: duplicate existing keys')
        scope = [c for c in k if c not in ('epoch', 'iteration')]
        existing = existing.loc[~pd.MultiIndex.from_frame(existing[scope]).isin(pd.MultiIndex.from_frame(incoming[scope]))]
        incoming = pd.concat([existing, incoming], ignore_index=True)
    temp = path.with_name('.' + path.name + '.tmp')
    incoming.to_csv(temp, index=False)
    temp.replace(path)
    print(f'Saved {len(incoming):,} rows -> {path}')

def _save_lgbm_validation(args, history, subject_counts):
    import pandas as pd
    import numpy as np
    if not history:
        return
    cfg = _result_configuration(args)
    val_rows = []
    for row in history:
        pair = [(k[4:-5], float(v)) for k, v in row.items() if k.startswith('val_ID') and k.endswith('_loss') and pd.notna(v)]
        if len(pair) == 0:
            continue
        if len(pair) != 2:
            raise ValueError('The requested 2-subject validation schema requires --val-subjects 2')
        val_rows.append(dict(test_id=row['fold'], task=row['task'], iteration=row['iteration'], **cfg, train_loss=row['train_loss'], val1_id=pair[0][0], val1_loss=pair[0][1], val2_id=pair[1][0], val2_loss=pair[1][1]))
    if not val_rows:
        return
    vals = pd.DataFrame(val_rows, columns=LGBM_VAL_FIELDS)
    base = args.output / 'validation'
    _replace_scoped_rows(base / 'lgbm_val.csv', vals, ('test_id', 'task', 'iteration', *RESULT_CONFIG))
    chosen = []
    for _, df in vals.groupby(['test_id', 'task', *RESULT_CONFIG], sort=False):
        first = df.iloc[0]
        n1 = subject_counts[str(first.test_id), str(first.task), str(first.val1_id)]
        n2 = subject_counts[str(first.test_id), str(first.task), str(first.val2_id)]
        if n1 <= 0 or n2 <= 0:
            raise ValueError('Validation subjects must have labeled windows')
        losses = (pd.to_numeric(df.val1_loss) * n1 + pd.to_numeric(df.val2_loss) * n2) / (n1 + n2)
        i = losses.idxmin()
        row = df.loc[i]
        chosen.append(dict(test_id=row.test_id, task=row.task, **{key: row[key] for key in RESULT_CONFIG}, selected_iteration=int(row.iteration), val_loss=float(losses.loc[i])))
    sel = pd.DataFrame(chosen, columns=LGBM_SELECTED_FIELDS)
    _replace_scoped_rows(base / 'lgbm_selected.csv', sel, ('test_id', 'task', *RESULT_CONFIG))
    print('Selected boosting iterations by window-weighted validation loss.')

CNN_HISTORY_FIELDS = ('test_id', 'val_id', 'task', 'epoch', *RESULT_CONFIG,
                      'learning_rate', 'weight_decay', 'batch_size', 'seed', 'weighted',
                      'inner_protocol', 'validation_epochs', 'cache_on_device',
                      'train_loss', 'train_f1', 'train_fall_f1',
                      'val_loss', 'val_f1', 'val_fall_f1', 'val_n_windows')


def _nested_loso_folds(subjects):
    """Each outer test participant has 14 inner single-subject validation folds."""
    return {(outer, inner): {'train': [s for s in subjects if s not in (outer, inner)],
                             'validation': [inner], 'test': [outer]}
            for outer in subjects for inner in subjects if outer != inner}


def _paired_loso_folds(subjects):
    """One fit per unordered excluded pair; two directional validation curves."""
    from itertools import combinations
    return {(a, b): {'train': [s for s in subjects if s not in (a, b)],
                     'validation': [a, b], 'test': []}
            for a, b in combinations(subjects, 2)}


def _cnn_training_config(args):
    return dict(learning_rate=args.learning_rate if args.learning_rate is not None else 0.001,
                weight_decay=args.weight_decay if args.weight_decay is not None else 0.0,
                batch_size=args.batch_size, seed=args.seed, weighted=int(args.weighted),
                inner_protocol=2, validation_epochs=args.epochs, cache_on_device=int(args.cache_on_device))


def _read_cnn_history(args):
    import pandas as pd
    path = args.output / 'validation' / 'cnn1conv_val.csv'
    if not path.exists() or not path.stat().st_size:
        return pd.DataFrame(columns=CNN_HISTORY_FIELDS)
    history = pd.read_csv(path, dtype=str, keep_default_na=False)
    if list(history.columns) != list(CNN_HISTORY_FIELDS):
        raise ValueError(f'{path}: incompatible history schema; use a new --output directory')
    for key, value in _result_configuration(args, cnn=True).items():
        history = history.loc[history[key].eq(value)]
    for key, value in _cnn_training_config(args).items():
        if not pd.to_numeric(history[key], errors='coerce').eq(value).all():
            raise ValueError(f'{path}: different CNN {key}; use a new --output directory')
    if history.duplicated(['test_id', 'val_id', 'task', 'epoch']).any():
        raise ValueError(f'{path}: duplicate inner validation records')
    return history


def _pending_cnn_inner(args, folds, tasks, *, history=None, honor_overwrite=True):
    import numpy as np
    import pandas as pd
    if history is None:
        history = _read_cnn_history(args)
    pending = {(outer, inner, task) for outer, inner in folds for task in tasks}
    if args.overwrite and honor_overwrite:
        return pending
    for key, g in history.groupby(['test_id', 'val_id', 'task']):
        if key not in pending:
            continue
        steps = pd.to_numeric(g.epoch, errors='coerce')
        counts = pd.to_numeric(g.val_n_windows, errors='coerce')
        valid = len(g) == args.epochs and set(steps) == set(range(1, args.epochs + 1))
        valid &= np.isfinite(g[['train_loss', 'train_f1', 'val_loss', 'val_f1']].apply(pd.to_numeric, errors='coerce').to_numpy()).all()
        valid &= counts.notna().all() and (counts > 0).all() and counts.nunique() == 1
        if valid:
            pending.discard(key)
    return pending


def _save_cnn_validation(args, history):
    import pandas as pd
    if not history or not args.val_subjects:
        return
    vals = pd.DataFrame(history).rename(columns={'fold': 'test_id', 'val1_id': 'val_id', 'val1_n_windows': 'val_n_windows'})
    for k, v in {**_result_configuration(args, cnn=True), **_cnn_training_config(args)}.items():
        vals[k] = v
    _replace_scoped_rows(args.output / 'validation' / 'cnn1conv_val.csv',
                         vals[list(CNN_HISTORY_FIELDS)],
                         ('test_id', 'val_id', 'task', 'epoch', *RESULT_CONFIG))


def _select_cnn_epochs(args, subjects, tasks):
    """Minimize the equal-subject mean loss across 14 inner models per outer fold."""
    import pandas as pd
    history = _read_cnn_history(args)
    folds = _nested_loso_folds(subjects)
    missing = _pending_cnn_inner(args, folds, tasks, history=history, honor_overwrite=False)
    if missing:
        raise ValueError(f'Incomplete nested CNN validation: {len(missing)} inner fold/task jobs remain. Run --val-subjects 1 first.')
    history = history.loc[history.task.isin(tasks) & history.test_id.isin(subjects) & history.val_id.isin(subjects) & history.test_id.ne(history.val_id)].copy()
    history['epoch'] = pd.to_numeric(history.epoch).astype(int)
    history['val_loss'] = pd.to_numeric(history.val_loss)
    curve = history.groupby(['test_id', 'task', *RESULT_CONFIG, 'epoch'], as_index=False).agg(val_loss=('val_loss', 'mean'), n_inner=('val_id', 'nunique'))
    if not curve.n_inner.eq(len(subjects) - 1).all():
        raise ValueError('Expected 14 inner validation losses per epoch')
    curve = curve.sort_values('epoch', kind='stable')
    idx = curve.groupby(['test_id', 'task', *RESULT_CONFIG], sort=False).val_loss.idxmin()
    chosen = curve.loc[idx, ['test_id', 'task', *RESULT_CONFIG, 'epoch', 'val_loss', 'n_inner']].rename(columns={'epoch': 'selected_epoch'})
    _replace_scoped_rows(args.output / 'validation' / 'cnn1conv_selected.csv', chosen,
                         ('test_id', 'task', *RESULT_CONFIG))
    print('Selected epochs by minimum mean loss across 14 inner LOSO models per outer fold.', flush=True)
    return {(row.test_id, row.task): int(row.selected_epoch) for row in chosen.itertuples(index=False)}


def _load_selected(args):
    import pandas as pd
    name = 'lgbm_selected.csv'
    path = args.output / 'validation' / name
    if not path.exists():
        raise FileNotFoundError(f'Missing selection file: {path}. Run validation first.')
    selected = pd.read_csv(path, dtype=str, keep_default_na=False)
    config = _result_configuration(args)
    column = 'selected_iteration'
    required = ['test_id', 'task', *RESULT_CONFIG, column]
    if any((c not in selected.columns for c in required)):
        raise ValueError(f'{path}: missing columns {sorted(set(required) - set(selected.columns))}')
    for key, value in config.items():
        selected = selected.loc[selected[key].eq(value)]
    if selected.empty:
        raise ValueError(f'{path}: no selections for configuration {config}')
    if selected.duplicated(['test_id', 'task']).any():
        raise ValueError(f'{path}: ambiguous selections for configuration {config}')
    plan = {}
    for row in selected.to_dict(orient='records'):
        duration = int(row[column])
        if duration < 1:
            raise ValueError(f"{path}: invalid {column} for {row['test_id']}/{row['task']}")
        plan[row['test_id'], row['task']] = duration
    return plan

def _selected_duration(plan, held_out, task):
    try:
        return plan[held_out, task]
    except KeyError as error:
        raise ValueError(f'Missing selection for test={held_out}, task={task}') from error

def _run_classical():
    from models import build_model
    import argparse
    import hashlib
    import inspect
    import json
    import os
    import tempfile
    from pathlib import Path
    import numpy as np
    import pandas as pd
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support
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

    def feature_code_signature():
        h = hashlib.sha256()
        for value in (inspect.getsource(extract_window), inspect.getsource(extract_subject), repr(RAW), repr(MAG), repr(TIME_STATS)):
            h.update(value.encode('utf-8'))
        return h.hexdigest()[:20]

    def parquet_identity(path):
        path = Path(path).resolve()
        info = path.stat()
        return {'path': str(path), 'size_bytes': info.st_size, 'mtime_ns': info.st_mtime_ns}

    def feature_cache_path(subject, args, code_signature):
        fingerprint = {'source': parquet_identity(args.parquet_dir / f'{subject}.parquet'), 'hz': args.hz, 'code_signature': code_signature}
        digest = hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode('utf-8')).hexdigest()[:20]
        return args.cache_dir / f'{subject}_{digest}.npz'

    def atomic_npz(path, indices, features):
        fd, tmp = tempfile.mkstemp(prefix=f'.{path.stem}_', suffix='.npz', dir=path.parent)
        try:
            with os.fdopen(fd, 'wb') as file:
                np.savez(file, indices=indices, features=features)
            os.replace(tmp, path)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)

    def extract_subject_cached(subject, rows, args, code_signature):
        requested = rows[['start_index', 'end_index']].to_numpy(dtype=np.int64)
        if args.no_cache:
            return extract_subject(subject, rows, args.parquet_dir)
        path = feature_cache_path(subject, args, code_signature)
        old_indices = np.empty((0, 2), dtype=np.int64)
        n_features = len(TIME_STATS) * len(CHANNELS)
        old_features = np.empty((0, n_features), dtype=np.float32)
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as data:
                    old_indices = data['indices']
                    old_features = data['features']
                if old_indices.ndim != 2 or old_indices.shape[1] != 2 or old_features.shape != (len(old_indices), n_features) or (not np.issubdtype(old_indices.dtype, np.integer)) or (not np.isfinite(old_features).all()):
                    raise ValueError('Invalid cache arrays')
            except (OSError, ValueError, KeyError, EOFError) as error:
                print(f'Cache invalid ({subject}): {error}; rebuilding', flush=True)
                old_indices = np.empty((0, 2), dtype=np.int64)
                old_features = np.empty((0, n_features), dtype=np.float32)
        lookup = {(int(start), int(end)): i for i, (start, end) in enumerate(old_indices)}
        unique_new = []
        pending = set()
        for start, end in requested:
            k = (int(start), int(end))
            if k not in lookup and k not in pending:
                unique_new.append(k)
                pending.add(k)
        if unique_new:
            new_indices = np.asarray(unique_new, dtype=np.int64).reshape(-1, 2)
            new_features = extract_subject(subject, pd.DataFrame(new_indices, columns=['start_index', 'end_index']), args.parquet_dir)
            combined_indices = np.vstack((old_indices, new_indices))
            combined_features = np.vstack((old_features, new_features))
            args.cache_dir.mkdir(parents=True, exist_ok=True)
            atomic_npz(path, combined_indices, combined_features)
            old_indices, old_features = (combined_indices, combined_features)
            for i, k in enumerate(unique_new, start=len(old_indices) - len(unique_new)):
                lookup[k] = i
        positions = np.fromiter((lookup[int(a), int(b)] for a, b in requested), dtype=np.int64, count=len(requested))
        reused = len(requested) - len(unique_new)
        print(f'  {subject}: cache reused {reused:,}/{len(requested):,}; newly extracted {len(unique_new):,}', flush=True)
        return old_features[positions]

    def get_features(windows, args, code_signature):
        X = np.empty((len(windows), len(TIME_STATS) * len(CHANNELS)), dtype=np.float32)
        for subject, rows in windows.groupby('subject_id', sort=False):
            X[rows.index.to_numpy()] = extract_subject_cached(subject, rows, args, code_signature)
        return X


    def observed_window_geometry(windows):
        durations = (windows.end_index - windows.start_index).value_counts()
        steps = pd.Series(dtype='int64')
        if {'subject_id', 'activity', 'with_rifle', 'repetition'}.issubset(windows.columns):
            step_series = windows.sort_values(['subject_id', 'activity', 'with_rifle', 'repetition', 'start_index']).groupby(['subject_id', 'activity', 'with_rifle', 'repetition'], sort=False)['start_index'].diff().dropna()
            steps = step_series[step_series > 0].value_counts()
        return {'window_lengths_samples_counts': {str(k): int(v) for k, v in durations.items()}, 'observed_most_common_step_samples': int(steps.index[0]) if len(steps) else None, 'note': 'Step is inferred from the CSV, not a fixed train/test policy.'}

    full_feature_cache = {}

    def shared_features(windows, args, signature, path):
        if not (args.ablate_devices or args.ablate_sensors or args.ablate_magnitude):
            return get_features(windows, args, signature)
        key = path.resolve()
        if key not in full_feature_cache:
            full_feature_cache[key] = get_features(windows, args, signature)
        else:
            print(f'Reusing full features in RAM: {path}', flush=True)
        return full_feature_cache[key]

    def main():
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('--windows', type=Path, required=True, help='TRAINING window CSV (the original single-CSV behavior is preserved).')
        parser.add_argument('--test-windows', type=Path, help='Optional TEST window CSV. Typically use the matching 1-second-stride CSV. If omitted, train and test use --windows as before.')
        parser.add_argument('--parquet-dir', type=Path, required=True)
        parser.add_argument('--output', type=Path, default=Path('results_current'), help='Shared results folder (rf.csv/knn.csv/svc.csv/lgbm.csv/cnn1conv.csv)')
        parser.add_argument('--cache-dir', type=Path, default=Path('dataset/feature_cache'), help='Persistent feature cache, keyed by extraction code')
        parser.add_argument('--no-cache', action='store_true')
        parser.add_argument('--overwrite', action='store_true', help='Replace existing task predictions for the same window and configuration')
        parser.add_argument('--devices', default='all')
        parser.add_argument('--sensors', default='all', help='all, acc, gyro, or per-device layout (e.g. chest:acc;left:all;right:all)')
        parser.add_argument('--tasks', default='all')
        magnitude_group = parser.add_mutually_exclusive_group()
        magnitude_group.add_argument('--no-magnitudes', action='store_true')
        magnitude_group.add_argument('--magnitudes-only', action='store_true')
        parser.add_argument('--model', choices=('rf', 'linearsvc', 'knn', 'lightgbm'), default='rf')
        parser.add_argument('--svm-c', type=float, default=None)
        parser.add_argument('--svm-max-iter', type=int, default=None)
        parser.add_argument('--knn-neighbors', type=int, default=None)
        parser.add_argument('--knn-weights', choices=('uniform', 'distance'), default=None)
        parser.add_argument('--knn-p', type=int, choices=(1, 2), default=None)
        parser.add_argument('--val-subjects', type=int, default=0, help='LightGBM validation: next two subjects; writes only loss histories')
        parser.add_argument('--retrain', action='store_true', help='LightGBM: refit 14 subjects using selected iterations')
        parser.add_argument('--lgbm-n-estimators', type=int, default=None)
        parser.add_argument('--lgbm-learning-rate', type=float, default=None)
        parser.add_argument('--lgbm-num-leaves', type=int, default=None)
        parser.add_argument('--lgbm-max-depth', type=int, default=None)
        parser.add_argument('--lgbm-min-child-samples', type=int, default=None)
        parser.add_argument('--lgbm-subsample', type=float, default=None)
        parser.add_argument('--lgbm-colsample-bytree', type=float, default=None)
        parser.add_argument('--lgbm-reg-lambda', type=float, default=None)
        parser.add_argument('--lgbm-subsample-freq', type=int, default=None)
        parser.add_argument('--lgbm-verbosity', type=int, default=None)
        parser.add_argument('--trees', type=int, default=None)
        parser.add_argument('--min-samples-leaf', type=int, default=None)
        parser.add_argument('--max-depth', type=int, default=None)
        parser.add_argument('--hz', type=float, default=50.0)
        parser.add_argument('--seed', type=int, default=42)
        parser.add_argument('--jobs', type=int, default=-1)
        _add_ablation_arguments(parser)
        _run_ablations(parser.parse_args(), parser, lambda args: run(args, parser))

    def run(args, parser):
        if args.hz <= 0:
            parser.error('hz must be positive')
        if not 0 <= args.val_subjects <= 13:
            parser.error('--val-subjects must be 0..13')
        if args.model != 'lightgbm' and args.val_subjects:
            parser.error('--val-subjects is only supported for LightGBM')
        if args.retrain and (args.model != 'lightgbm' or args.val_subjects):
            parser.error('--retrain requires --model lightgbm and --val-subjects 0')
        if args.model == 'lightgbm' and args.val_subjects not in (0, 2):
            parser.error('LightGBM validation requires exactly --val-subjects 2')
        # Resolve only values used by the training loop from the installed estimator.
        estimator = build_model(args)
        if args.model == 'lightgbm':
            args.lgbm_n_estimators = estimator.get_params()['n_estimators']
        if args.model == 'knn':
            args.knn_neighbors = estimator.steps[-1][1].get_params()['n_neighbors']
        print(f'Model parameters: {estimator.get_params(deep=False)}', flush=True)
        try:
            devices = _select_names(args.devices, DEVICES, '--devices')
            sensors = _sensor_layout(args.sensors, devices)
            task_definitions = read_task_definitions(args.windows)
            args.task_definitions = task_definitions
            tasks = _select_names(args.tasks, tuple(task_definitions), '--tasks')
        except ValueError as exc:
            parser.error(str(exc))
        spec = feature_spec()
        mask = [i for i, (_, d, s, g, mag) in enumerate(spec) if s in sensors.get(d, ()) and (mag if args.magnitudes_only else not mag if args.no_magnitudes else True)]
        if not mask:
            parser.error('No features selected')
        try:
            train_windows, test_windows, subject_ordered = _prepare_windows(args, tasks, task_definitions)
        except ValueError as error:
            parser.error(str(error))
        test_path = args.test_windows or args.windows
        print('Window inputs:')
        print(f"  TRAIN: {args.windows} | {len(train_windows):,} windows | {observed_window_geometry(train_windows)['observed_most_common_step_samples']} samples/step")
        print(f"  TEST:  {test_path} | {len(test_windows):,} windows | {observed_window_geometry(test_windows)['observed_most_common_step_samples']} samples/step")
        folds = _loso_folds(subject_ordered, args.val_subjects if args.model == 'lightgbm' else 0)
        print(f'Automatic LOSO: {len(folds)} folds ({len(subject_ordered) - 1} train + 1 test)')
        if args.model == 'lightgbm' and args.val_subjects:
            print(f'LightGBM monitoring: {14 - args.val_subjects} train + {args.val_subjects} validation + 1 test; no early stopping')
        pending = _pending_folds(args, test_windows, folds, tasks)
        if not pending:
            return
        signature = feature_code_signature()
        print(f'Selected {len(mask)} / {len(spec)} features; devices={devices}; sensors={sensors}; tasks={tasks}')
        print(f"Feature cache: {('DISABLED' if args.no_cache else args.cache_dir)}")
        X_train_full = shared_features(train_windows, args, signature, args.windows)
        X_train = np.ascontiguousarray(X_train_full[:, mask])
        del X_train_full
        if test_windows is train_windows:
            X_test = X_train
        else:
            X_test_full = shared_features(test_windows, args, signature, test_path)
            X_test = np.ascontiguousarray(X_test_full[:, mask])
            del X_test_full
        train_subject_ids = train_windows.subject_id.to_numpy(dtype=str)
        test_subject_ids = test_windows.subject_id.to_numpy(dtype=str)
        train_labels_by_task = {task: train_windows[task_definitions[task][0]].astype('string').fillna('unknown').to_numpy(dtype=str) for task in tasks}
        test_labels_by_task = {task: test_windows[task_definitions[task][0]].astype('string').fillna('unknown').to_numpy(dtype=str) for task in tasks}
        selected_plan = _load_selected(args) if args.retrain else None
        if selected_plan is not None:
            missing_selections = [(sid, t) for sid, t in sorted(pending) if (sid, t) not in selected_plan]
            if missing_selections:
                raise ValueError(f'Missing selected iterations: {missing_selections[:8]}')
        for task in tasks:
            if not any((sid, task) in pending for sid in folds):
                print(f'Skip {task}: all folds complete', flush=True)
                continue
            prediction_frames = []
            boosting_history = []
            validation_counts = {}
            for fold_id, fold in folds.items():
                if (fold_id, task) not in pending:
                    print(f'Skip {fold_id}/{task}: already complete', flush=True)
                    continue
                train_mask = np.isin(train_subject_ids, fold['train'])
                test_mask = test_subject_ids == fold['test'][0]
                val_subjects = fold.get('validation', [])
                label_column, classes = task_definitions[task]
                train_labels = train_labels_by_task[task]
                test_labels = test_labels_by_task[task]
                tr = np.flatnonzero(train_mask & np.isin(train_labels, classes))
                te = np.flatnonzero(test_mask)
                if len(tr) == 0 or len(te) == 0:
                    raise ValueError(f'{fold_id}/{task}: empty train/test set')
                if set(classes) - set(train_labels[tr]):
                    raise ValueError(f'{fold_id}/{task}: training fold lacks a class')
                model = build_model(args)
                if selected_plan is not None:
                    model.set_params(n_estimators=_selected_duration(selected_plan, fold_id, task))
                if args.model == 'knn' and len(tr) < args.knn_neighbors:
                    raise ValueError(f'{fold_id}/{task}: k={args.knn_neighbors} exceeds training size {len(tr)}')
                if args.model == 'lightgbm':
                    import lightgbm as lgb
                    class_to_id = {name: i for i, name in enumerate(classes)}
                    y_train = np.asarray([class_to_id[x] for x in train_labels[tr]], dtype=np.int64)
                    is_binary = len(classes) == 2
                    model.set_params(objective='binary' if is_binary else 'multiclass', metric='binary_logloss' if is_binary else 'multi_logloss')
                    if val_subjects:
                        eval_sets = [(X_train[tr], y_train)]
                        eval_names = ['train']
                        for val_subject in val_subjects:
                            idx = np.flatnonzero((train_subject_ids == val_subject) & np.isin(train_labels, classes))
                            if not len(idx):
                                raise ValueError(f'{fold_id}/{task}: empty validation set for {val_subject}')
                            validation_counts[fold_id, task, val_subject] = len(idx)
                            eval_sets.append((X_train[idx], np.asarray([class_to_id[x] for x in train_labels[idx]], dtype=np.int64)))
                            eval_names.append(f'val_{val_subject}')
                        eval_log = {}
                        model.fit(X_train[tr], y_train, eval_set=eval_sets, eval_names=eval_names, callbacks=[lgb.record_evaluation(eval_log)])
                        metric_name = 'binary_logloss' if is_binary else 'multi_logloss'
                        for iteration in range(1, model.n_estimators + 1):
                            hist = {'fold': fold_id, 'task': task, 'iteration': iteration, 'train_loss': float(eval_log['train'][metric_name][iteration - 1])}
                            for val_subject in val_subjects:
                                key = f'val_{val_subject}'
                                hist[f'{key}_loss'] = float(eval_log[key][metric_name][iteration - 1])
                            boosting_history.append(hist)
                        continue
                    model.fit(X_train[tr], y_train)
                    truth = test_labels[te]
                    pred_ids = np.asarray(model.predict(X_test[te]), dtype=int)
                    pred = np.asarray([classes[i] for i in pred_ids], dtype=str)
                    probs = model.predict_proba(X_test[te])
                    probability_classes = classes
                else:
                    model.fit(X_train[tr], train_labels[tr])
                    truth = test_labels[te]
                    pred = model.predict(X_test[te])
                    if args.model == 'linearsvc':
                        decision = np.asarray(model.decision_function(X_test[te]), dtype=np.float64)
                        if decision.ndim == 1:
                            scores = np.column_stack((-decision, decision))
                        else:
                            scores = decision
                        scores -= scores.max(axis=1, keepdims=True)
                        weights = np.exp(scores)
                        probs = weights / weights.sum(axis=1, keepdims=True)
                    else:
                        probs = model.predict_proba(X_test[te])
                    probability_classes = model.classes_
                predictions = _prediction_frame(test_windows, te, task, probability_classes, probs)
                prediction_frames.append(predictions)
                known = np.isin(truth, classes)
                precision, recall, f1, support = precision_recall_fscore_support(truth[known], pred[known], labels=classes, zero_division=0)
                present = support > 0
                macro_f1 = float(f1[present].mean()) if present.any() else float('nan')
                bal_acc = float(balanced_accuracy_score(truth[known], pred[known])) if known.any() else float('nan')
                print(f'{fold_id:>5} / {task:>17} | train={len(tr):5d} test={len(te):4d} | macro-F1={macro_f1:.4f} | balanced-acc={bal_acc:.4f}', flush=True)
            if boosting_history:
                _save_lgbm_validation(args, boosting_history, validation_counts)
            if prediction_frames:
                _save_wide_predictions(args, pd.concat(prediction_frames, ignore_index=True), window_order=test_windows, resume=True)
            print(f'Completed and saved task: {task}', flush=True)
    main()

def _run_cnn():
    from models import build_cnn_model
    import argparse
    import random
    import time
    from pathlib import Path
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import balanced_accuracy_score, precision_recall_fscore_support
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset
    DEVICES = ('chest', 'left', 'right')
    SENSORS = ('acc', 'gyro')
    RAW = [f'{dev}_{axis}' for dev in DEVICES for axis in ('ax', 'ay', 'az', 'wx', 'wy', 'wz')]
    MAG = [f'{dev}_{letter}_mag' for dev in DEVICES for letter in ('a', 'w')]
    ALL_CHANNELS = RAW + MAG

    def channel_spec():
        meta = []
        for device in DEVICES:
            for axis in ('ax', 'ay', 'az', 'wx', 'wy', 'wz'):
                meta.append((f'{device}_{axis}', device, 'acc' if axis[0] == 'a' else 'gyro', False))
        for device in DEVICES:
            for letter, sensor in (('a', 'acc'), ('w', 'gyro')):
                meta.append((f'{device}_{letter}_mag', device, sensor, True))
        assert [row[0] for row in meta] == ALL_CHANNELS
        return meta

    def observed_geometry(df):
        counts = (df.end_index - df.start_index).value_counts()
        gaps = df.sort_values(['subject_id', 'activity', 'with_rifle', 'repetition', 'start_index']).groupby(['subject_id', 'activity', 'with_rifle', 'repetition'])['start_index'].diff().dropna()
        gaps = gaps[gaps > 0]
        return {'window_lengths_samples_counts': {str(k): int(v) for k, v in counts.items()}, 'observed_most_common_step_samples': int(gaps.mode().iloc[0]) if len(gaps) else None, 'note': 'Step inferred from CSV, not a fixed policy.'}

    def load_signals(parquet_dir, subjects, selected_indices):
        source = {}
        for subject in subjects:
            path = parquet_dir / f'{subject}.parquet'
            data = pd.read_parquet(path, columns=RAW)[RAW].to_numpy(dtype=np.float32)
            if not np.isfinite(data).all():
                raise ValueError(f'{path}: non-finite sensor readings')
            mags = [np.linalg.norm(data[:, i + offset:i + offset + 3], axis=1) for i in (0, 6, 12) for offset in (0, 3)]
            combined = np.column_stack([data, *mags]).astype(np.float32, copy=False)
            source[subject] = np.ascontiguousarray(combined[:, selected_indices])
            print(f'  {subject}: {source[subject].shape[0]:,} samples', flush=True)
        return source

    def verify_bounds(df, signals):
        for subject, group in df.groupby('subject_id', sort=False):
            if subject not in signals:
                raise ValueError(f'Missing Parquet for {subject}')
            if (group.start_index < 0).any() or (group.end_index > len(signals[subject])).any():
                raise ValueError(f'{subject}: window references outside Parquet sample range')

    def training_normalization(windows, signals):
        d = next(iter(signals.values())).shape[1]
        sums = np.zeros(d, dtype=np.float64)
        squares = np.zeros(d, dtype=np.float64)
        count = 0
        for subject, group in windows.groupby('subject_id', sort=False):
            s = signals[subject].astype(np.float64, copy=False)
            cs = np.vstack((np.zeros((1, d)), np.cumsum(s, axis=0)))
            cs2 = np.vstack((np.zeros((1, d)), np.cumsum(s * s, axis=0)))
            begin = group.start_index.to_numpy(dtype=np.int64)
            end = group.end_index.to_numpy(dtype=np.int64)
            sums += (cs[end] - cs[begin]).sum(axis=0)
            squares += (cs2[end] - cs2[begin]).sum(axis=0)
            count += int((end - begin).sum())
        if count == 0:
            raise ValueError('No training samples for normalization')
        mu = sums / count
        std = np.sqrt(np.maximum(squares / count - mu ** 2, 0.0))
        std[std < 1e-06] = 1.0
        return (mu.astype(np.float32), std.astype(np.float32))

    def cache_raw_windows(windows, signals, description):
        length = int((windows.end_index - windows.start_index).iloc[0])
        channels = next(iter(signals.values())).shape[1]
        shape = (len(windows), channels, length)
        gib = np.prod(shape, dtype=np.int64) * 4 / 1024 ** 3
        print(f'Caching {description}: {len(windows):,} windows, {gib:.2f} GiB RAM', flush=True)
        raw = np.empty(shape, dtype=np.float32)
        for subject, indices in windows.groupby('subject_id', sort=False).indices.items():
            indices = np.asarray(indices, dtype=np.int64)
            starts = windows.start_index.to_numpy(dtype=np.int64)[indices]
            ends = windows.end_index.to_numpy(dtype=np.int64)[indices]
            if np.any(ends - starts != length):
                raise ValueError(f'{subject}: inconsistent window length')
            offsets = starts[:, None] + np.arange(length, dtype=np.int64)[None, :]
            raw[indices] = signals[subject][offsets].transpose(0, 2, 1)
        return raw

    def normalized_cached_dataset(raw, indices, labels, mu, std):
        x = np.ascontiguousarray(raw[indices], dtype=np.float32)
        x -= mu[None, :, None]
        x /= std[None, :, None]
        return TensorDataset(torch.from_numpy(x), torch.from_numpy(labels))


    def predict(model, loader, device):
        model.eval()
        truths, predictions, probabilities = ([], [], [])
        with torch.inference_mode():
            for x, y in loader:
                logits = model(x.to(device, non_blocking=True))
                prob = torch.softmax(logits, dim=1)
                truths.append(y.numpy())
                predictions.append(torch.argmax(prob, dim=1).cpu().numpy())
                probabilities.append(prob.cpu().numpy())
        return (np.concatenate(truths), np.concatenate(predictions), np.concatenate(probabilities))

    def predict_preloaded(model, x, y, batch_size):
        model.eval()
        probabilities = []
        with torch.inference_mode():
            for start in range(0, len(y), batch_size):
                logits = model(x[start:start + batch_size])
                probabilities.append(torch.softmax(logits, dim=1))
        prob = torch.cat(probabilities, dim=0).cpu().numpy()
        return (y.cpu().numpy(), prob.argmax(axis=1), prob)

    def evaluate_validation(model, criterion, device, batch_size, classes,
                            validation_ids, validation_subjects, loader=None, device_tensors=None):
        model.eval()
        truths, predictions, losses = [], [], []
        if device_tensors is not None:
            val_x, val_y = device_tensors
            batches = ((val_x[start:start + batch_size], val_y[start:start + batch_size]) for start in range(0, len(val_y), batch_size))
        else:
            batches = loader
        with torch.inference_mode():
            for x, y in batches:
                if device_tensors is None:
                    x = x.to(device, non_blocking=True)
                    y = y.to(device, non_blocking=True)
                logits = model(x)
                losses.append(nn.functional.cross_entropy(logits, y, weight=criterion.weight, reduction='none'))
                truths.append(y.detach())
                predictions.append(logits.argmax(dim=1))
        if not truths:
            raise ValueError('No labeled validation windows')
        truth = torch.cat(truths).cpu().numpy()
        pred = torch.cat(predictions).cpu().numpy()
        window_losses = torch.cat(losses).cpu().numpy().astype(np.float64)
        if len(validation_ids) != len(truth):
            raise ValueError('Validation subject IDs do not match evaluated windows')
        # PyTorch weighted CE uses the sum of target-class weights as denominator.
        weights = (np.ones(len(truth), dtype=np.float64) if criterion.weight is None
                   else criterion.weight.detach().cpu().numpy()[truth].astype(np.float64))
        pooled_loss = float(window_losses.sum() / weights.sum())
        f1, fall_f1 = epoch_f1(truth, pred, classes)
        by_subject = {}
        subject_losses = []
        for i, sid in enumerate(validation_subjects, 1):
            mask = validation_ids == sid
            n = int(mask.sum())
            loss = float(window_losses[mask].sum() / weights[mask].sum()) if n else float('nan')
            by_subject.update({f'val{i}_id': sid, f'val{i}_n_windows': n, f'val{i}_loss': loss})
            if n:
                subject_losses.append(loss)
        by_subject['val_subject_mean_loss'] = float(np.mean(subject_losses))
        return pooled_loss, f1, fall_f1, by_subject

    def synchronize_device(device):
        if device.type == 'xpu':
            torch.xpu.synchronize()
        elif device.type == 'cuda':
            torch.cuda.synchronize()
        elif device.type == 'mps':
            torch.mps.synchronize()

    def macro_f1(truth, pred, n_classes):
        _, _, f1, support = precision_recall_fscore_support(truth, pred, labels=np.arange(n_classes), zero_division=0)
        return float(f1[support > 0].mean()) if np.any(support > 0) else float('nan')

    def epoch_f1(truth, pred, classes):
        _, _, f1, support = precision_recall_fscore_support(
            truth, pred, labels=np.arange(len(classes)), zero_division=0)
        macro = float(f1[support > 0].mean()) if np.any(support > 0) else float('nan')
        fall = None
        if 'fall' in classes:
            i = classes.index('fall')
            fall = float(f1[i]) if support[i] > 0 else float('nan')
        return macro, fall

    def run(args):
        try:
            devices = _select_names(args.devices, DEVICES, '--devices')
            sensors = _sensor_layout(args.sensors, devices)
            task_definitions = read_task_definitions(args.windows)
            args.task_definitions = task_definitions
            tasks = _select_names(args.tasks, tuple(task_definitions), '--tasks')
        except ValueError as err:
            raise SystemExit(str(err)) from err
        if args.epochs < 1 or args.batch_size < 1 or args.hz <= 0:
            raise SystemExit('epochs, batch-size and hz must be positive')
        if args.val_subjects not in (0, 1):
            raise SystemExit('CNN uses nested LOSO (1 inner validation subject) or 0 for final fitting')
        if ((args.learning_rate is not None and args.learning_rate <= 0)
                or (args.weight_decay is not None and args.weight_decay < 0)
                or args.num_workers < 0 or args.cpu_threads < 0):
            raise SystemExit('Invalid learning rate, weight decay, or num workers')
        source_spec = channel_spec()
        mask = [i for i, (_, device, sensor, mag) in enumerate(source_spec) if sensor in sensors.get(device, ()) and (mag if args.magnitudes_only else not mag if args.no_magnitudes else True)]
        if not mask:
            raise ValueError('No channels selected')
        selected_names = [ALL_CHANNELS[i] for i in mask]
        train_windows, test_windows, subjects = _prepare_windows(args, tasks, task_definitions)
        train_len = int((train_windows.end_index - train_windows.start_index).iloc[0])
        if train_len < 6:
            raise ValueError('CNN-1Conv requires at least 6 samples per window')
        folds = _paired_loso_folds(subjects) if args.val_subjects else _loso_folds(subjects)
        selected_plan = None if args.val_subjects else _select_cnn_epochs(args, subjects, tasks)
        if args.val_subjects:
            directed_pending = _pending_cnn_inner(args, _nested_loso_folds(subjects), tasks)
            pending = {(a, b, task) for a, b in folds for task in tasks
                       if (a, b, task) in directed_pending or (b, a, task) in directed_pending}
            total = len(folds) * len(tasks)
            print(f'Resume: {total - len(pending)} complete, {len(pending)} paired inner fits remaining', flush=True)
        else:
            pending = _pending_folds(args, test_windows, folds, tasks, cnn=True)
        if not pending:
            if args.val_subjects:
                _select_cnn_epochs(args, subjects, tasks)
            return
        xpu_available = hasattr(torch, 'xpu') and torch.xpu.is_available()
        mps_available = hasattr(torch.backends, 'mps') and torch.backends.mps.is_available()
        if args.device == 'auto':
            device = torch.device('xpu' if xpu_available else 'cuda' if torch.cuda.is_available() else 'mps' if mps_available else 'cpu')
        else:
            device = torch.device(args.device)
            if device.type == 'xpu' and (not xpu_available):
                raise ValueError('Intel XPU unavailable. Install the XPU PyTorch build from https://download.pytorch.org/whl/xpu and update Intel graphics drivers.')
            if device.type == 'cuda' and (not torch.cuda.is_available()):
                raise ValueError('CUDA selected but unavailable')
            if device.type == 'mps' and (not mps_available):
                raise ValueError('MPS selected but unavailable')
        if args.cache_on_device and args.num_workers:
            raise ValueError('--cache-on-device requires --num-workers 0')
        if device.type == 'cpu' and args.cpu_threads:
            torch.set_num_threads(args.cpu_threads)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        random.seed(args.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed)
        if xpu_available:
            torch.xpu.manual_seed_all(args.seed)
        if hasattr(torch.backends, 'cudnn'):
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        print(f'CNN1CONV | {device} | {train_len} samples | {len(mask)} channels | tasks={tasks}')
        print(f"Train step={observed_geometry(train_windows)['observed_most_common_step_samples']}, test step={observed_geometry(test_windows)['observed_most_common_step_samples']} samples")
        print('Reading subject Parquets once:')
        signals = load_signals(args.parquet_dir, subjects, mask)
        verify_bounds(train_windows, signals)
        if test_windows is not train_windows:
            verify_bounds(test_windows, signals)
        raw_train = cache_raw_windows(train_windows, signals, 'training')
        raw_test = raw_train if test_windows is train_windows else cache_raw_windows(test_windows, signals, 'testing')
        train_labels = {task: train_windows[task_definitions[task][0]].astype('string').fillna('unknown').to_numpy(dtype=str) for task in tasks}
        test_labels = {task: test_windows[task_definitions[task][0]].astype('string').fillna('unknown').to_numpy(dtype=str) for task in tasks}
        train_ids = train_windows.subject_id.to_numpy(dtype=str)
        test_ids = test_windows.subject_id.to_numpy(dtype=str)
        for task in tasks:
            if not any(job[-1] == task for job in pending):
                print(f'Skip {task}: all folds complete', flush=True)
                continue
            prediction_frames = []
            history = []
            for fold_number, (fold_key, fold) in enumerate(folds.items()):
                held_out = None if args.val_subjects else fold['test'][0]
                validation_subjects = fold['validation']
                job = (*fold_key, task) if args.val_subjects else (held_out, task)
                if job not in pending:
                    continue
                fit_subjects = fold['train']
                if args.val_subjects:
                    print(f'\nPair {fold_key[0]} + {fold_key[1]}/{task}: 13 train, 2 independent validation curves', flush=True)
                else:
                    print(f'\nFold {held_out}/{task}: 14 train, 1 external test', flush=True)
                col, classes = task_definitions[task]
                class_to_id = {name: i for i, name in enumerate(classes)}
                labels_fit = train_labels[task]
                labels_test = test_labels[task]
                fit_idx = np.flatnonzero(np.isin(train_ids, fit_subjects) & np.isin(labels_fit, classes))
                val_idx = np.flatnonzero(np.isin(train_ids, validation_subjects) & np.isin(labels_fit, classes))
                test_idx = np.flatnonzero(test_ids == held_out) if not args.val_subjects else np.empty(0, dtype=np.int64)
                if args.val_subjects and any(not np.any(train_ids[val_idx] == sid) for sid in validation_subjects):
                    raise ValueError(f'{fold_key}/{task}: no labeled windows for one of the excluded participants')
                if not len(fit_idx) or (not args.val_subjects and not len(test_idx)):
                    raise ValueError(f'{fold_key}/{task}: no labeled training or test windows')
                if set(classes) - set(labels_fit[fit_idx]):
                    missing = set(classes) - set(labels_fit[fit_idx])
                    raise ValueError(f'{held_out}/{task}: training subjects lack {missing}')
                y_fit = np.array([class_to_id[x] for x in labels_fit[fit_idx]], dtype=np.int64)
                y_val = np.array([class_to_id[x] for x in labels_fit[val_idx]], dtype=np.int64)
                y_test = np.array([class_to_id.get(x, -1) for x in labels_test[test_idx]], dtype=np.int64) if not args.val_subjects else None
                mu, std = training_normalization(train_windows.iloc[fit_idx], signals)
                fit_ds = normalized_cached_dataset(raw_train, fit_idx, y_fit, mu, std)
                val_indices = {sid: val_idx[train_ids[val_idx] == sid] for sid in validation_subjects}
                val_datasets = {sid: normalized_cached_dataset(raw_train, idx, y_val[train_ids[val_idx] == sid], mu, std)
                                for sid, idx in val_indices.items()}
                test_ds = normalized_cached_dataset(raw_test, test_idx, y_test, mu, std) if not args.val_subjects else None
                if args.cache_on_device:
                    datasets = [fit_ds] + ([test_ds] if test_ds is not None else []) + list(val_datasets.values())
                    bytes_needed = sum((t.numel() * t.element_size() for ds in datasets for t in ds.tensors))
                    print(f'  Device tensor cache: {bytes_needed / 1024 ** 3:.2f} GiB (training + validation + held-out prediction)', flush=True)
                    fit_x, fit_y = (t.to(device) for t in fit_ds.tensors)
                    test_x, test_y = (t.to(device) for t in test_ds.tensors) if test_ds is not None else (None, None)
                    val_tensors = {sid: tuple(t.to(device) for t in ds.tensors) for sid, ds in val_datasets.items()}
                    val_loaders = {}
                    train_loader = test_loader = None
                else:
                    loader_kwargs = {'batch_size': args.batch_size, 'num_workers': args.num_workers, 'pin_memory': device.type == 'cuda'}
                    train_loader = DataLoader(fit_ds, shuffle=True, generator=torch.Generator().manual_seed(args.seed + fold_number), **loader_kwargs)
                    # Evaluation loaders use dedicated RNGs, never the training RNG.
                    val_loaders = {sid: DataLoader(ds, shuffle=False, generator=torch.Generator().manual_seed(args.seed), **loader_kwargs)
                                   for sid, ds in val_datasets.items()}
                    test_loader = DataLoader(test_ds, shuffle=False, generator=torch.Generator().manual_seed(args.seed), **loader_kwargs) if test_ds is not None else None
                    val_tensors = {}
                torch.manual_seed(args.seed + fold_number)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(args.seed + fold_number)
                if xpu_available:
                    torch.xpu.manual_seed_all(args.seed + fold_number)
                model = build_cnn_model(
                    len(mask), len(classes),
                    architecture="cnn1conv", window_samples=train_len
                ).to(device)
                if args.weighted:
                    counts = np.bincount(y_fit, minlength=len(classes))
                    weights = len(y_fit) / (len(classes) * counts.astype(np.float64))
                    criterion = nn.CrossEntropyLoss(weight=torch.tensor(weights, dtype=torch.float32, device=device))
                else:
                    criterion = nn.CrossEntropyLoss()
                adam_overrides = {key: value for key, value in (('lr', args.learning_rate), ('weight_decay', args.weight_decay)) if value is not None}
                optimizer = torch.optim.Adam(model.parameters(), **adam_overrides)
                epochs_for_fold = args.epochs if args.val_subjects else _selected_duration(selected_plan, held_out, task)
                batch_generator = torch.Generator().manual_seed(args.seed + fold_number)
                for epoch in range(1, epochs_for_fold + 1):
                    synchronize_device(device)
                    epoch_start = time.perf_counter()
                    model.train()
                    total_loss = torch.zeros((), device=device)
                    total_weight = torch.zeros((), device=device)
                    truths, predictions = [], []
                    if args.cache_on_device:
                        order = torch.randperm(len(fit_y), generator=batch_generator).to(device)
                        batches = ((fit_x.index_select(0, order[start:start + args.batch_size]), fit_y.index_select(0, order[start:start + args.batch_size])) for start in range(0, len(fit_y), args.batch_size))
                    else:
                        batches = train_loader
                    for x, y in batches:
                        if not args.cache_on_device:
                            x = x.to(device, non_blocking=True)
                            y = y.to(device, non_blocking=True)
                        optimizer.zero_grad(set_to_none=True)
                        logits = model(x)
                        loss = criterion(logits, y)
                        loss.backward()
                        optimizer.step()
                        batch_weight = len(y) if criterion.weight is None else criterion.weight[y].sum()
                        total_loss += loss.detach() * batch_weight
                        total_weight += batch_weight
                        truths.append(y.detach())
                        predictions.append(logits.detach().argmax(dim=1))
                    current_loss = float((total_loss / total_weight).item())
                    train_f1, train_fall_f1 = epoch_f1(torch.cat(truths).cpu().numpy(),
                                                       torch.cat(predictions).cpu().numpy(), classes)
                    val_texts = []
                    for sid in validation_subjects:
                        # Only the opposite excluded participant is the outer test ID.
                        outer = next(s for s in validation_subjects if s != sid)
                        val_loss, val_f1, val_fall_f1, subject_history = evaluate_validation(
                            model, criterion, device, args.batch_size, classes,
                            train_ids[val_indices[sid]], [sid],
                            loader=val_loaders.get(sid), device_tensors=val_tensors.get(sid))
                        history.append({'fold': outer, 'task': task, 'epoch': epoch,
                                        'train_loss': current_loss, 'train_f1': train_f1,
                                        'train_fall_f1': train_fall_f1, 'val_loss': val_loss,
                                        'val_f1': val_f1, 'val_fall_f1': val_fall_f1,
                                        **subject_history})
                        msg = f'{sid}: loss={val_loss:.4f}, f1={val_f1:.4f}'
                        if val_fall_f1 is not None:
                            msg += f', fall_f1={val_fall_f1:.4f}'
                        val_texts.append(msg)
                    synchronize_device(device)
                    epoch_seconds = time.perf_counter() - epoch_start
                    if args.verbose or epoch in (1, epochs_for_fold):
                        train_text = f'train_loss={current_loss:.4f}, train_f1={train_f1:.4f}'
                        if train_fall_f1 is not None:
                            train_text += f', train_fall_f1={train_fall_f1:.4f}'
                        val_text = ''.join(' | val ' + msg for msg in val_texts)
                        print(f'  {task:>10} epoch {epoch:>3}/{epochs_for_fold}: {train_text}{val_text} | time={epoch_seconds:.1f}s', flush=True)
                if args.val_subjects:
                    _save_cnn_validation(args, history)
                    history.clear()
                    if args.cache_on_device:
                        del fit_x, fit_y, test_x, test_y, val_tensors
                    continue
                if args.cache_on_device:
                    truth, pred_ids, prob = predict_preloaded(model, test_x, test_y, args.batch_size)
                    del fit_x, fit_y, test_x, test_y, val_tensors
                else:
                    truth, pred_ids, prob = predict(model, test_loader, device)
                pred = np.array([classes[i] for i in pred_ids])
                known_test = truth >= 0
                fold_f1 = macro_f1(truth[known_test], pred_ids[known_test], len(classes))
                print(f'  {task:>10} | train={len(fit_idx):5d} test={len(test_idx):4d} | epochs={epochs_for_fold} | test F1={fold_f1:.4f}', flush=True)
                predictions = _prediction_frame(test_windows, test_idx, task, classes, prob)
                if args.save_models:
                    path = _checkpoint_dir(args, task)
                    path.mkdir(parents=True, exist_ok=True)
                    torch.save({'model_state_dict': model.state_dict(), 'architecture': 'cnn1conv', 'selected_channels': selected_names, 'class_names': classes, 'mean': mu, 'std': std, 'sample_rate_hz': args.hz, 'window_samples': train_len, 'epochs': epochs_for_fold, 'training_subjects': fit_subjects, 'validation_subjects': validation_subjects, 'weighted_cross_entropy': args.weighted}, path / f'{held_out}.pt')
                _save_wide_predictions(args, predictions, cnn=True, window_order=test_windows, resume=True)
            print(f'Completed and saved task: {task}', flush=True)
        if args.val_subjects:
            _select_cnn_epochs(args, subjects, tasks)
        elif not args.save_models:
            print('No model checkpoints saved (use --save-models to retain them)')

    def main():
        p = argparse.ArgumentParser(description=__doc__)
        p.add_argument('--windows', type=Path, required=True, help='TRAINING windows CSV')
        p.add_argument('--test-windows', type=Path, help='Matching 1-second-stride TEST CSV')
        p.add_argument('--parquet-dir', type=Path, required=True)
        p.add_argument('--output', type=Path, default=Path('results_current/cnn_nested_pairs'))
        p.add_argument('--overwrite', action='store_true')
        p.add_argument('--hz', type=float, default=50.0)
        p.add_argument('--devices', default='all')
        p.add_argument('--sensors', default='all', help='all, acc, gyro, or per-device layout (e.g. chest:acc;left:all;right:all)')
        p.add_argument('--tasks', default='all')
        g = p.add_mutually_exclusive_group()
        g.add_argument('--no-magnitudes', action='store_true')
        g.add_argument('--magnitudes-only', action='store_true')
        p.add_argument('--weighted', action='store_true', help='Weighted CE from fit-subject labels; default unweighted')
        mode = p.add_mutually_exclusive_group()
        mode.add_argument('--val-subjects', type=int, choices=(0, 1), default=None, help='1: nested LOSO validation only; 0: final LOSO only using saved nested validation. Omit to run both stages.')
        mode.add_argument('--retrain', action='store_true', help='Final LOSO only: fresh fit on all 14 non-test subjects using each fold\'s selected epoch')
        p.add_argument('--epochs', type=int, default=20, help='Maximum validation epochs (default 20); final fit uses selected epoch')
        p.add_argument('--batch-size', type=int, default=64)
        p.add_argument('--learning-rate', type=float, default=0.0001, help='Adam learning rate (default: 0.0001)')
        p.add_argument('--weight-decay', type=float, default=None, help='Override PyTorch Adam weight decay (default: library value)')
        p.add_argument('--seed', type=int, default=42)
        p.add_argument('--device', choices=('auto', 'cpu', 'cuda', 'xpu', 'mps'), default='auto', help='Compute device; auto prefers Intel XPU when available')
        p.add_argument('--cpu-threads', type=int, default=4, help='CPU threads (0: PyTorch default)')
        p.add_argument('--num-workers', type=int, default=0, help='Use 0 on Windows unless necessary')
        p.add_argument('--cache-on-device', action='store_true', help='Cache each normalized LOSO fold directly on GPU/XPU memory; avoids host->device transfer per batch (requires enough device memory)')
        p.add_argument('--verbose', action='store_true', help='Print epoch-level progress')
        p.add_argument('--save-models', action='store_true', help='Save final-epoch checkpoints and normalization')
        _add_ablation_arguments(p)
        def run_stages(args):
            from argparse import Namespace
            stages = (0,) if args.retrain else (1, 0) if args.val_subjects is None else (args.val_subjects,)
            for n in stages:
                print(f'\nCNN nested LOSO: 105 shared pair fits, 210 directional validation curves; 13 train; {args.epochs} epochs' if n else '\nCNN final LOSO: 14 train + 1 test; fresh fit using fold-specific selected epochs', flush=True)
                run(Namespace(**dict(vars(args), val_subjects=n)))
        _run_ablations(p.parse_args(), p, run_stages)
    main()
if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--model', choices=('rf', 'linearsvc', 'knn', 'lightgbm', 'cnn1conv'), default='rf')
    opts, _ = parser.parse_known_args()
    if opts.model == 'cnn1conv':
        sys.argv = [sys.argv[0]] + [x for x in sys.argv[1:] if not x.startswith('--model=')]
        if '--model' in sys.argv:
            at = sys.argv.index('--model')
            del sys.argv[at:at + 2]
        _run_cnn()
    else:
        _run_classical()
