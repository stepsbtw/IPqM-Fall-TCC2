"""Analyze LOSO predictions, fusion, projections and CNN validation. CSV outputs only."""
import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

def scores_for(rows, task, classes):
    scores = np.asarray([json.loads(v) for v in rows[task]], dtype=float)
    if scores.shape != (len(rows), len(classes)) or not np.isfinite(scores).all():
        raise ValueError(f'{task}: invalid score vectors')
    return scores


BEHAVIOR_COMBINATIONS = {
    'posture_movement': ('posture', 'movement'),
    'posture_shooting': ('posture', 'shooting'),
    'movement_shooting': ('movement', 'shooting'),
    'posture_movement_shooting': ('posture', 'movement', 'shooting'),
}


def independent_scores(parts, classes):
    """Product of marginal scores over the supported joint classes.

    Clip zero marginal scores only for the product, so an impossible
    unconstrained combination still has a defined constrained decision.
    """
    candidates = {}
    from itertools import product
    for indices in product(*(range(len(labels)) for labels, _ in parts)):
        name = '-'.join(labels[i] for (labels, _), i in zip(parts, indices))
        candidates[name] = indices
    if not set(classes) <= candidates.keys():
        raise ValueError('Joint classes do not match component labels')
    arrays = [np.maximum(scores, 1e-15) for _, scores in parts]
    result = np.column_stack([
        np.prod([a[:, i] for a, i in zip(arrays, candidates[c])], axis=0)
        for c in classes
    ])
    return result / result.sum(axis=1, keepdims=True)


def project_scores(scores, source_classes, target_classes, mapping):
    mapped = np.asarray([mapping[c] for c in source_classes])
    if set(mapped) != set(target_classes):
        raise ValueError('Inconsistent projection classes')
    if (scores < 0).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
        raise ValueError('Projection requires normalized nonnegative scores')
    return np.column_stack([scores[:, mapped == c].sum(axis=1) for c in target_classes]), mapped[scores.argmax(axis=1)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--windows', type=Path)
    p.add_argument('--test-windows', type=Path)
    p.add_argument('--results', type=Path, default=Path('results'))
    p.add_argument('--output', type=Path, default=Path('results/analysis'))
    p.add_argument('--train-script', type=Path, default=Path(__file__).with_name('4_train.py'))
    p.add_argument('--models', default='all')
    p.add_argument('--tasks', default='all')
    p.add_argument('--allow-partial', action='store_true')
    p.add_argument('--no-curves', action='store_true', help=argparse.SUPPRESS)  # legacy CLI; curves are never exported
    p.add_argument('--no-fusion', action='store_true', help='Skip device/sensor fusion and independent aggregation')
    p.add_argument('--no-projection', action='store_true', help='Skip flat/new_flat projections onto common targets')
    args = p.parse_args()
    if args.windows is None:
        p.error('--windows is required')
    spec = importlib.util.spec_from_file_location('trainer', args.train_script)
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    keys = list(trainer.RESULT_KEYS)
    config = ['devices', 'sensors', 'magnitude']
    if list(trainer.RESULT_CONFIG) != config:
        p.error('Use the current 4_train.py without feature ablation.')
    definitions = {task: spec for task, spec in trainer.read_task_definitions(args.windows).items()
                   if task in trainer.DIRECT_TASKS}
    paths = sorted((args.results / 'test').glob('*.csv'))
    if args.models != 'all':
        requested = {v.strip() for v in args.models.split(',')}
        paths = [f for f in paths if f.stem in requested]
        if requested != {f.stem for f in paths}:
            p.error('Missing requested model CSVs')
    if not paths:
        p.error('No model CSVs in results/test')
    headers = [set(pd.read_csv(f, nrows=0).columns) for f in paths]
    available = set().union(*headers)
    valid = set(definitions)
    if args.tasks == 'all':
        tasks = available & valid
        if not args.no_fusion:
            tasks |= {t for t, parts in BEHAVIOR_COMBINATIONS.items()
                      if t in valid and set(parts) <= available and set(parts) <= valid}
    else:
        tasks = {v.strip() for v in args.tasks.split(',')}
    if not tasks or tasks - valid:
        p.error(f'Invalid tasks: {sorted(tasks - valid)}')
    tasks = sorted(tasks)
    projection_pairs = [] if args.no_projection else [(src, dst) for src, dst in [('flat','new_flat'),('flat','fall'),('new_flat','fall')] if src in tasks and dst in tasks]
    test = trainer._load_windows(args.test_windows or args.windows, tasks, 'TEST', definitions)
    source_keys = ['subject_id' if k == 'test_id' else k for k in keys]
    truth = test[source_keys + [definitions[t][0] for t in tasks]].rename(
        columns={'subject_id': 'test_id', **{definitions[t][0]: t for t in tasks}}).copy()
    truth[keys] = truth[keys].astype(str)
    mappings = {}
    for source, target in projection_pairs:
        known = truth[source].ne('unknown') & truth[target].ne('unknown')
        pairs = truth.loc[known, [source, target]].drop_duplicates()
        if pairs[source].duplicated().any():
            raise ValueError(f"{source} -> {target}: ambiguous reference grouping")
        mappings[source, target] = dict(pairs.itertuples(index=False, name=None))
        mapped = truth.loc[known, source].map(mappings[source, target])
        if not mapped.eq(truth.loc[known, target]).all() or not truth[source].eq('unknown').eq(truth[target].eq('unknown')).all():
            raise ValueError(f'{source} -> {target}: reference labels disagree; cannot compare common targets')
    expected = len(truth)
    dimensions = ['test_id', 'activity', 'with_rifle', 'true_label', 'pred_label']
    columns = ['model', *config, 'method', 'task', *dimensions, 'count']
    counts, seen = [], set()
    score_metrics, recordings = [], []
    args.output.mkdir(parents=True, exist_ok=True)
    recording_keys = ['test_id', 'activity', 'with_rifle', 'repetition']
    expected_recording_sizes = truth.groupby(recording_keys).size().to_dict()


    reference = pd.MultiIndex.from_frame(truth[keys])
    needed = set(tasks)
    if not args.no_fusion:
        needed.update(t for task in tasks for t in BEHAVIOR_COMBINATIONS.get(task, ()))

    def emit(rows, pred, scores, labels, path, values, task, method='direct', score_stats=None):
        rows = rows.copy()
        rows['pred_label'] = pred
        meta = dict(model=path.stem, **dict(zip(config, values)), method=method, task=task)
        if score_stats is None:
            score_stats = score_analysis(rows, scores, labels, meta)
        else:
            score_stats = [dict(r, **meta) for r in score_stats]
        score_metrics.extend(score_stats)
        if 'fall' in labels:
            recordings.extend(recording_analysis(rows, meta, expected_recording_sizes))
        result = rows.groupby(dimensions, sort=True, dropna=False).size().reset_index(name='count')
        result['model'] = path.stem
        result['task'] = task
        result['method'] = method
        for k, v in zip(config, values):
            result[k] = v
        counts.append(result[columns])
        seen.add(task)
        print(f'{path.stem}/{values}/{method}/{task}: {len(rows)}/{expected} windows, {rows.true_label.eq("unknown").sum()} unknown')
        return score_stats

    for path in paths:
        saved = pd.read_csv(path, dtype=str, keep_default_na=False,
                            usecols=lambda c: c in set(keys + config + ['subject_id', 'feature']) or c in needed)
        if 'test_id' not in saved and 'subject_id' in saved:
            saved = saved.rename(columns={'subject_id': 'test_id'})
        missing = set(keys + config) - set(saved.columns)
        if missing or 'feature' in saved:
            raise ValueError(f'{path}: incompatible result schema; missing={sorted(missing)}')
        if saved.duplicated(keys + config).any():
            raise ValueError(f'{path}: duplicate prediction keys')
        # Align each configuration once by identifiers; parse each needed vector once.
        groups = {}
        complete = {}
        from itertools import combinations
        devices = ('chest', 'left', 'right')
        device_sets = [','.join(d) for n in (2, 3) for d in combinations(devices, n)]
        sensor_sets = ('acc', 'gyro', 'acc,gyro')
        magnitudes = sorted(saved.magnitude.unique())
        parent_tasks = {t for task in tasks for t in BEHAVIOR_COMBINATIONS.get(task, ())}
        for values, group in saved.groupby(config, sort=False):
            values = tuple(values)
            positions = reference.get_indexer(pd.MultiIndex.from_frame(group[keys]))
            if (positions < 0).any():
                raise ValueError(f'{path}/{values}: predictions without matching windows')
            order = np.argsort(positions)
            positions = positions[order]
            group = group.iloc[order]
            groups[values] = None
            for task in sorted(needed):
                if task not in group or task not in definitions:
                    continue
                series = group[task]
                present = series.str.strip().ne('').to_numpy()
                if not present.any():
                    continue
                idx = positions[present]
                is_complete = len(idx) == expected
                selected = task in tasks
                if selected and not is_complete:
                    print(f'{"PARTIAL" if args.allow_partial else "SKIP incomplete"} {path.stem}/{values}/{task}: {len(idx)}/{expected}')
                    selected = args.allow_partial
                fusion_component = not args.no_fusion and is_complete and (
                    ',' not in values[0] or ',' not in values[1] or task in parent_tasks)
                if not selected and not fusion_component:
                    continue
                classes = definitions[task][1]
                scores = scores_for(group.loc[present, [task]], task, classes)
                if fusion_component:
                    complete[values, task] = scores
                if not selected:
                    continue
                rows = truth.iloc[idx][keys + [task]].rename(columns={task: 'true_label'})
                emit(rows, np.asarray(classes)[scores.argmax(axis=1)], scores, classes, path, values, task)
                for source, target in projection_pairs:
                    if task != source:
                        continue
                    target_classes = definitions[target][1]
                    mapped, hard = project_scores(scores, classes, target_classes, mappings[source, target])
                    target_rows = truth.iloc[idx][keys + [target]].rename(columns={target: 'true_label'})
                    stats = emit(target_rows, hard, mapped, target_classes, path, values, target, f'{source}_argmax')
                    emit(target_rows, np.asarray(target_classes)[mapped.argmax(axis=1)], mapped,
                         target_classes, path, values, target, f'{source}_sum', score_stats=stats)
        if args.no_fusion:
            continue

        # Check normalized scores only when used as a fusion component.
        checked = set()
        def complete_scores(cfg, task):
            key = (cfg, task)
            scores = complete.get(key)
            if scores is not None and key not in checked:
                if (scores < 0).any() or (scores > 1 + 1e-6).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
                    raise ValueError(f'{path}/{cfg}/{task}: aggregation requires normalized scores')
                checked.add(key)
            return scores

        def emit_derived(task, cfg, scores, method):
            labels = definitions[task][1]
            rows = truth[keys + [task]].rename(columns={task: 'true_label'})
            emit(rows, np.asarray(labels)[scores.argmax(axis=1)], scores, labels, path, cfg, task, method)

        for task in tasks:
            # Equal-weight device aggregation; same sensor type and magnitude.
            for dset in device_sets:
                for sensors in sensor_sets:
                    for mag in magnitudes:
                        cfg = (dset, sensors, mag)
                        parts = [complete_scores((d, sensors, mag), task) for d in dset.split(',')]
                        if all(a is not None for a in parts):
                            emit_derived(task, cfg, np.mean(parts, axis=0), 'late_devices')
            # Equal-weight sensor aggregation; same devices and magnitude.
            for dset in sorted(saved.devices.unique()):
                for mag in magnitudes:
                    cfg = (dset, 'acc,gyro', mag)
                    parts = [complete_scores((dset, sensor, mag), task) for sensor in ('acc', 'gyro')]
                    if all(a is not None for a in parts):
                        emit_derived(task, cfg, np.mean(parts, axis=0), 'late_sensors')
            # Independent marginal classifiers, compared on the joint target.
            if task in BEHAVIOR_COMBINATIONS:
                parents = BEHAVIOR_COMBINATIONS[task]
                for cfg in groups:
                    parts = [complete_scores(cfg, t) for t in parents]
                    if all(a is not None for a in parts):
                        scores = independent_scores([(definitions[t][1], a) for t, a in zip(parents, parts)], definitions[task][1])
                        emit_derived(task, cfg, scores, 'independent')
    if not counts:
        p.error('No selected predictions to export')
    if set(tasks) - seen:
        print(f'No exported predictions for: {sorted(set(tasks) - seen)}')
    args.output.mkdir(parents=True, exist_ok=True)
    output = args.output / 'confusions.csv'
    temporary = output.with_suffix('.tmp')
    data = pd.concat(counts, ignore_index=True)
    # Normalize within the finest retained stratum; unknown truth is not a supervised class.
    totals = data.groupby(['model', *config, 'method', 'task', 'test_id', 'activity', 'with_rifle', 'true_label'], dropna=False)['count'].transform('sum')
    data['normalized'] = (data['count'] / totals).where(data.true_label.ne('unknown'))
    data.to_csv(temporary, index=False)
    temporary.replace(output)
    print(f'Saved {output}')
    classes = {t: definitions[t][1] for t in seen}
    window_metrics = export_reports(data, classes, score_metrics)
    recording_metrics = export_recordings(recordings, args.output)
    window_metrics.insert(0, 'level', 'window')
    if not recording_metrics.empty:
        recording_metrics.insert(0, 'level', 'recording')
        recording_metrics['class_label'] = 'fall'
    pd.concat([window_metrics, recording_metrics], ignore_index=True, sort=False).to_csv(args.output / 'metrics.csv', index=False)
    print('Saved consolidated window and recording metrics')
    if any(path.stem == 'cnn1conv' for path in paths):
        analyze_cnn(args, trainer, definitions, tasks)


def natural(value):
    return tuple((0, int(s)) if s.isdigit() else (1, s.lower()) for s in re.split(r'(\d+)', str(value)))


CONFIG = ['model', 'devices', 'sensors', 'magnitude', 'method', 'task']


def confusion_counts(rows, labels):
    n = len(labels)
    actual = pd.Categorical(rows.true_label, categories=labels).codes.astype(np.int64)
    predicted = pd.Categorical(rows.pred_label, categories=labels).codes.astype(np.int64)
    valid = (actual >= 0) & (predicted >= 0)
    cm = np.zeros((n, n), dtype=np.int64)
    np.add.at(cm, (actual[valid], predicted[valid]), rows['count'].to_numpy(dtype=np.int64)[valid])
    return cm


def export_reports(data, classes, score_metrics):
    """Compute the same window metrics; report rendering is performed separately."""
    metrics = []
    def divide(a, b):
        return np.divide(a, b, out=np.full(np.shape(a), np.nan, dtype=float), where=np.asarray(b) != 0)
    for key, g in data.groupby(CONFIG, sort=True):
        labels = list(classes[key[-1]])
        meta = dict(zip(CONFIG, key))
        for scope, dim in [('global', None), ('participant', 'test_id'), ('activity', 'activity')]:
            groups = [('all', g)] if dim is None else sorted(g.groupby(dim), key=lambda x: natural(x[0]))
            for name, block in groups:
                known = block[block.true_label.isin(labels)]
                cm = confusion_counts(known, labels)
                support = cm.sum(axis=1); predicted = cm.sum(axis=0); tp = cm.diagonal(); n = int(cm.sum())
                precision = divide(tp, predicted); recall = divide(tp, support); f1 = divide(2*tp, support+predicted)
                specificity = divide(n-support-predicted+tp, n-support)
                base = dict(**meta, scope=scope, group=name)
                for i, a in enumerate(labels):
                    metrics.append(dict(**base, class_label=a, windows=int(block['count'].sum()), known=n, unknown=int(block['count'].sum())-n, support=int(support[i]), predicted=int(predicted[i]), precision=precision[i], recall=recall[i], f1=f1[i], specificity=specificity[i], accuracy=np.nan, balanced_accuracy=np.nan))
                present = support > 0
                # Macro average over classes with true support; zero precision for a supported class never predicted.
                avg = lambda v: float(np.nan_to_num(v[present], nan=0).mean()) if present.any() else np.nan
                overall = dict(**base, class_label='__macro__', windows=int(block['count'].sum()), known=n, unknown=int(block['count'].sum())-n, support=n, predicted=n, precision=avg(precision), recall=avg(recall), f1=avg(f1), specificity=float(np.nanmean(specificity[present])) if present.any() and np.isfinite(specificity[present]).any() else np.nan, accuracy=float(tp.sum()/n) if n else np.nan, balanced_accuracy=avg(recall))
                metrics.append(overall)
    metric_data = pd.DataFrame(metrics)
    return metric_data.merge(pd.DataFrame(score_metrics), on=CONFIG+['scope','group','class_label'], how='left', validate='one_to_one')


def auc_ap(y, score):
    """Exact binary ROC-AUC and non-interpolated AP from one stable score sort."""
    order = np.argsort(-score, kind='stable')
    score = score[order]
    y = y[order].astype(np.int64)
    ends = np.r_[np.flatnonzero(score[:-1] != score[1:]), len(score) - 1]
    tp = np.r_[0, np.cumsum(y)[ends]]
    fp = np.r_[0, ends + 1 - tp[1:]]
    positives, negatives = tp[-1], fp[-1]
    auc = np.sum(np.diff(fp) * (tp[1:] + tp[:-1])) / (2.0 * positives * negatives)
    ap = np.sum(np.diff(tp) * tp[1:] / (tp[1:] + fp[1:])) / positives
    return float(auc), float(ap)


def score_analysis(rows, scores, labels, meta):
    """One-vs-rest AUC/AP at all three scopes; never save threshold points."""
    scores = np.asarray(scores, dtype=float)
    truth = pd.Categorical(rows.true_label, categories=labels).codes
    result = []
    for scope, dim in [('global', None), ('participant', 'test_id'), ('activity', 'activity')]:
        groups = [('all', np.arange(len(rows)))] if dim is None else rows.groupby(dim, sort=False).indices.items()
        for name, idx in groups:
            idx = np.asarray(idx)
            idx = idx[truth[idx] >= 0]
            actual = truth[idx]
            support = np.bincount(actual, minlength=len(labels))
            aucs, aps = [], []
            for j, label in enumerate(labels):
                auc = ap = np.nan
                if 0 < support[j] < len(idx):
                    auc, ap = auc_ap(actual == j, scores[idx, j])
                    aucs.append(auc)
                    aps.append(ap)
                result.append(dict(**meta, scope=scope, group=name, class_label=label, roc_auc=auc, average_precision=ap))
            result.append(dict(**meta, scope=scope, group=name, class_label='__macro__',
                               roc_auc=np.mean(aucs) if aucs else np.nan, average_precision=np.mean(aps) if aps else np.nan))
    return result


def recording_analysis(rows, meta, expected_sizes):
    """Vectorized fall counts; keep only complete, known-label recordings."""
    keys = ['test_id', 'activity', 'with_rifle', 'repetition']
    actual = rows.true_label.eq('fall').to_numpy()
    pred = rows.pred_label.eq('fall').to_numpy()
    block = rows[keys].copy()
    block = block.assign(windows=1, unknown=rows.true_label.eq('unknown').to_numpy(),
                         tp=actual & pred, tn=~actual & ~pred, fp=~actual & pred, fn=actual & ~pred)
    g = block.groupby(keys, sort=False).sum()
    expected = pd.Series(expected_sizes).reindex(g.index).to_numpy()
    g = g.loc[(g.windows.to_numpy() == expected) & g.unknown.eq(0)].drop(columns='unknown').reset_index()
    return [dict(**meta, **r) for r in g.to_dict('records')]


def export_recordings(records, output):
    columns = CONFIG + ['test_id', 'activity', 'with_rifle', 'repetition', 'windows', 'tp', 'tn', 'fp', 'fn']
    data = pd.DataFrame(records, columns=columns)
    data.to_csv(output / 'recordings.csv', index=False)
    if data.empty:
        return pd.DataFrame()
    summaries = []
    for key, g in data.groupby(CONFIG, sort=True):
        meta = dict(zip(CONFIG, key))
        for scope, dim in [('global', None), ('participant', 'test_id'), ('activity', 'activity')]:
            groups = [('all', g)] if dim is None else g.groupby(dim)
            for name, b in groups:
                positive = (b.tp + b.fn) > 0
                detected = positive & (b.tp > 0)
                false_alarm = ~positive & (b.fp > 0)
                npos, nneg = int(positive.sum()), int((~positive).sum())
                hits, alarms = int(detected.sum()), int(false_alarm.sum())
                summaries.append(dict(**meta, scope=scope, group=name,
                    fall_recordings=npos, detected_fall_recordings=hits,
                    missed_fall_recordings=npos-hits,
                    fall_detection_rate=hits/npos if npos else np.nan,
                    non_fall_recordings=nneg, non_fall_recordings_with_fp=alarms,
                    false_alarm_recording_rate=alarms/nneg if nneg else np.nan))
    summary = pd.DataFrame(summaries)
    return summary



CFG = ['devices', 'sensors', 'magnitude']
RUN = ['task', *CFG]
OUTER = [*RUN, 'test_id']
CURVE = [*OUTER, 'epoch']
HP = ['learning_rate','weight_decay','batch_size','seed','weighted','inner_protocol','validation_epochs','cache_on_device']
MET = ['train_loss','train_f1','train_fall_f1','val_loss','val_f1','val_fall_f1']


def audit_history(history, selected, tasks):
    required = set(CURVE + ['val_id','val_n_windows', *HP, *MET])
    if required - set(history):
        raise ValueError(f'History missing {sorted(required-set(history))}')
    if set(OUTER + ['selected_epoch','val_loss','n_inner']) - set(selected):
        raise ValueError('Invalid selected-epoch schema')
    h = history[history.task.isin(tasks)].copy()
    s = selected[selected.task.isin(tasks)].copy()
    if set(h.task) != set(tasks): raise ValueError('Missing requested validation tasks')
    if h.duplicated(CURVE+['val_id']).any() or s.duplicated(OUTER).any():
        raise ValueError('Duplicate history or selected-epoch keys')
    for c in ['epoch','val_n_windows',*HP,*MET]:
        h[c] = pd.to_numeric(h[c], errors='raise')
    if not np.isfinite(h[['train_loss','train_f1','val_loss','val_f1']]).all().all():
        raise ValueError('Invalid loss/F1 values')
    if (h[['train_loss','val_loss']] < 0).any().any() or not h[['train_f1','val_f1']].apply(lambda c: c.between(0,1).all()).all():
        raise ValueError('Loss or F1 outside valid range')
    if not h[['train_fall_f1','val_fall_f1']].apply(lambda c: c.dropna().between(0,1).all()).all():
        raise ValueError('Invalid fall F1')
    pair_frames=[]
    for key,g in h.groupby(RUN,sort=False):
        ids=set(g.test_id)
        if len(ids)!=15 or set(g.val_id)!=ids or (g.test_id==g.val_id).any():
            raise ValueError(f'{key}: expected 15 subjects and disjoint outer/inner IDs')
        if any(g[c].nunique(dropna=False)!=1 for c in HP): raise ValueError(f'{key}: mixed hyperparameters')
        if g.inner_protocol.iloc[0]!=2: raise ValueError(f'{key}: not paired LOSO protocol 2')
        n=g.validation_epochs.iloc[0]
        if not np.isfinite(n) or int(n)!=n or n<1: raise ValueError(f'{key}: invalid epoch budget')
        n=int(n)
        expected={(a,b,e) for a in ids for b in ids if a!=b for e in range(1,n+1)}
        if set(g[['test_id','val_id','epoch']].itertuples(index=False,name=None))!=expected:
            raise ValueError(f'{key}: incomplete/invalid directional histories; expected {len(expected)} rows')
        if (g.val_n_windows<=0).any() or not (g.val_n_windows%1==0).all() or g.groupby('val_id').val_n_windows.nunique().ne(1).any():
            raise ValueError(f'{key}: inconsistent validation window counts')
        g=g.copy(); g['pair_a']=g[['test_id','val_id']].min(axis=1); g['pair_b']=g[['test_id','val_id']].max(axis=1)
        groups=g.groupby(['pair_a','pair_b','epoch'],sort=False)
        if not groups.size().eq(2).all(): raise ValueError(f'{key}: invalid reciprocal pairs')
        if groups[['train_loss','train_f1','train_fall_f1']].nunique(dropna=False).gt(1).any().any():
            raise ValueError(f'{key}: reciprocal rows disagree on shared training metrics')
        pair_frames.append(g.drop_duplicates(['pair_a','pair_b','epoch']))
    pairs=pd.concat(pair_frames,ignore_index=True)
    curve=h.groupby(CURVE,as_index=False).agg(**{c:(c,'mean') for c in MET},val_loss_sd=('val_loss','std'),n_inner=('val_id','nunique'))
    if not curve.n_inner.eq(14).all(): raise ValueError('Expected 14 inner validation losses per epoch')
    curve=curve.sort_values('epoch',kind='stable')
    chosen=curve.loc[curve.groupby(OUTER).val_loss.idxmin()].copy().rename(columns={'epoch':'selected_epoch'})
    check=chosen.merge(s,on=OUTER,suffixes=('','_saved'),how='outer',indicator=True,validate='one_to_one')
    if not check._merge.eq('both').all() or not check.selected_epoch.eq(check.selected_epoch_saved).all() or not check.n_inner.eq(check.n_inner_saved).all() or not np.allclose(check.val_loss,check.val_loss_saved,rtol=1e-9,atol=1e-12):
        raise ValueError('Saved selections do not match recomputed minimum equal-participant mean validation loss')
    final=curve.loc[curve.groupby(OUTER).epoch.idxmax(),OUTER+['epoch','val_loss','val_f1','train_loss']].rename(columns={'epoch':'budget','val_loss':'last_val_loss','val_f1':'last_val_f1','train_loss':'last_train_loss'})
    chosen=chosen.merge(final,on=OUTER,validate='one_to_one')
    chosen['val_loss_increase']=chosen.last_val_loss-chosen.val_loss
    chosen['at_budget']=chosen.selected_epoch.eq(chosen.budget)
    aggregate=curve.groupby(RUN+['epoch'],as_index=False).agg(**{c:(c,'mean') for c in MET},outer_val_loss_sd=('val_loss','std'),outer_val_f1_sd=('val_f1','std'),n_outer=('test_id','nunique'))
    summary=chosen.groupby(RUN,as_index=False).agg(n_outer=('test_id','nunique'),epoch_min=('selected_epoch','min'),epoch_median=('selected_epoch','median'),epoch_mean=('selected_epoch','mean'),epoch_max=('selected_epoch','max'),n_at_budget=('at_budget','sum'),budget=('budget','first'),selected_val_loss=('val_loss','mean'),last_val_loss=('last_val_loss','mean'),selected_val_f1=('val_f1','mean'),last_val_f1=('last_val_f1','mean'),mean_loss_increase=('val_loss_increase','mean'))
    summary=summary.merge(h.groupby(RUN,as_index=False)[HP].first(),on=RUN,validate='one_to_one')
    return h,pairs,curve,chosen,aggregate,summary


def analyze_cnn(args, trainer, definitions, tasks):
    out = args.output / 'cnn1conv'
    out.mkdir(parents=True, exist_ok=True)
    history = args.results / 'validation' / 'cnn1conv_val.csv'
    selected = args.results / 'validation' / 'cnn1conv_selected.csv'
    pred = pd.read_csv(args.results / 'test' / 'cnn1conv.csv', dtype=str, keep_default_na=False)
    keys = list(trainer.RESULT_KEYS)
    cnn_tasks = sorted(set(tasks) & set(pred.columns))
    truth = trainer._load_windows(args.test_windows or args.windows, cnn_tasks, 'TEST', definitions)
    truth = truth.rename(columns={'subject_id':'test_id', **{definitions[t][0]:t for t in cnn_tasks}})
    truth[keys] = truth[keys].astype(str)
    losses = []
    for cfg, g in pred.groupby(CFG):
        for t in cnn_tasks:
            g_task = g.loc[g[t].str.strip().ne(''), keys + [t]]
            if len(g_task) != len(truth) and not args.allow_partial:
                continue
            q = truth[keys + [t]].merge(g_task, on=keys, suffixes=('_true',''), validate='one_to_one')
            classes = definitions[t][1]
            q = q[q[t+'_true'].isin(classes)].copy()
            if q.empty: continue
            scores = scores_for(q, t, classes)
            if (scores < 0).any() or not np.allclose(scores.sum(axis=1), 1, atol=1e-5):
                raise ValueError(f'{t}: invalid CNN probabilities')
            idx = q[t+'_true'].map({c:i for i,c in enumerate(classes)}).to_numpy(int)
            q['loss'] = -np.log(np.clip(scores[np.arange(len(q)),idx],1e-15,1))
            q['correct'] = scores.argmax(1) == idx
            for scope, dim in [('global',None),('participant','test_id'),('activity','activity')]:
                for name,b in ([('all',q)] if dim is None else q.groupby(dim)):
                    losses.append(dict(zip(CFG,cfg),task=t,scope=scope,group=name,n_windows=len(b),test_loss=b.loss.mean(),accuracy=b.correct.mean()))
    pd.DataFrame(losses).to_csv(out/'test_loss.csv',index=False)
    if not history.exists() and not selected.exists():
        print('No CNN validation histories; skipping epoch audit')
        return
    if not history.exists() or not selected.exists():
        raise ValueError('CNN validation history and selected epochs must both exist')
    h0, s0 = pd.read_csv(history), pd.read_csv(selected)
    val_tasks = sorted(set(cnn_tasks) & set(h0.task))
    if not val_tasks: return
    h,pairs,curve,chosen,aggregate,summary = audit_history(h0,s0,val_tasks)
    windows = trainer._load_windows(args.windows,val_tasks,'TRAIN',definitions)
    for t,g in h.groupby('task'):
        expected = windows[windows[definitions[t][0]].isin(definitions[t][1])].groupby('subject_id').size()
        if not g.val_n_windows.eq(g.val_id.map(expected)).all():
            raise ValueError(f'{t}: validation counts disagree with training windows')
    for name,frame in [('outer_validation_curves',curve),('selected_epochs',chosen),('mean_validation_curves',aggregate),('validation_summary',summary)]:
        frame.to_csv(out/f'{name}.csv',index=False)
    m = pd.read_csv(args.output/'metrics.csv', low_memory=False)
    direct = m[(m.model=='cnn1conv') & (m.level=='window') & (m.method=='direct') & (m.scope=='participant') & (m.class_label=='__macro__')].rename(columns={'group':'test_id','f1':'test_macro_f1','accuracy':'test_accuracy'})
    joined = chosen.merge(direct[OUTER+['test_macro_f1','test_accuracy']],on=OUTER,how='left',validate='one_to_one')
    joined.to_csv(out/'outer_test_by_epoch.csv',index=False)
    print(f'CNN validation: {len(h):,} directional rows, {len(chosen)} epoch selections')


if __name__ == '__main__':
    main()
