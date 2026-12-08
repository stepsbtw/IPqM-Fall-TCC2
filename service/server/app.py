"""IPqM-Fall live recognition: 50 Hz, 2 s windows, 1 s stride."""
import argparse
import json
import logging
import threading
import time
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit, unquote
from rf import RandomForest
import numpy as np

HZ, WINDOW_SECONDS, WINDOW_SAMPLES, STRIDE_MS = 50, 2, 100, 1000
MAX_BODY = 2_000_000
LOG = logging.getLogger("ipqm")
DEVICES = ('chest', 'left', 'right')
MODALITIES = ('acc', 'gyro')
TIME_STATS = ('mean', 'std', 'min', 'max', 'iqr', 'maxad', 'minad')
FLAT = set("crawling lying-left-side prone lying-right-side supine prone-shooting fall-backward fall-forward fall-left fall-right jumping running running-downhill running-uphill kneel-down prone-down sit-down stand-up sitting standing kneeling-shooting walking walking-downhill walking-downstairs walking-uphill walking-upstairs walking-shooting walking-quick-shooting".split())
FALL = {label for label in FLAT if label.startswith('fall-')}
TRANSITIONS = {'kneel-down', 'prone-down', 'sit-down', 'stand-up'}
DOWN = {'lying-left-side', 'lying-right-side', 'prone', 'supine', 'prone-shooting'}
SHOOTING = {'prone-shooting', 'kneeling-shooting', 'walking-shooting', 'walking-quick-shooting'}


def integrated(label):
    if label not in FLAT: raise ValueError(f'Unknown flat class: {label}')
    if label in FALL: return 'fall'
    if label in TRANSITIONS: return 'transition'
    if label.startswith('running'): return 'running'
    if label == 'jumping': return 'jumping'
    if label == 'crawling': return 'down-moving'
    state = 'walking' if label.startswith('walking') else 'down-stationary' if label in DOWN else 'upright-stationary'
    return state + ('-shooting' if label in SHOOTING else '-non-shooting')


def canonical(config):
    if not isinstance(config, dict) or not config or set(config)-set(DEVICES):
        raise ValueError('Invalid device_sensors')
    for d, sensors in config.items():
        if not isinstance(sensors, list) or not sensors or len(set(sensors)) != len(sensors) or set(sensors)-set(MODALITIES):
            raise ValueError(f'Invalid sensors for {d}')
    return {d: [m for m in MODALITIES if m in config[d]] for d in DEVICES if d in config}


def feature_names(config, magnitude=True):
    # Keep device-major, then modality-major order for raw axes.
    axes = [f'{d}_{a}' for d, sensors in config.items() for m in sensors for a in (('ax','ay','az') if m=='acc' else ('wx','wy','wz'))]
    mags = [f'{d}_{"a" if m=="acc" else "w"}_mag' for d, sensors in config.items() for m in sensors]
    return [f'{c}_{stat}' for stat in TIME_STATS for c in axes+(mags if magnitude else [])]


def extract(readings, config, magnitude=True):
    arrays = [np.asarray(readings[d], dtype=np.float32) for d in config]
    mags = [np.linalg.norm(x[:,i:i+3], axis=1) for x in arrays for i in range(0,x.shape[1],3)] if magnitude else []
    w = np.column_stack(arrays+mags).astype(np.float64)
    mean = w.mean(axis=0)
    q25,q75 = np.percentile(w,[25,75],axis=0)
    ad = np.abs(np.diff(w,axis=0))
    f = np.concatenate([mean,np.sqrt(np.mean((w-mean)**2,axis=0)),w.min(axis=0),w.max(axis=0),q75-q25,ad.max(axis=0),ad.min(axis=0)]).astype(np.float32)
    if not np.isfinite(f).all(): raise ValueError('Nonfinite features')
    return f


OUTPUTS = ('PLMFS','PLMF','P','M','S','F')
DEFAULT_OUTPUTS = ['PLMF','P','M','S','F']


TASK_CLASSES = {'flat': FLAT}

def mappings(label):
    combined = integrated(label)
    event = label in FALL or label in TRANSITIONS
    return {'PLMFS': combined,
            'PLMF': combined.removesuffix('-non-shooting').removesuffix('-shooting'),
            'P': 'event' if event else 'down' if label in DOWN or label == 'crawling' else 'upright',
            'M': 'event' if event else 'moving' if label.startswith(('walking','running')) or label in ('jumping','crawling') else 'stationary',
            'S': 'event' if event else 'shooting' if label in SHOOTING else 'non-shooting',
            'F': 'fall' if label in FALL else 'non-fall'}


def parse_layout(config):
    devices = config['devices'].split(',')
    sensors = config['sensors']
    if ':' in sensors:
        layout = {d: ms.split(',') for d, ms in (item.split(':') for item in sensors.split(';'))}
    else:
        layout = {d: sensors.split(',') for d in devices}
    if set(layout) != set(devices): raise ValueError('Device layout mismatch')
    layout = canonical(layout)
    if any(ms != ['acc','gyro'] for d,ms in layout.items() if d != 'chest') or ('chest' in layout and layout['chest'] not in (['acc'],['acc','gyro'])):
        raise ValueError('Only chest may omit gyroscope')
    return layout


def model_location(path, root):
    """Read the migrated directory layout without loading a forest."""
    parts = list(path.relative_to(root).parts[:-1])
    if not parts:
        raise ValueError(f'Missing device folder: {path}')
    mag = 'no_mag' if parts[-1] == 'no_mag' else 'mag'
    if mag == 'no_mag':
        parts.pop()
    devices = parts[0].split('-')
    if devices != [d for d in DEVICES if d in devices]:
        raise ValueError(f'Invalid device folder: {path}')
    expected = 2 if 'chest' in devices else 1
    if len(parts) != expected or (expected == 2 and parts[1] not in ('acc', 'acc-gyro')):
        raise ValueError(f'Expected migrated deployment structure: {path}')
    config = {d: ['acc'] if d == 'chest' and parts[1] == 'acc' else ['acc','gyro'] for d in devices}
    return config, mag


def load_model(path, task, config, mag):
    model = RandomForest(path)
    if (model.n_features_in_ != len(feature_names(config, mag == 'mag'))
            or len(set(model.classes_)) != len(model.classes_) or set(model.classes_) != TASK_CLASSES[task]):
        raise ValueError(f'Incompatible features or classes: {path}')
    return model


class Inference:
    def __init__(self, models_dir, group=None):
        self.lock = threading.RLock()
        self.groups = {}
        self.model = None
        self.latest, self.predictions = None, 0
        self.window_id = 0
        self.anchor_end = None
        self.closed_end = None
        self.newest_end = None
        root = Path(models_dir)
        for path in sorted(root.rglob('flat.rf')):
            config, mag = model_location(path, root)
            if mag != 'mag': continue
            key = '_'.join(d+'-'+''.join('a' if x=='acc' else 'g' for x in v) for d,v in config.items())+'__mag'
            if key in self.groups: raise ValueError(f'Duplicate flat model for {key}')
            self.groups[key] = {'device_sensors':config, 'magnitude':mag, 'path':path}
        if not self.groups:
            raise ValueError(f'No flat.rf models with magnitudes found in {root}; run export_android.py first')
        group = group or max(self.groups, key=lambda k: sum(map(len,self.groups[k]['device_sensors'].values())))
        self.activate(group, DEFAULT_OUTPUTS)

    def available_outputs(self, group):
        return list(OUTPUTS)

    def activate(self, group, outputs):
        if group not in self.groups: raise ValueError('Unavailable model group')
        if (not isinstance(outputs,list) or len(set(outputs)) != len(outputs)
                or set(outputs)-set(OUTPUTS) or {'PLMF','PLMFS'}.issubset(outputs)):
            raise ValueError('Choose at most one combined display and any individual outputs')
        entry = self.groups[group]
        changed = getattr(self,'group',None) != group
        if changed:
            model = load_model(entry['path'], 'flat', entry['device_sensors'], 'mag')
            self.model = model
            self.pending, self.sessions = {}, {}
            self.latest = None
            self.skipped = 0
        self.group, self.config_sensors = group, entry['device_sensors']
        self.magnitude = 'mag'
        self.outputs = [o for o in OUTPUTS if o in outputs]
        LOG.info('CONFIG group=%s outputs=%s', group, ', '.join(self.outputs))

    def config(self):
        return {'model_group':self.group,'device_sensors':self.config_sensors,'required_devices':list(self.config_sensors),'outputs':self.outputs,'hz':HZ,'window_seconds':2,'window_samples':100,'stride_ms':STRIDE_MS,'available_models':[{'group':k,'device_sensors':v['device_sensors'],'outputs':self.available_outputs(k)} for k,v in self.groups.items()]}

    def update_config(self,data):
        with self.lock:
            if not isinstance(data,dict) or set(data)-{'model_group','outputs'}: raise ValueError('Invalid configuration')
            group = data.get('model_group',self.group)
            if group not in self.groups: raise ValueError('Unavailable model group')
            outputs = data.get('outputs',self.outputs)
            if group != self.group or outputs != self.outputs:
                self.activate(group,outputs)
            return {'ok':True,'config':self.config()}

    def predict_all(self,readings):
        features = extract(readings,self.config_sensors,self.magnitude=='mag')
        label = str(self.model.predict(features.reshape(1,-1))[0])
        return {o:{'prediction':v} for o,v in mappings(label).items()}

    def submit(self, data, received_ms=None):
        """Store complete timestamped device windows, never merge raw batches."""
        received_ms = time.time()*1000 if received_ms is None else received_ms
        with self.lock:
            d = data['device']
            if d not in DEVICES:
                raise ValueError('Unknown device')
            if d not in self.config_sensors:
                return {'ok':True,'status':'ignored'},202
            end = data.get('window_end_ms')
            if type(end) is not int or end % STRIDE_MS:
                raise ValueError('Expected window_end_ms on the one-second epoch grid; update the client')
            now = time.time()*1000
            if end > now+1000 or now-end > 3000:
                LOG.info('DROP %s | window outside live time range | age=%+.0fms', d, now-end)
                return {'ok':True,'status':'stale'},202
            session = data['session']
            if not isinstance(session,str) or not session:
                raise ValueError('Missing session')
            streams = data['streams']
            if not isinstance(streams,dict) or set(streams)-set(MODALITIES):
                raise ValueError('Unexpected sensor streams')
            required = self.config_sensors[d]
            if not all(m in streams for m in required):
                raise ValueError(f'{d}: missing selected sensors')
            incoming = {}
            for m in required:
                x = np.asarray(streams[m],dtype=np.float64)
                if x.ndim != 2 or x.shape[1] != 4 or not 2 <= len(x) <= 1000 or not np.isfinite(x).all():
                    raise ValueError('Expected finite [epoch_ms,x,y,z] rows')
                if np.any(np.diff(x[:,0]) <= 0):
                    raise ValueError('Sensor timestamps must increase')
                if x[0,0] > end-2000 or x[-1,0] < end-20:
                    raise ValueError(f'{d}/{m}: incomplete window coverage')
                if x[0,0] < end-2500 or x[-1,0] > end+500:
                    raise ValueError(f'{d}/{m}: samples outside window margin')
                incoming[m] = x
            if self.anchor_end is None:
                self.anchor_end = end
            if end < self.anchor_end or (self.closed_end is not None and end <= self.closed_end):
                return {'ok':True,'status':'obsolete'},202
            # Retain at most three one-second slots; no continuous sensor history.
            self.newest_end = max(end,self.newest_end or end)
            cutoff = max(self.newest_end-2*STRIDE_MS, now-3000)
            self.discard_before(cutoff, 'incomplete/expired')
            if end < cutoff:
                return {'ok':True,'status':'obsolete'},202
            previous = self.sessions.get(d)
            if previous and previous != session:
                LOG.info('SESSION %s restarted',d)
                for slot in self.pending.values():
                    slot.pop(d,None)
                self.latest = None
            self.sessions[d] = session
            window_id = self.id_for(end)
            slot = self.pending.setdefault(end,{})
            if d in slot:
                return {'ok':True,'status':'duplicate'},202
            slot[d] = incoming
            LOG.info('RX #%d | %s | %s | newest_age=%+.0fms',window_id,d,
                     ' '.join(f'{m}={len(x)}' for m,x in incoming.items()),
                     received_ms-min(x[-1,0] for x in incoming.values()))
            LOG.info('BUFFER #%d | %d/%d devices | %s | pending=%d',window_id,len(slot),len(self.config_sensors),
                     ' | '.join(f'{dev}/{m}: {len(x)} samples ({np.ptp(x[:,0]):.0f}ms)' for dev,streams in slot.items() for m,x in streams.items()),len(self.pending))
            missing = [dev for dev in self.config_sensors if dev not in slot]
            if missing:
                LOG.info('WAIT #%d | missing=%s',window_id,', '.join(missing))
                return {'ok':True,'status':'waiting','window_id':window_id,'missing':missing},202
            # Prefer a complete live window over older incomplete windows.
            self.discard_before(end,'superseded by complete window')
            self.pending.pop(end)
            self.closed_end = end
            self.window_id = window_id
            tic = time.perf_counter()
            grid = end-2000+np.arange(WINDOW_SAMPLES)*20
            readings = {}
            for dev, modalities in self.config_sensors.items():
                arrays = []
                for m in modalities:
                    x = slot[dev][m]
                    t = x[:,0]
                    right = np.clip(np.searchsorted(t,grid),1,len(t)-1)
                    left = right-1
                    exact = (t[right]==grid) | (t[left]==grid)
                    if np.any((t[right]-t[left]>150)&~exact):
                        self.skipped += 1
                        LOG.info('SKIP #%d | %s/%s interpolation gap >150ms',window_id,dev,m)
                        return {'ok':True,'status':'skipped','window_id':window_id},202
                    arrays.append(np.column_stack([np.interp(grid,t,x[:,i]) for i in (1,2,3)]))
                readings[dev] = np.column_stack(arrays)
            interpolation_ms = (time.perf_counter()-tic)*1000
            LOG.info('ALIGN #%d | OK | %d samples per sensor',window_id,WINDOW_SAMPLES)
            predictions = self.predict_all(readings)
            processing_ms = (time.perf_counter()-tic)*1000
            latency_ms = time.time()*1000-(end-20)
            LOG.info('PRED #%d | %s | interpolation=%.2fms features+RF=%.2fms sample-to-result=%+.0fms',
                     window_id,' | '.join(f'{o}={p["prediction"]}' for o,p in predictions.items() if o in self.outputs),
                     interpolation_ms,processing_ms-interpolation_ms,latency_ms)
            result = {'ok':True,'status':'complete','window_id':window_id,'latency_ms':round(latency_ms,1),
                      'processing_ms':round(processing_ms,2),'model_group':self.group,'predictions':predictions,
                      'devices':list(self.config_sensors),'server_time_ms':int(time.time()*1000)}
            self.latest = result
            self.predictions += 1
            return result,200

    def id_for(self,end):
        return 1+(end-self.anchor_end)//STRIDE_MS

    def discard_before(self,cutoff,reason):
        for end in sorted(self.pending):
            if end >= cutoff:
                break
            slot = self.pending.pop(end)
            self.skipped += 1
            self.closed_end = max(end,self.closed_end or end)
            self.window_id = max(self.window_id,self.id_for(end))
            LOG.info('SKIP #%d | %s | missing=%s',self.id_for(end),reason,
                     ', '.join(d for d in self.config_sensors if d not in slot))

    def status(self):
        with self.lock:
            now = time.time()*1000
            self.discard_before(now-3000,'expired')
            return {**self.config(),'ok':True,'predictions':self.predictions,
                    'pending_windows':len(self.pending),
                    'buffered_samples':{f'#{self.id_for(end)}/{d}/{m}':len(x) for end,slot in self.pending.items() for d,streams in slot.items() for m,x in streams.items()},
                    'skipped_windows':self.skipped,'window_id':self.window_id,'last_result':self.latest,'server_time_ms':int(now)}

WEB_DIR = Path(__file__).resolve().parent

def default_models_dir():
    return WEB_DIR / 'models'

class Handler(BaseHTTPRequestHandler):
    def send_json(self, content, status=200):
        raw = json.dumps(content, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type','application/json; charset=utf-8')
        self.send_header('Cache-Control','no-store')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        route = urlsplit(self.path).path
        if route == '/status':
            return self.send_json(INFERENCE.status())
        if route in ('/', '/index.html'):
            path, content_type = WEB_DIR / 'index.html', 'text/html; charset=utf-8'
        elif route.startswith('/static/labels/'):
            name = unquote(route.removeprefix('/static/labels/'))
            folder = (WEB_DIR / 'labels').resolve()
            path = (folder / name).resolve()
            if not path.is_relative_to(folder) or path.suffix != '.png':
                return self.send_json({'ok':False,'error':'Not found'},404)
            content_type = 'image/png'
        else:
            return self.send_json({'ok':False,'error':'Not found'},404)
        if not path.is_file():
            return self.send_json({'ok':False,'error':'Not found'},404)
        raw = path.read_bytes()
        self.send_response(200)
        self.send_header('Content-Type',content_type)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Content-Type-Options','nosniff')
        self.send_header('Content-Length',str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path not in ('/stream', '/config'):
            self.send_json({'ok':False,'error':'Not found'},404)
            return
        try:
            length = int(self.headers.get('Content-Length','0'))
            if not (0 < length <= (4096 if self.path == '/config' else MAX_BODY)):
                self.send_json({'ok':False,'error':'Request body too large or empty'},413)
                return
            raw = self.rfile.read(length)
            received_ms = time.time()*1000
            payload = json.loads(raw)
            if self.path == '/config':
                self.send_json(INFERENCE.update_config(payload))
            else:
                response, status = INFERENCE.submit(payload, received_ms)
                self.send_json(response,status)
        except (ValueError, TypeError, KeyError) as exc:
            self.send_json({'ok':False,'error':str(exc)},400)
        except Exception as exc:
            print('INFERENCE ERROR:',repr(exc),flush=True)
            self.send_json({'ok':False,'error':'Inference failed; check server console'},500)

    def log_message(self, fmt, *args):
        if urlsplit(self.path).path not in ('/status','/stream'):
            super().log_message(fmt,*args)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s.%(msecs)03d %(message)s', datefmt='%H:%M:%S')
    p = argparse.ArgumentParser()
    p.add_argument('--models-dir', type=Path, default=default_models_dir())
    p.add_argument('--group')
    p.add_argument('--host',default='0.0.0.0')
    p.add_argument('--port',type=int,default=5000)
    args = p.parse_args()
    INFERENCE = Inference(args.models_dir,args.group)
    print(f'Indexed {len(INFERENCE.groups)} configurations, loaded one Flat model for {INFERENCE.group}; open http://localhost:{args.port}',flush=True)
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()
