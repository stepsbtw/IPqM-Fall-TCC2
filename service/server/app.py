#!/usr/bin/env python3
"""IPqM-Fall live inference server. Python stdlib HTTP + trained RF.

Run: python app.py --host 0.0.0.0 --port 5000 --models-dir models

POST /predict {"device":"chest","window_id":"<epoch end ms>",
               "samples":[[ax,ay,az,wx,wy,wz], ... rows]}
Each Android client posts timestamp-interpolated real IMU samples. The
server waits for ALL devices required by the model and fuses only matching
window_id values. It never substitutes missing sensor data in a model that
requires those sensors.
"""
import argparse
from itertools import combinations
import json
import math
import os
from collections import deque
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit, parse_qs

import joblib
import numpy as np

from features import DEVICES, FEATURE_SET

MAX_BODY = 2_000_000
ALLOWED_HZ = (25, 50, 100, 200)
ALLOWED_WINDOW_SECONDS = (1, 2, 3, 5, 10)


class Inference:
    """Model families selected by window geometry. All tasks evaluated together."""
    def __init__(self, models_dir, *, window_seconds=2, stride_ms=1000, threshold=0.5,
                 pending_ttl=12.0, required_devices=None, chest_acc_only=False):
        self.models_dir=Path(models_dir).resolve()
        self.lock=threading.RLock()
        self.model_lock=threading.RLock()
        self.available_models=self.scan_models()
        if not self.available_models:raise ValueError(f'No deployment model manifests found in {self.models_dir}')
        self.threshold=self.check_threshold(threshold)
        self.stride_ms=self.check_stride(stride_ms)
        self.pending_ttl=self.check_ttl(pending_ttl)
        self.pending={}
        self.latest=None
        self.predictions=0
        self.stream_events=deque(maxlen=180)
        self.stream_seq=0
        self.loaded={}
        self.activate(window_seconds, required_devices, chest_acc_only)

    @staticmethod
    def check_threshold(value):
        x=float(value)
        if not math.isfinite(x) or not 0<=x<=1:raise ValueError('threshold must be in [0,1]')
        return x
    @staticmethod
    def check_stride(value):
        x=int(value)
        if x not in (250,500,1000,2000,5000):raise ValueError('Invalid stride_ms')
        return x
    @staticmethod
    def check_ttl(value):
        x=float(value)
        if not math.isfinite(x) or not 1<=x<=120:raise ValueError('pending_ttl must be between 1 and 120')
        return x

    @staticmethod
    def canonical_devices(devices):
        if isinstance(devices, str):
            raise ValueError("Select a list of devices")
        devices=tuple(devices)
        if not devices or len(set(devices))!=len(devices) or any(d not in DEVICES for d in devices):
            raise ValueError("Select unique devices: chest, left, right")
        return tuple(d for d in DEVICES if d in devices)

    def family_dir(self, seconds, devices, chest_acc_only=False):
        seconds=float(seconds)
        if seconds not in (2,5):
            raise ValueError("Supported windows: 2 and 5 seconds")
        devices=self.canonical_devices(devices)
        if chest_acc_only and "chest" not in devices:raise ValueError("ACC-only chest requires chest")
        modality=("acc" if len(devices)==1 else "chest_acc") if chest_acc_only else "acc_gyro"
        return self.models_dir / "_".join(devices) / modality / str(int(seconds)) / "RF"

    def scan_models(self):
        from features import feature_names
        found=[]
        # Only canonical device/window/RF/task paths are recognized. Empty folders are fine.
        paths=[]
        for count in range(1,len(DEVICES)+1):
            for devices in combinations(DEVICES,count):
                for seconds in (2,5):
                    for chest_acc_only in ((False,True) if 'chest' in devices else (False,)):
                        family=self.family_dir(seconds,devices,chest_acc_only)
                        if family.is_dir():
                            for task_dir in sorted(family.iterdir()):
                                if task_dir.is_dir() and (task_dir/'manifest.json').is_file():
                                    paths.append((task_dir/'manifest.json',devices,seconds,chest_acc_only))
                                elif task_dir.is_dir() and (task_dir/'model.joblib').is_file():
                                    raise ValueError(f'Missing manifest: {task_dir}')
        for p, path_devices, path_seconds, chest_acc_only in paths:
            data=json.loads(p.read_text(encoding='utf-8'))
            model_path=p.parent/'model.joblib'
            if not model_path.is_file():raise ValueError(f'Missing model for {p}')
            if data.get('model')!='rf' or data.get('feature_set') != FEATURE_SET:
                raise ValueError(f'Unsupported model definition: {p}')
            devices=tuple(data['devices'])
            if devices != path_devices or float(data['window_seconds']) != path_seconds or data['task'] != p.parent.name:
                raise ValueError(f'Manifest does not match deployment path: {p}')
            if not devices or any(device not in DEVICES for device in devices) or len(set(devices)) != len(devices):
                raise ValueError(f'Unsupported device set for current Android streams: {p}')
            names=feature_names(data['feature_set'], devices, chest_acc_only)
            if chest_acc_only and any(name.startswith('chest_w') for name in data['selected_names']):
                raise ValueError(f'Chest gyro features not allowed: {p}')
            idx=data['selected_indices']
            if [names[i] for i in idx] != data['selected_names']:
                raise ValueError(f'Feature name/order incompatibility: {p}')
            if data['window_samples'] != round(data['window_seconds']*data['sample_rate_hz']):
                raise ValueError(f'Invalid window geometry: {p}')
            if float(data['sample_rate_hz']) != 50.0:
                raise ValueError('This Android setup expects 50 Hz model input')
            expected={d: (['acc'] if chest_acc_only and d=='chest' else ['acc','gyro']) for d in devices}
            if data.get('device_sensors', {d:data.get('sensors') for d in devices}) != expected:
                raise ValueError(f'Unsupported device set for current Android streams: {p}')
            group=f"{'_'.join(devices)}_{p.parent.parent.parent.parent.name}_{float(data['window_seconds']):g}s"
            found.append({'path':str(model_path),'manifest':data,
                          'task':data['task'],'group':group,'family_dir':str(p.parent.parent),
                          'window_seconds':data['window_seconds'],
                          'window_samples':data['window_samples'],
                          'hz':data['sample_rate_hz'],
                          'required_devices':list(devices),
                          'chest_acc_only':chest_acc_only,'features':len(idx),'name':f"{group}/{data['task']}"})
        return found

    def activate(self, seconds, required_devices=None, chest_acc_only=False):
        seconds=float(seconds)
        required_devices=self.canonical_devices(DEVICES if required_devices is None else required_devices)
        family=self.family_dir(seconds,required_devices,chest_acc_only)
        matching=[m for m in self.available_models if m['family_dir']==str(family)]
        if not matching:raise ValueError(f'No deployed models in {family.relative_to(self.models_dir)}')
        group=matching[0]['group']
        hz=matching[0]['hz'];n=matching[0]['window_samples']
        for m in matching:
            if m['hz']!=hz or m['window_samples']!=n:raise ValueError('Tasks have inconsistent window geometry')
        if group not in self.loaded:
            loaded={}
            for m in matching:
                model=joblib.load(m['path'])  # TRUSTED artifacts only
                manifest=m['manifest']
                if not hasattr(model,'predict_proba') or model.n_features_in_!=len(manifest['selected_indices']):
                    raise ValueError(f'Incompatible model: {m["name"]}')
                if list(map(str,model.classes_))!=list(map(str,manifest['model_classes'])):
                    raise ValueError(f'Class order mismatch: {m["name"]}')
                if m['task'] in loaded:raise ValueError('Duplicate task')
                loaded[m['task']]=(model,manifest)
            self.loaded[group]=loaded
        self.group=group
        self.models=self.loaded[group]
        self.hz=hz;self.n=n
        self.required=list(required_devices)
        self.chest_acc_only=chest_acc_only
        self.pending.clear()
        self.latest=None

    def config(self):
        with self.lock:
            return {'threshold':self.threshold,'stride_ms':self.stride_ms,
                    'pending_ttl':self.pending_ttl,'hz':self.hz,'window_seconds':self.n/self.hz,
                    'window_samples':self.n,'required_devices':list(self.required),
                    'model_group':self.group,'model_file':self.group,'chest_acc_only':self.chest_acc_only,
                    'tasks':sorted(self.models),
                    'available_models':[{'name':m['name'],'task':m['task'],'group':m['group'],
                                         'window_seconds':m['window_seconds'],'hz':m['hz'],
                                         'features':m['features'],'chest_acc_only':m['chest_acc_only'],'required_devices':m['required_devices']} for m in self.available_models]}

    def update_config(self,data):
        if not isinstance(data,dict) or not data:raise ValueError('Nonempty JSON object required')
        allowed={'threshold','stride_ms','pending_ttl','hz','window_seconds','required_devices','model_group','chest_acc_only'}
        if set(data)-allowed:raise ValueError(f'Unknown config settings: {sorted(set(data)-allowed)}')
        with self.model_lock:
            with self.lock:
                target_seconds=float(data.get('window_seconds',self.n/self.hz))
                if float(data.get('hz',self.hz))!=50.0:raise ValueError('Models are trained at 50 Hz; resample client readings to 50 Hz')
                required_devices=self.canonical_devices(data.get('required_devices',self.required))
                checked={key:validator(data.get(key,getattr(self,key))) for key,validator in
                         [('threshold',self.check_threshold),('stride_ms',self.check_stride),
                          ('pending_ttl',self.check_ttl)]}
                chest_acc_only=data.get('chest_acc_only',self.chest_acc_only if 'chest' in required_devices else False)
                if not isinstance(chest_acc_only,bool):raise ValueError('chest_acc_only must be boolean')
                changed=chest_acc_only != self.chest_acc_only or target_seconds != self.n/self.hz or list(required_devices) != self.required
                if changed:self.activate(target_seconds, required_devices,chest_acc_only)
                old_stride=self.stride_ms
                for key,val in checked.items():setattr(self,key,val)
                if changed or self.stride_ms!=old_stride:self.pending.clear()
                return {'ok':True,'config':self.config(),
                        'note':'Restart all device streams when window size or stride changes.'}

    def log_stream(self,event):
        self.stream_seq+=1
        self.stream_events.append({'seq':self.stream_seq,**event})

    def validate(self,data):
        if not isinstance(data,dict):raise ValueError('Expected JSON object')
        device=str(data.get('device','')).strip().lower()
        if device not in self.required:raise ValueError(f'device must be one of {self.required}')
        wid=str(data.get('window_id','')).strip()
        if not wid.isdigit() or not 10<=len(wid)<=16:raise ValueError('window_id must be epoch milliseconds')
        if 'hz' in data and float(data['hz'])!=self.hz:raise ValueError(f'Expected {self.hz} Hz')
        if 'window_samples' in data and int(data['window_samples'])!=self.n:raise ValueError(f'Expected {self.n} samples')
        raw=np.asarray(data.get('samples'),dtype=np.float32)
        width=3 if device=='chest' and self.chest_acc_only else 6
        if raw.shape!=(self.n,width) or not np.isfinite(raw).all():
            raise ValueError(f'Expected finite {self.n} x {width} sensor samples, got {raw.shape}')
        return device,wid,raw

    def predict_all(self,readings):
        from features import from_devices,extract_window
        from features import feature_names
        raw=from_devices(readings, self.required, self.chest_acc_only)
        features={}
        for _,manifest in self.models.values():
            fs=manifest['feature_set']
            if fs not in features:features[fs]=extract_window(raw,self.hz,fs,self.required,self.chest_acc_only)
        result={}
        for task,(model,manifest) in self.models.items():
            names=feature_names(manifest['feature_set'],self.required,self.chest_acc_only)
            x=features[manifest['feature_set']][[names.index(name) for name in manifest['selected_names']]].reshape(1,-1)
            probs=model.predict_proba(x)[0]
            labels=[str(c) for c in model.classes_]
            k=int(np.argmax(probs))
            result[task]={'prediction':labels[k], 'confidence':round(float(probs[k]),6),
                          'probabilities':{label:round(float(prob),6) for label,prob in zip(labels,probs)}}
        return result

    def submit_polar(self,data):
        """Receive real ACC for visualization without injecting nonexistent gyro into inference."""
        with self.model_lock, self.lock:
            if not isinstance(data,dict) or data.get('device') != 'chest' or data.get('source') != 'polar_h10':
                raise ValueError('Expected Polar H10 chest payload')
            if self.chest_acc_only:return self.submit(data)
            wid=str(data.get('window_id',''))
            if not wid.isdigit() or not 10<=len(wid)<=16 or int(wid)%self.stride_ms:
                raise ValueError('Invalid window_id')
            if float(data.get('hz',0))!=self.hz or int(data.get('window_samples',0))!=self.n:
                raise ValueError('Window geometry changed; restart stream')
            raw=np.asarray(data.get('samples'),dtype=np.float32)
            if raw.shape!=(self.n,3) or not np.isfinite(raw).all():
                raise ValueError(f'Expected finite {self.n} x 3 Polar ACC samples')
            step=max(1,int(math.ceil(self.n/250)))
            self.log_stream({'type':'samples','device':'chest','source':'polar_h10','window_id':wid,
                             'hz':self.hz,'window_samples':self.n,'step':step,'samples':raw[::step].round(5).tolist()})
            return {'ok':True,'status':'telemetry_only','samples':self.n,'window_id':wid},200

    def submit(self,data):
        with self.model_lock:
            device,wid,samples=self.validate(data)
            now=time.monotonic()
            with self.lock:
                if int(wid)%self.stride_ms!=0:
                    raise ValueError(f'window_id must align to stride_ms={self.stride_ms}')
                for k,v in list(self.pending.items()):
                    if now-v['time']>self.pending_ttl:del self.pending[k]
                item=self.pending.setdefault(wid,{'time':now,'data':{}})
                item['data'][device]=samples
                step=max(1,int(math.ceil(self.n/250)))
                self.log_stream({'type':'samples','device':device,'window_id':wid,'hz':self.hz,
                                 'window_samples':self.n,'step':step,'samples':samples[::step].round(5).tolist()})
                missing=[d for d in self.required if d not in item['data']]
                if missing:
                    return {'ok':True,'status':'waiting','window_id':wid,
                            'received':[d for d in self.required if d not in missing],'missing':missing},202
                readings=item['data'].copy()
                del self.pending[wid]
            task_results=self.predict_all(readings)
            fall=task_results.get('fall')
            fall_probability=fall['probabilities'].get('fall') if fall else None
            if fall_probability is not None:
                fall_decision='fall' if fall_probability>=self.threshold else 'non-fall'
                fall['thresholded_prediction']=fall_decision
                fall['confidence']=round(fall_probability if fall_decision=='fall' else 1-fall_probability,6)
            else:
                fall_decision=None
            result={'ok':True,'status':'complete','window_id':wid,'model_group':self.group,
                    'predictions':task_results,'prediction':fall_decision,
                    'fall_probability':fall_probability,'threshold':self.threshold,
                    'confidence':round(fall_probability if fall_decision=='fall' else 1-fall_probability,6)
                    if fall_probability is not None else None,
                    'devices':list(self.required),'hz':self.hz,'window_seconds':self.n/self.hz,
                    'server_time_ms':int(time.time()*1000)}
            with self.lock:
                self.latest=result;self.predictions+=1
                self.log_stream({'type':'prediction','window_id':wid,'prediction':fall_decision,
                                 'probability':fall_probability,'predictions':task_results})
            return result,200

    def status(self, since=0):
        with self.lock:
            return {'ok':True,'model_type':'RandomForestClassifier',
                    'model_file':self.group,'model_group':self.group,
                    'required_devices':list(self.required),'chest_acc_only':self.chest_acc_only,'hz':self.hz,'samples_per_device':self.n,
                    'features':max(len(m['selected_indices']) for _,m in self.models.values()),
                    'tasks':sorted(self.models),'predictions':self.predictions,
                    'pending_windows':len(self.pending),'threshold':self.threshold,
                    'stride_ms':self.stride_ms,'pending_ttl':self.pending_ttl,
                    'window_seconds':self.n/self.hz,
                    'available_models':self.config()['available_models'],
                    'last_result':self.latest,'seq':self.stream_seq,
                    'events':[e for e in self.stream_events if e['seq']>since],
                    'oldest_seq':self.stream_events[0]['seq'] if self.stream_events else self.stream_seq,
                    'server_time_ms':int(time.time()*1000)}


# Minimal local inference interface; no telemetry charts.
WEB_DIR = Path(__file__).parent
STATIC_FILES = {
    '/': ('index.html', 'text/html; charset=utf-8'),
    '/index.html': ('index.html', 'text/html; charset=utf-8'),
    '/static/labels/back_fall.png': ('labels/back_fall.png', 'image/png'),
    '/static/labels/crawling.png': ('labels/crawling.png', 'image/png'),
    '/static/labels/down_prone.png': ('labels/down_prone.png', 'image/png'),
    '/static/labels/down_supine.png': ('labels/down_supine.png', 'image/png'),
    '/static/labels/fall.png': ('labels/fall.png', 'image/png'),
    '/static/labels/front_fall.png': ('labels/front_fall.png', 'image/png'),
    '/static/labels/jumping.png': ('labels/jumping.png', 'image/png'),
    '/static/labels/kneeling.png': ('labels/kneeling.png', 'image/png'),
    '/static/labels/running.png': ('labels/running.png', 'image/png'),
    '/static/labels/sitting.png': ('labels/sitting.png', 'image/png'),
    '/static/labels/standing.png': ('labels/standing.png', 'image/png'),
    '/static/labels/sweeping.png': ('labels/sweeping.png', 'image/png'),
    '/static/labels/walking.png': ('labels/walking.png', 'image/png'),
}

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
        route = urlsplit(self.path)
        if route.path in STATIC_FILES:
            filename, content_type = STATIC_FILES[route.path]
            data = (WEB_DIR / filename).read_bytes()
            self.send_response(200)
            self.send_header('Content-Type', content_type)
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        elif route.path == '/status':
            try:
                since = int(parse_qs(route.query).get('since', ['0'])[0])
                if since < 0:
                    raise ValueError('since must be nonnegative')
                self.send_json(INFERENCE.status(since))
            except (TypeError, ValueError):
                self.send_json({'ok': False, 'error': 'Invalid since sequence'}, 400)
        else:
            self.send_json({'ok':False,'error':'Not found'},404)

    def do_POST(self):
        if self.path not in ('/predict', '/config', '/polar'):
            self.send_json({'ok':False,'error':'Not found'},404)
            return
        try:
            length = int(self.headers.get('Content-Length','0'))
            if not (0 < length <= (4096 if self.path == '/config' else MAX_BODY)):
                self.send_json({'ok':False,'error':'Request body too large or empty'},413)
                return
            payload = json.loads(self.rfile.read(length))
            if self.path == '/config':
                self.send_json(INFERENCE.update_config(payload))
            else:
                response, status = INFERENCE.submit_polar(payload) if self.path == '/polar' else INFERENCE.submit(payload)
                self.send_json(response,status)
        except (ValueError, TypeError, KeyError) as exc:
            self.send_json({'ok':False,'error':str(exc)},400)
        except Exception as exc:
            print('INFERENCE ERROR:',repr(exc),flush=True)
            self.send_json({'ok':False,'error':'Inference failed; check server console'},500)

    def log_message(self, fmt, *args):
        if urlsplit(self.path).path != '/status':
            super().log_message(fmt,*args)


if __name__ == '__main__':
    p=argparse.ArgumentParser(description='IPqM multitask RF inference + simple results page')
    p.add_argument('--models-dir',default=str(Path(__file__).with_name('models')))
    p.add_argument('--window-seconds',type=float,default=2.0,choices=(2.0,5.0))
    p.add_argument('--devices', nargs='+', choices=DEVICES, default=list(DEVICES))
    p.add_argument('--chest-acc-only',action='store_true')
    p.add_argument('--host',default='0.0.0.0')
    p.add_argument('--port',type=int,default=5000)
    p.add_argument('--threshold',type=float,default=0.5)
    p.add_argument('--stride-ms',type=int,default=1000)
    p.add_argument('--pending-ttl',type=float,default=12.)
    args=p.parse_args()
    INFERENCE=Inference(args.models_dir,window_seconds=args.window_seconds,
                        threshold=args.threshold,stride_ms=args.stride_ms,
                        pending_ttl=args.pending_ttl, required_devices=args.devices,chest_acc_only=args.chest_acc_only)
    print(f'Loaded {INFERENCE.group}: {sorted(INFERENCE.models)}; {INFERENCE.n} samples at {INFERENCE.hz} Hz',flush=True)
    print(f'Open http://localhost:{args.port}',flush=True)
    ThreadingHTTPServer((args.host,args.port),Handler).serve_forever()
