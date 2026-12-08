"""Isolated loopback vision-model sessions; never writes source image/caption files."""
from __future__ import annotations
import base64
from contextlib import contextmanager
import io
import json
import math
import os
from pathlib import Path
import socket
import secrets
import subprocess
import threading
import time
import atexit
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent / 'caption-models'
DEFAULT_RUNTIME = ROOT / 'runtime' / 'llama-b12359-cuda12.4'


def resolve_runtime_dir() -> Path:
    env_override = os.environ.get('ANIMA_LLAMA_RUNTIME_DIR', '').strip()
    if env_override:
        return Path(env_override)
    if (DEFAULT_RUNTIME / 'llama-server.exe').is_file():
        return DEFAULT_RUNTIME
    runtime_parent = ROOT / 'runtime'
    if runtime_parent.is_dir():
        candidates = sorted(
            (p for p in runtime_parent.iterdir() if p.is_dir() and (p / 'llama-server.exe').is_file()),
            key=lambda p: p.name,
            reverse=True,
        )
        if candidates:
            return candidates[0]
        nested = sorted(runtime_parent.rglob('llama-server.exe'), key=lambda p: str(p), reverse=True)
        if nested:
            return nested[0].parent
    return DEFAULT_RUNTIME


RUNTIME = resolve_runtime_dir()
MEMORY_MODES = ('fast', 'safe', 'eco')
GPU_8GB_THRESHOLD_MIB = 8704
ECO_TARGET_WHOLE_GPU_MIB = 6420
TRAINING_UI_CONFIG = Path(__file__).resolve().parent / 'config.json'

MODELS = {
    'qwen3vl8b': {'name':'Qwen3-VL-8B-Instruct Q4_K_M',
        'model': ROOT/'qwen3-vl-8b'/'Qwen3VL-8B-Instruct-Q4_K_M.gguf',
        'mmproj': ROOT/'qwen3-vl-8b'/'mmproj-Qwen3VL-8B-Instruct-F16.gguf',
        'profile':{'context':4096,'max_pixels':1048576,'min_image_tokens':1024,'max_image_tokens':1536,
                   'thinking':False,'thinking_budget':0,
                   'total_layers':37,'per_layer_mib':138,'cuda_base_mib':1150,'cuda_base_vision_mib':2280,
                   'eco_max_ngl':25,'eco_max_vision_ngl':20,'eco_min_ngl':9,'full_vram_needed_mib':6400}},
    'qwen35_9b': {'name':'Qwen3.5-9B Q4_K_M',
        'model': ROOT/'qwen3.5-9b'/'Qwen3.5-9B-Q4_K_M.gguf',
        'mmproj': ROOT/'qwen3.5-9b'/'mmproj-F16.gguf',
        'profile':{'context':4096,'max_pixels':1572864,'min_image_tokens':1024,'max_image_tokens':1536,
                   'thinking':True,'thinking_budget':512,
                   'total_layers':33,'per_layer_mib':162,'cuda_base_mib':1180,'cuda_base_vision_mib':2380,
                   'eco_max_ngl':24,'eco_max_vision_ngl':18,'eco_min_ngl':9,'full_vram_needed_mib':7400}},
}

class GpuBusyError(RuntimeError):
    """A shared GPU task needs the card; abort the current review job safely."""
    code='gpu_busy'

def _json_request(url, value=None, timeout=300, headers=None):
    data = None if value is None else json.dumps(value, ensure_ascii=False).encode('utf-8')
    request_headers={'Content-Type':'application/json'} if data else {}
    if headers:request_headers.update(headers)
    request = Request(url,data=data,headers=request_headers)
    try:
        with urlopen(request,timeout=timeout) as response:
            payload=response.read()
            return json.loads(payload) if payload.strip() else {}
    except HTTPError as exc:
        body=exc.read().decode('utf-8','replace')[:2000]
        raise RuntimeError(f'Vision runtime HTTP {exc.code}: {body}') from exc

def assert_gpu_idle(own_job_id=None):
    for port in (8189,8188):
        route='/api/state' if port==8189 else '/queue'
        try: data=_json_request(f'http://127.0.0.1:{port}{route}',timeout=3)
        except URLError as exc:
            if isinstance(exc.reason,ConnectionRefusedError):continue
            raise
        if port==8189:
            job=data.get('job') or {}
            own_review=bool(own_job_id and job.get('id')==own_job_id and job.get('type')=='ai_review')
            if job.get('status') in {'running','starting','queued','cancelling'} and not own_review:
                raise GpuBusyError('Training workbench has an active task; vision model not started.')
        elif data.get('queue_running') or data.get('queue_pending'):
            raise GpuBusyError('ComfyUI has a queued or running task; vision model not started. '
                               f"Running={len(data.get('queue_running',[]))}, pending={len(data.get('queue_pending',[]))}.")

def _prompt_translator_running():
    try:
        health=_json_request('http://127.0.0.1:8191/api/health',timeout=1.5)
        return bool(isinstance(health,dict) and health.get('translating'))
    except (URLError,RuntimeError,TimeoutError,OSError):
        return False

def _gpu_status_samples(count=3, delay=0.2):
    samples = []
    sample_count = max(1, int(count))
    for idx in range(sample_count):
        response = subprocess.run(
            ['nvidia-smi', '--id=0', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
            timeout=5,
        )
        if response.returncode:
            raise RuntimeError('Unable to check shared GPU headroom before loading caption model.')
        try:
            used, total, util = (int(float(part.strip())) for part in response.stdout.strip().splitlines()[0].split(','))
            samples.append((used, total, util))
        except (ValueError, IndexError) as exc:
            raise RuntimeError('Unexpected NVIDIA GPU status output.') from exc
        if idx + 1 < sample_count and delay > 0:
            time.sleep(delay)
    return samples

def resolve_memory_mode(explicit_mode=None, total_mib=None):
    if isinstance(explicit_mode, str) and explicit_mode.strip().lower() in MEMORY_MODES:
        return explicit_mode.strip().lower()
    env_mode = os.environ.get('ANIMA_MEMORY_MODE', '').strip().lower()
    if env_mode in MEMORY_MODES:
        return env_mode
    try:
        if TRAINING_UI_CONFIG.is_file():
            cfg = json.loads(TRAINING_UI_CONFIG.read_text(encoding='utf-8-sig'))
            if isinstance(cfg, dict):
                settings = cfg.get('settings')
                if isinstance(settings, dict):
                    cfg_mode = settings.get('memory_mode')
                    if isinstance(cfg_mode, str) and cfg_mode.strip().lower() in MEMORY_MODES:
                        return cfg_mode.strip().lower()
    except (OSError, ValueError, TypeError):
        pass
    if total_mib is not None and total_mib <= GPU_8GB_THRESHOLD_MIB:
        return 'eco'
    return 'fast'

def compute_runtime_plan(
    model_key,
    *,
    memory_mode=None,
    used_mib=1300,
    total_mib=None,
    requested_context=None,
    requested_vision_gpu=True,
    explicit_gpu_layers=None,
):
    if model_key not in MODELS:
        raise ValueError('Unknown caption model')
    profile = MODELS[model_key]['profile']
    base_context = int(profile['context'] if requested_context is None else requested_context)
    resolved_mode = resolve_memory_mode(memory_mode, total_mib)
    free_mib = (total_mib - used_mib) if (total_mib is not None and used_mib is not None) else None
    eco_active = bool(
        resolved_mode == 'eco'
        or (free_mib is not None and free_mib < profile['full_vram_needed_mib'])
    )
    if not eco_active:
        gpu_layers = 99 if explicit_gpu_layers is None else int(explicit_gpu_layers)
        vision_gpu = bool(requested_vision_gpu)
        context = base_context
        batch, ubatch = 128, 64
        threads = 5
        max_pixels = int(profile['max_pixels'])
        min_image_tokens = int(profile['min_image_tokens'])
        max_image_tokens = int(profile['max_image_tokens'])
    else:
        context = min(base_context, 3072)
        batch, ubatch = 96, 48
        threads = min(8, max(5, (os.cpu_count() or 8) // 2))
        max_pixels = min(int(profile['max_pixels']), 1048576)
        min_image_tokens = min(int(profile['min_image_tokens']), 768)
        max_image_tokens = min(int(profile['max_image_tokens']), 1024)
        ceiling_mib = (
            ECO_TARGET_WHOLE_GPU_MIB
            if total_mib is None
            else min(ECO_TARGET_WHOLE_GPU_MIB, max(3800, int(total_mib) - 1550))
        )
        effective_used = 1350 if used_mib is None else int(used_mib)
        budget_mib = max(2400, ceiling_mib - effective_used)
        # Keep mmproj vision tower on GPU (~0.8s encode vs ~126s on CPU!) whenever
        # headroom comfortably accommodates GPU mmproj + >= eco_min_ngl LLM layers.
        min_vision_budget = profile['cuda_base_vision_mib'] + profile['eco_min_ngl'] * profile['per_layer_mib']
        vision_gpu = bool(requested_vision_gpu) and (budget_mib >= min_vision_budget)
        base_mib = profile['cuda_base_vision_mib'] if vision_gpu else profile['cuda_base_mib']
        max_ngl = profile['eco_max_vision_ngl'] if vision_gpu else profile['eco_max_ngl']
        raw_ngl = int((budget_mib - base_mib) // profile['per_layer_mib'])
        gpu_layers = (
            max(profile['eco_min_ngl'], min(max_ngl, raw_ngl))
            if explicit_gpu_layers is None
            else int(explicit_gpu_layers)
        )
    return {
        'memory_mode': resolved_mode,
        'eco_active': eco_active,
        'gpu_layers': int(gpu_layers),
        'vision_gpu': bool(vision_gpu),
        'context': int(context),
        'batch': int(batch),
        'ubatch': int(ubatch),
        'threads': int(threads),
        'max_pixels': int(max_pixels),
        'min_image_tokens': int(min_image_tokens),
        'max_image_tokens': int(max_image_tokens),
    }

def _prepare_gpu(own_job_id=None, memory_mode=None):
    """Free only an idle Comfy cache, wait briefly if prompt translator is yielding, then recheck GPU headroom."""
    assert_gpu_idle(own_job_id)
    try:
        _json_request('http://127.0.0.1:8188/free',{'unload_models':True,'free_memory':True},timeout=10)
    except URLError as exc:
        if not isinstance(exc.reason,ConnectionRefusedError):raise
    # If prompt-library Qwen translator was active when this job started, give its
    # watcher up to 12 seconds to detect our job on 8189 and release VRAM cleanly.
    wait_deadline=time.monotonic()+12.0
    min_used=1300
    total=None
    while True:
        time.sleep(1.0)
        assert_gpu_idle(own_job_id)
        samples=_gpu_status_samples()
        min_used=min(used for used,_,_ in samples)
        total=samples[-1][1]
        busy_util=all(util>65 for _,_,util in samples)
        use_eco=(resolve_memory_mode(memory_mode,total)=='eco')
        max_baseline_mib=max(2560,min(3400,total-3200)) if use_eco else 2560
        high_mem=min_used>max_baseline_mib
        translator_running=_prompt_translator_running()
        if not busy_util and not high_mem and not translator_running:
            break
        if time.monotonic()<wait_deadline and (translator_running or (own_job_id and high_mem)):
            continue
        if busy_util:
            raise GpuBusyError('GPU is busy outside the idle training/Comfy queues; caption model not started.')
        if high_mem:
            raise GpuBusyError(
                f'More than {max_baseline_mib / 1024:.1f} GiB GPU memory remains occupied after freeing idle Comfy cache; caption model not started.'
            )
        break
    assert_gpu_idle(own_job_id)
    return min_used, total

def _data_uri(source,max_pixels=1024*1024):
    from PIL import Image, ImageOps
    if isinstance(source,(str,Path)):
        with Image.open(source) as opened:image=ImageOps.exif_transpose(opened).copy()
    elif hasattr(source,'copy'):
        image=ImageOps.exif_transpose(source).copy()
    else:raise TypeError('images must contain filesystem paths or PIL images')
    if 'A' in image.getbands() or 'transparency' in image.info:
        rgba=image.convert('RGBA');matte=Image.new('RGBA',rgba.size,'white')
        image=Image.alpha_composite(matte,rgba).convert('RGB')
    else:image=image.convert('RGB')
    if image.width*image.height>max_pixels:
        scale=math.sqrt(max_pixels/(image.width*image.height))
        image=image.resize((max(1,int(image.width*scale)),max(1,int(image.height*scale))),Image.Resampling.LANCZOS)
    size=image.size
    output=io.BytesIO();image.save(output,format='PNG');image.close()
    return 'data:image/png;base64,'+base64.b64encode(output.getvalue()).decode('ascii'),size

class ModelSession:
    def __init__(self,model_key,port=8192,context=None,max_pixels=None,own_job_id=None,
                 min_image_tokens=None,max_image_tokens=None,thinking=None,thinking_budget=None,
                 vision_gpu=True,memory_mode=None,gpu_layers=None):
        if model_key not in MODELS:raise ValueError('Unknown caption model')
        self.model_key=model_key;self.config=MODELS[model_key]
        profile=self.config['profile']
        self.port=int(port);self.context=int(profile['context'] if context is None else context)
        self.requested_context=self.context
        self.max_pixels=int(profile['max_pixels'] if max_pixels is None else max_pixels)
        self.explicit_max_pixels=max_pixels is not None
        self.own_job_id=own_job_id
        self.api_key=secrets.token_urlsafe(24)
        self.request_headers={'Authorization':'Bearer '+self.api_key}
        self.min_image_tokens=int(profile['min_image_tokens'] if min_image_tokens is None else min_image_tokens)
        self.max_image_tokens=int(profile['max_image_tokens'] if max_image_tokens is None else max_image_tokens)
        self.explicit_image_tokens=(min_image_tokens is not None or max_image_tokens is not None)
        self.thinking=bool(profile['thinking'] if thinking is None else thinking)
        self.thinking_budget=int(profile['thinking_budget'] if thinking_budget is None else thinking_budget) if self.thinking else 0
        self.vision_gpu=bool(vision_gpu)
        self.requested_vision_gpu=bool(vision_gpu)
        self.memory_mode=memory_mode
        self.explicit_gpu_layers=None if gpu_layers is None else int(gpu_layers)
        self.runtime_plan=None
        self.process=None;self.handles=[];self.lock=threading.Lock();self.load_seconds=None
        self.monitor_stop=threading.Event();self.monitor_thread=None;self.interruption=''
        self.endpoint=f'http://127.0.0.1:{self.port}'
    def _watch_gpu(self,owned_process):
        while not self.monitor_stop.wait(0.8):
            try:assert_gpu_idle(self.own_job_id)
            except Exception as exc:
                if self.monitor_stop.is_set():return
                self.interruption=str(exc)
                try:
                    if owned_process.poll() is None:owned_process.terminate()
                except OSError:pass
                return
    def _check_interruption(self):
        if self.interruption:raise GpuBusyError('Caption runtime yielded GPU to another task: '+self.interruption)
    def start(self):
        self._check_interruption()
        if self.process is not None and self.process.poll() is None:return self
        assert_gpu_idle(self.own_job_id)
        runtime_dir=resolve_runtime_dir()
        executable=runtime_dir/'llama-server.exe'
        for path in (executable,self.config['model'],self.config['mmproj']):
            if not path.is_file():raise FileNotFoundError(f'Caption model component missing: {path}')
        with socket.socket() as probe:
            try:probe.bind(('127.0.0.1',self.port))
            except OSError as exc:raise RuntimeError(f'Port {self.port} is already in use; no process was stopped.') from exc
        prepared=_prepare_gpu(self.own_job_id,memory_mode=self.memory_mode)
        used_mib,total_mib=prepared if (isinstance(prepared,tuple) and len(prepared)==2) else (1300,None)
        plan=compute_runtime_plan(
            self.model_key,
            memory_mode=self.memory_mode,
            used_mib=used_mib,
            total_mib=total_mib,
            requested_context=self.requested_context,
            requested_vision_gpu=self.requested_vision_gpu,
            explicit_gpu_layers=self.explicit_gpu_layers,
        )
        self.runtime_plan=plan
        self.context=plan['context']
        self.vision_gpu=plan['vision_gpu']
        if plan['eco_active']:
            if not self.explicit_max_pixels:
                self.max_pixels=min(self.max_pixels,plan['max_pixels'])
            if not self.explicit_image_tokens:
                self.min_image_tokens=min(self.min_image_tokens,plan['min_image_tokens'])
                self.max_image_tokens=min(self.max_image_tokens,plan['max_image_tokens'])
        logs=ROOT/'runtime-logs';logs.mkdir(exist_ok=True)
        stem=f'{self.model_key}-{time.strftime("%Y%m%d_%H%M%S")}'
        self.stdout_path=logs/(stem+'.stdout.log');self.stderr_path=logs/(stem+'.stderr.log')
        self.handles=[self.stdout_path.open('wb'),self.stderr_path.open('wb')]
        args=[str(executable),'-m',str(self.config['model']),'--alias',self.model_key,'--mmproj',str(self.config['mmproj']),
              '--host','127.0.0.1','--port',str(self.port),'--api-key',self.api_key,
              '-ngl',str(plan['gpu_layers']),'-c',str(plan['context']),
              '-np','1','-b',str(plan['batch']),'-ub',str(plan['ubatch']),'-t',str(plan['threads']),
              '--flash-attn','off','--no-warmup','--no-context-shift',
              '--ctx-checkpoints','4',
              '--image-min-tokens',str(self.min_image_tokens),'--image-max-tokens',str(self.max_image_tokens),
              '--reasoning','on' if self.thinking else 'off','--reasoning-budget',str(self.thinking_budget)]
        if not plan['vision_gpu']:args.append('--no-mmproj-offload')
        started=time.perf_counter()
        self.process=subprocess.Popen(args,cwd=runtime_dir,stdin=subprocess.DEVNULL,
            stdout=self.handles[0],stderr=self.handles[1],creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        self.monitor_stop.clear()
        self.monitor_thread=threading.Thread(target=self._watch_gpu,args=(self.process,),daemon=True)
        self.monitor_thread.start()
        try:
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                self._check_interruption()
                if self.process.poll() is not None:
                    tail=self.stderr_path.read_text(encoding='utf-8',errors='replace')[-2500:]
                    raise RuntimeError('Vision runtime exited while loading: '+tail)
                try:
                    if _json_request(self.endpoint+'/health',timeout=2,headers=self.request_headers).get('status')=='ok':
                        self.load_seconds=round(time.perf_counter()-started,3);return self
                except (URLError,RuntimeError,TimeoutError):pass
                time.sleep(.5)
            raise TimeoutError('Vision runtime did not become ready within 180 seconds')
        except BaseException:self.close();raise
    def infer(self,images,prompt,max_tokens=512,json_schema=None):
        if not isinstance(prompt,str) or not prompt.strip():raise ValueError('Prompt is required')
        if not isinstance(images,(list,tuple)):raise TypeError('images must be a list or tuple')
        if len(images)>2:raise ValueError('At most two images are accepted per request')
        if not 1<=int(max_tokens)<=2048:raise ValueError('Final-answer token budget must be between 1 and 2048')
        with self.lock:
            self._check_interruption()
            assert_gpu_idle(self.own_job_id)
            self.start()
            content=[];sizes=[]
            for source in images:
                uri,size=_data_uri(source,self.max_pixels);sizes.append(size)
                content.append({'type':'image_url','image_url':{'url':uri}})
            content.append({'type':'text','text':prompt})
            body={'model':self.model_key,'messages':[{'role':'user','content':content}],
                  'max_tokens':int(max_tokens)+self.thinking_budget,'temperature':0,'seed':42,'top_p':1,
                  'stream':False,'chat_template_kwargs':{'enable_thinking':self.thinking}}
            if json_schema is not None:
                body['response_format']={'type':'json_schema','json_schema':{'name':'caption','strict':True,'schema':json_schema}}
            started=time.perf_counter()
            try:
                response=_json_request(self.endpoint+'/v1/chat/completions',body,timeout=600,headers=self.request_headers)
            except Exception:
                self._check_interruption()
                raise
            self._check_interruption()
            choice=response.get('choices',[{}])[0]
            message=choice.get('message',{})
            return {'text':message.get('content',''),'reasoning':message.get('reasoning_content',''),
                    'finish_reason':choice.get('finish_reason'),
                    'metrics':{'model_key':self.model_key,'model_name':self.config['name'],
                               'seconds':round(time.perf_counter()-started,3),'load_seconds':self.load_seconds,
                               'image_sizes':sizes,'usage':response.get('usage',{}),'timings':response.get('timings',{}),
                               'runtime_pid':self.process.pid,'context':self.context,'max_pixels':self.max_pixels,
                               'min_image_tokens':self.min_image_tokens,'max_image_tokens':self.max_image_tokens,
                               'thinking':self.thinking,'thinking_budget':self.thinking_budget,
                               'memory_mode':(self.runtime_plan or {}).get('memory_mode'),
                               'eco_active':(self.runtime_plan or {}).get('eco_active',False),
                               'gpu_layers':(self.runtime_plan or {}).get('gpu_layers'),
                               'final_answer_budget':int(max_tokens),'request_completion_budget':int(max_tokens)+self.thinking_budget}}
    def close(self):
        self.monitor_stop.set()
        if self.monitor_thread is not None:
            self.monitor_thread.join(timeout=4)
            self.monitor_thread=None
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
                try:self.process.wait(timeout=10)
                except subprocess.TimeoutExpired:self.process.kill();self.process.wait(timeout=5)
            self.process=None
        for handle in self.handles:handle.close()
        self.handles=[]
    def __enter__(self):return self.start()
    def __exit__(self,*args):self.close()

_session=None
def run_model(model_key,images,prompt,max_tokens=512,json_schema=None,own_job_id=None,memory_mode=None):
    global _session
    if (_session is None or _session.model_key!=model_key or _session.own_job_id!=own_job_id
            or _session.memory_mode!=memory_mode):
        close_model();_session=ModelSession(model_key,own_job_id=own_job_id,memory_mode=memory_mode)
    return _session.infer(images,prompt,max_tokens,json_schema)

def close_model():
    global _session
    if _session is not None:_session.close();_session=None

@contextmanager
def model_session(model_key,own_job_id=None,memory_mode=None,**kwargs):
    global _session
    close_model()
    session=ModelSession(model_key,own_job_id=own_job_id,memory_mode=memory_mode,**kwargs)
    _session=session
    def _infer(images,prompt,max_tokens=512,json_schema=None):
        return session.infer(images,prompt,max_tokens,json_schema)
    _infer.session=session
    try:
        yield _infer
    finally:close_model()

atexit.register(close_model)
