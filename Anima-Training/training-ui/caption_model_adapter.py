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
MODELS = {
    'qwen3vl8b': {'name':'Qwen3-VL-8B-Instruct Q4_K_M',
        'model': ROOT/'qwen3-vl-8b'/'Qwen3VL-8B-Instruct-Q4_K_M.gguf',
        'mmproj': ROOT/'qwen3-vl-8b'/'mmproj-Qwen3VL-8B-Instruct-F16.gguf',
        'profile':{'context':4096,'max_pixels':1048576,'min_image_tokens':1024,'max_image_tokens':1536,
                   'thinking':False,'thinking_budget':0}},
    'qwen35_9b': {'name':'Qwen3.5-9B Q4_K_M',
        'model': ROOT/'qwen3.5-9b'/'Qwen3.5-9B-Q4_K_M.gguf',
        'mmproj': ROOT/'qwen3.5-9b'/'mmproj-F16.gguf',
        'profile':{'context':4096,'max_pixels':1572864,'min_image_tokens':1024,'max_image_tokens':1536,
                   'thinking':True,'thinking_budget':512}},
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

def _prepare_gpu(own_job_id=None):
    """Free only an idle Comfy cache, wait briefly if prompt translator is yielding, then recheck GPU headroom."""
    assert_gpu_idle(own_job_id)
    try:
        _json_request('http://127.0.0.1:8188/free',{'unload_models':True,'free_memory':True},timeout=10)
    except URLError as exc:
        if not isinstance(exc.reason,ConnectionRefusedError):raise
    # If prompt-library Qwen translator was active when this job started, give its
    # watcher up to 12 seconds to detect our job on 8189 and release VRAM cleanly.
    wait_deadline=time.monotonic()+12.0
    while True:
        time.sleep(1.0)
        assert_gpu_idle(own_job_id)
        samples=[]
        for _ in range(3):
            response=subprocess.run(['nvidia-smi','--query-gpu=memory.used,utilization.gpu','--format=csv,noheader,nounits'],
                capture_output=True,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),timeout=5)
            if response.returncode:raise RuntimeError('Unable to check shared GPU headroom before loading caption model.')
            try:
                used,util=response.stdout.strip().splitlines()[0].split(',')
                samples.append((int(used),int(util)))
            except (ValueError,IndexError) as exc:raise RuntimeError('Unexpected NVIDIA GPU status output.') from exc
            time.sleep(.2)
        busy_util=all(util>65 for _,util in samples)
        high_mem=min(used for used,_ in samples)>2560
        if not busy_util and not high_mem and not _prompt_translator_running():
            break
        if own_job_id and time.monotonic()<wait_deadline and (_prompt_translator_running() or high_mem):
            continue
        if busy_util:
            raise GpuBusyError('GPU is busy outside the idle training/Comfy queues; caption model not started.')
        if high_mem:
            raise GpuBusyError('More than 2.5 GiB GPU memory remains occupied after freeing idle Comfy cache; caption model not started.')
        break
    assert_gpu_idle(own_job_id)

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
                 min_image_tokens=None,max_image_tokens=None,thinking=None,thinking_budget=None,vision_gpu=True):
        if model_key not in MODELS:raise ValueError('Unknown caption model')
        self.model_key=model_key;self.config=MODELS[model_key]
        profile=self.config['profile']
        self.port=int(port);self.context=int(profile['context'] if context is None else context)
        self.max_pixels=int(profile['max_pixels'] if max_pixels is None else max_pixels)
        self.own_job_id=own_job_id
        self.api_key=secrets.token_urlsafe(24)
        self.request_headers={'Authorization':'Bearer '+self.api_key}
        self.min_image_tokens=int(profile['min_image_tokens'] if min_image_tokens is None else min_image_tokens)
        self.max_image_tokens=int(profile['max_image_tokens'] if max_image_tokens is None else max_image_tokens)
        self.thinking=bool(profile['thinking'] if thinking is None else thinking)
        self.thinking_budget=int(profile['thinking_budget'] if thinking_budget is None else thinking_budget) if self.thinking else 0
        self.vision_gpu=bool(vision_gpu)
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
        _prepare_gpu(self.own_job_id)
        logs=ROOT/'runtime-logs';logs.mkdir(exist_ok=True)
        stem=f'{self.model_key}-{time.strftime("%Y%m%d_%H%M%S")}'
        self.stdout_path=logs/(stem+'.stdout.log');self.stderr_path=logs/(stem+'.stderr.log')
        self.handles=[self.stdout_path.open('wb'),self.stderr_path.open('wb')]
        args=[str(executable),'-m',str(self.config['model']),'--alias',self.model_key,'--mmproj',str(self.config['mmproj']),
              '--host','127.0.0.1','--port',str(self.port),'--api-key',self.api_key,'-ngl','99','-c',str(self.context),
              '-np','1','-b','128','-ub','64','-t','5','--flash-attn','off','--no-warmup','--no-context-shift',
              '--ctx-checkpoints','4',
              '--image-min-tokens',str(self.min_image_tokens),'--image-max-tokens',str(self.max_image_tokens),
              '--reasoning','on' if self.thinking else 'off','--reasoning-budget',str(self.thinking_budget)]
        if not self.vision_gpu:args.append('--no-mmproj-offload')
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
def run_model(model_key,images,prompt,max_tokens=512,json_schema=None,own_job_id=None):
    global _session
    if _session is None or _session.model_key!=model_key or _session.own_job_id!=own_job_id:
        close_model();_session=ModelSession(model_key,own_job_id=own_job_id)
    return _session.infer(images,prompt,max_tokens,json_schema)

def close_model():
    global _session
    if _session is not None:_session.close();_session=None

@contextmanager
def model_session(model_key,own_job_id=None):
    try:
        yield lambda images,prompt,max_tokens=512,json_schema=None:run_model(model_key,images,prompt,max_tokens,json_schema,own_job_id)
    finally:close_model()

atexit.register(close_model)
