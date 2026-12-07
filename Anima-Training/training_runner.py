import datetime, json, os, re, shutil, subprocess, sys
from pathlib import Path

root=Path(__file__).resolve().parent
app=root.parent/'ComfyUI-Local'/'ComfyUI_windows_portable'/'ComfyUI'
test='--test' in sys.argv
source_dataset=root/'scratch'/'test_dataset' if test else Path(os.environ.get('ANIMA_DATASET_DIR',str(root/'curated_style')))
name='test_only' if test else 'anima_lora_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
dataset=source_dataset if test else root/'runs'/name/'dataset'
output=root/'scratch'/'test_output' if test else app/'models'/'loras'
source_dataset.mkdir(parents=True,exist_ok=True); output.mkdir(parents=True,exist_ok=True)
images=[p for p in source_dataset.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.webp'}]
if not images:
 print(f'No images found in {source_dataset}. Add reference images and matching .txt captions first.',flush=True); sys.exit(2)
missing=[p.name for p in images if not p.with_suffix('.txt').is_file() or not p.with_suffix('.txt').read_text(encoding='utf-8-sig').strip()]
if missing:
 print('Each image needs a same-name, non-empty UTF-8 .txt caption. Missing:',', '.join(missing[:20]),flush=True); sys.exit(2)
if not test:
 dataset.mkdir(parents=True,exist_ok=False)
 for p in images:
  shutil.copy2(p,dataset/p.name)
  shutil.copy2(p.with_suffix('.txt'),dataset/p.with_suffix('.txt').name)
 print(f'Training snapshot: {dataset}',flush=True)
config=root/'scratch'/('test_dataset.toml' if test else 'dataset_config.toml')
config.write_text("[general]\ncaption_extension = '.txt'\nshuffle_caption = false\nkeep_tokens = 1\nenable_bucket = true\n\n[[datasets]]\nresolution = 1024\nbatch_size = 1\n\n[[datasets.subsets]]\nimage_dir = '"+str(dataset)+"'\nnum_repeats = 1\n",encoding='utf-8')
py=root/'python'/'python.exe'; scripts=root/'sd-scripts-main'
skip_blocks=int(os.environ.get('ANIMA_SKIP_BLOCKS','0' if test else '6'))
if not 0 <= skip_blocks <= 28: raise ValueError('ANIMA_SKIP_BLOCKS must be between 0 and 28.')
print(f'Gradient checkpoint blocks retained in VRAM: {skip_blocks}',flush=True)
cmd=[str(py),str(scripts/'anima_train_network.py'),
 '--pretrained_model_name_or_path',str(app/'models/diffusion_models/anima-base-v1.0.safetensors'),
 '--qwen3',str(app/'models/text_encoders/qwen_3_06b_base.safetensors'),
 '--vae',str(app/'models/vae/qwen_image_vae.safetensors'),
 '--dataset_config',str(config),'--output_dir',str(output),'--output_name',name,
 '--save_model_as','safetensors','--network_module','networks.lora_anima','--network_dim','8',
 '--network_train_unet_only','--learning_rate','0.0001','--optimizer_type','AdamW',
 '--lr_scheduler','constant','--timestep_sampling','sigmoid','--discrete_flow_shift','1.0',
 '--max_train_steps','2' if test else '300','--mixed_precision','fp16','--save_precision','fp16',
 '--gradient_checkpointing','--gradient_checkpointing_skip_blocks',str(skip_blocks),'--cache_latents_to_disk','--cache_text_encoder_outputs_to_disk',
 '--qwen_image_vae_2d','--max_data_loader_n_workers','0']
if not test: cmd += ['--save_every_n_steps','100']
env=os.environ.copy();env.update({'HF_HOME':str(root/'cache'/'huggingface'),'TEMP':str(root/'scratch'),'TMP':str(root/'scratch'),'PYTHONUTF8':'1','TOKENIZERS_PARALLELISM':'false'})
print(f'Training {len(images)} images. Output: {output / (name+".safetensors")}',flush=True)
res=subprocess.run(cmd,cwd=scripts,env=env)
print('Trainer exit code:',res.returncode,flush=True)
if res.returncode==0 and not test:
 import torch
 from safetensors.torch import load_file
 result=output/(name+'.safetensors')
 if not result.exists(): raise RuntimeError('Training finished but output LoRA was not found.')
 tensors=load_file(str(result),device='cpu')
 if any(not torch.isfinite(t).all().item() for t in tensors.values()): raise RuntimeError('Non-finite LoRA weights; do not use this checkpoint.')
 template=root.parent/'ComfyUI-Local'/'Anima-Turbo.json'
 graph=json.loads(template.read_text(encoding='utf-8'))
 nodes=graph['nodes']
 unet=next(n for n in nodes if n['id']==44)
 unet['widgets_values'][0]='anima-base-v1.0.safetensors'
 unet['outputs'][0]['links']=[86]
 sampler=next(n for n in nodes if n['id']==19)
 sampler['widgets_values']=[42,'randomize',30,4,'euler','simple',1]
 positive=next(n for n in nodes if n['id']==11)
 trigger_prefix = os.environ.get('ANIMA_TRIGGER_WORD', '').strip()
 positive['widgets_values'][0]=(f'{trigger_prefix}, ' if trigger_prefix else '')+'masterpiece, best quality, 1girl, solo, long silver hair, blue eyes, white dress, standing in a flower garden, sunlight, detailed background, anime illustration'
 for n in nodes:
  if n['id']==1:n['widgets_values']=['Anima-Style']
  if n['id']==49:n['widgets_values']=['Anima-Style-HD']
 nodes.append({'id':50,'type':'LoraLoaderModelOnly','pos':[350,40],'size':[280,84],'flags':{},'order':1,'mode':0,'inputs':[{'name':'model','type':'MODEL','link':86}],'outputs':[{'name':'MODEL','type':'MODEL','links':[79]}],'properties':{'Node name for S&R':'LoraLoaderModelOnly'},'widgets_values':[result.name,0.8]})
 for link in graph['links']:
  if link[0]==79: link[1]=50
 graph['links'].append([86,44,0,50,0,'MODEL']); graph['last_node_id']=50;graph['last_link_id']=86
 dest=app/'user/default/workflows'/('Anima-LoRA-'+name+'.json')
 dest.parent.mkdir(parents=True,exist_ok=True)
 dest.write_text(json.dumps(graph,ensure_ascii=False,indent=2),encoding='utf-8')
 print('LoRA checked. ComfyUI workflow:',dest,flush=True)
sys.exit(res.returncode)
