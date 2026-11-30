#!/usr/bin/env python3
from __future__ import annotations
import json, os, re, subprocess, threading, time
from pathlib import Path
REPO=Path('/home/yiding/seam'); DATA=Path('/home/yiding/npu-kernelbench/data/kernel_generator'); KB=Path('/home/yiding/npu-kernelbench')
PYTHON='/home/yiding/npu-kernelbench/.venv/bin/python'
_s=Path('/home/yiding/seam/.opencode/opencode.jsonc').read_text(); _i=_s.find('"chuangzhi"'); KEY=re.search(r'"apiKey"\s*:\s*"([^"]+)"',_s[_i:]).group(1)
allt=json.loads(Path('/home/yiding/opencode_home/work/agent-env-l4/tasks.json').read_text())
root=Path(f'/opt/data/npu_kernelbench_runs/agent-env-l4-{time.strftime("%Y%m%d-%H%M%S")}'); root.mkdir(parents=True)
status=root/'status.tsv'; lock=threading.Lock()
def emit(*x):
 with lock:
  with status.open('a') as f: f.write('\t'.join(map(str,x))+'\n')
by={i:[] for i in range(8)}
for i,t in enumerate(allt): by[i%8].append(t)
def worker(card,work):
 for level,name,_ in work:
  out=root/f'card{card}'/level/name; out.mkdir(parents=True,exist_ok=True)
  p=subprocess.run([PYTHON,str(REPO/'src/scripts/device_probe.py'),'--card',str(card),'--retries','3'],capture_output=True,text=True,timeout=240)
  emit('PROBE',card,level,name,'ok' if p.returncode==0 else 'fail')
  if p.returncode!=0: continue
  env=os.environ.copy(); env['CHUANGZHI_KEY']=KEY; env['TMPDIR']='/home/yiding/tmp'; env['NPU_KB_INPUT_CPU']='1'; Path('/home/yiding/tmp').mkdir(exist_ok=True)
  cmd=['bash',str(REPO/'src/scripts/run_operator_agent.sh'),str(DATA/level/name),str(KB),
       '--target-soc','Ascend910B3','--device',str(card),'--task-budget','10800','--full-timeout','2400',
       '--provider','chuangzhi','--model','deepseek-v4-flash-0731','--base-url','https://apicz.boyuerichdata.com/v1',
       '--operator-output-dir',str(out),'--run-id',f'envl4-c{card}-{level}-{name.lower()}']
  emit('START',card,level,name,0,time.strftime('%F %T')); st=time.time()
  try:
   with (out/'launcher.log').open('w') as log:
    q=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=10800+2400+1800)
   code=q.returncode
  except subprocess.TimeoutExpired: code=124
  emit('END',card,level,name,f'exit={code}',f'duration={int(time.time()-st)}s',time.strftime('%F %T'))
threads=[]
for c,w in by.items():
 t=threading.Thread(target=worker,args=(c,w),daemon=True); t.start(); threads.append(t)
for t in threads: t.join()
emit('DONE',time.strftime('%F %T')); print(root)
