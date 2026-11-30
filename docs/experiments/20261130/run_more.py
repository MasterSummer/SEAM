#!/usr/bin/env python3
from __future__ import annotations
import json, os, re, subprocess, threading, time
from pathlib import Path
REPO=Path('/home/yiding/seam'); DATA=Path('/home/yiding/npu-kernelbench/data/kernel_generator'); KB=Path('/home/yiding/npu-kernelbench')
PYTHON='/home/yiding/npu-kernelbench/.venv/bin/python'
_s=Path('/home/yiding/seam/.opencode/opencode.jsonc').read_text(); _i=_s.find('"chuangzhi"'); KEY=re.search(r'"apiKey"\s*:\s*"([^"]+)"',_s[_i:]).group(1)
tasks=[(3,'level3','BatchMatmul'),(4,'level3','MatmulBothTrans'),(5,'level3','MatmulTransB'),(6,'level2','AdaptiveInstanceNormalization2DBackward'),(7,'level2','MoeInitRouting')]
root=Path(f'/opt/data/npu_kernelbench_runs/agent-5h-more-{time.strftime("%Y%m%d-%H%M%S")}'); root.mkdir(parents=True)
status=root/'status.tsv'; lock=threading.Lock()
def emit(*x):
 with lock:
  with status.open('a') as f: f.write('\t'.join(map(str,x))+'\n')
def worker(card,level,name):
 out=root/f'card{card}'/level/name; out.mkdir(parents=True,exist_ok=True)
 p=subprocess.run([PYTHON,str(REPO/'src/scripts/device_probe.py'),'--card',str(card),'--retries','3'],capture_output=True,text=True,timeout=240)
 emit('PROBE',card,level,name,'ok' if p.returncode==0 else 'fail')
 if p.returncode!=0: return
 env=os.environ.copy(); env['CHUANGZHI_KEY']=KEY; env['TMPDIR']='/home/yiding/tmp'; env['NPU_KB_INPUT_CPU']='1'; Path('/home/yiding/tmp').mkdir(exist_ok=True)
 cmd=['bash',str(REPO/'src/scripts/run_operator_agent.sh'),str(DATA/level/name),str(KB),
      '--target-soc','Ascend910B3','--device',str(card),'--task-budget','18000','--full-timeout','2400',
      '--provider','chuangzhi','--model','deepseek-v4-flash-0731','--base-url','https://apicz.boyuerichdata.com/v1',
      '--operator-output-dir',str(out),'--run-id',f'five-more-c{card}-{level}-{name.lower()}']
 emit('START',card,level,name,18000,time.strftime('%F %T')); st=time.time()
 try:
  with (out/'launcher.log').open('w') as log:
   q=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,timeout=18000+2400+1800)
  code=q.returncode
 except subprocess.TimeoutExpired: code=124
 emit('END',card,level,name,f'exit={code}',f'duration={int(time.time()-st)}s',time.strftime('%F %T'))
threads=[]
for card,level,name in tasks:
 t=threading.Thread(target=worker,args=(card,level,name),daemon=True); t.start(); threads.append(t)
for t in threads: t.join()
emit('DONE',time.strftime('%F %T')); print(root)
