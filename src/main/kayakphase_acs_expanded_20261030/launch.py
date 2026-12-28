"""Wait for sufficient free memory; launch one owned preflight or training job."""
import argparse,json,os,subprocess,time
from pathlib import Path
import yaml
ROOT=Path('/mnt/kayak-lab/SLIP/kayak');HERE=Path(__file__).resolve().parent
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--action',choices=['preflight','train'],required=True);ap.add_argument('--output',required=True);ap.add_argument('--log',required=True)
    args=ap.parse_args();p=yaml.safe_load((ROOT/'configs/kayakphase_acs_expanded_20261030/protocol.yaml').read_text())
    if args.action=='train':
        checked=json.loads((ROOT/'runs/20261030_kayakphase_acs_expanded_preflight_seed42/metrics.json').read_text())
        assert checked['status']=='passed' and checked['encoder_frozen_parameter_hash_unchanged']
    log=Path(args.log);log.parent.mkdir(parents=True,exist_ok=True);assert not log.exists()
    def event(row):
        with log.open('a') as f:f.write(json.dumps(row)+'\n')
        print(json.dumps(row),flush=True)
    while True:
        q=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
        rows=[[int(v.strip()) for v in line.split(',')] for line in q.stdout.splitlines()];chosen=max(rows,key=lambda x:x[1])
        if chosen[1]>=p['minimum_free_gpu_mib_before_start']+400:
            time.sleep(3)
            q2=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free,utilization.gpu','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
            rows2=[[int(v.strip()) for v in line.split(',')] for line in q2.stdout.splitlines()]
            if next(x for x in rows2 if x[0]==chosen[0])[1]>=p['minimum_free_gpu_mib_before_start']+400:break
        event({'event':'waiting_for_gpu_memory','time':time.time(),'required_free_mib_with_context_margin':p['minimum_free_gpu_mib_before_start']+400,'gpus':rows});time.sleep(30)
    cmd=['/mnt/kayak-lab/conda_envs/kayak/bin/python','-u',str(HERE/'runner.py'),'--action',args.action,'--output',args.output]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(chosen[0]),CUBLAS_WORKSPACE_CONFIG=':4096:8',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    event({'event':'launch','time':time.time(),'gpu':chosen,'command':cmd})
    result=subprocess.run(cmd,cwd=ROOT,env=env)
    event({'event':'exit','returncode':result.returncode,'time':time.time()})
    raise SystemExit(result.returncode)
if __name__=='__main__':main()
