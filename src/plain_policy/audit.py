"""Ordered held-out trajectory predictions, transition timing and quick plots."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm.auto import tqdm
from plain_policy.model import PlainPolicy,PolicyConfig
from plain_policy.data.libero import LiberoHDF5Dataset,collate_libero
from plain_policy.data.normalization import AffineNormalizer
from plain_policy.metrics import ActionMetrics


def transitions(predicted, target, tolerance=10):
    a=np.flatnonzero(np.diff(np.asarray(predicted)>0))+1
    b=np.flatnonzero(np.diff(np.asarray(target)>0))+1
    matches=[]; used=set()
    for step in b:
        candidates=[x for x in a if x not in used and abs(int(x)-int(step))<=tolerance
                    and (predicted[x]>0)==(target[step]>0)]
        if candidates:
            found=min(candidates,key=lambda x:abs(x-step)); used.add(found); matches.append(int(found-step))
    return {'signed_timing_error_steps':matches,'missed_switches':len(b)-len(matches),
            'extra_switches':len(a)-len(matches),'gt_switches':len(b),'pred_switches':len(a),
            'matching_tolerance_steps':tolerance}


def main():
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--output',required=True)
    p.add_argument('--device',default='cuda:0'); p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--task-ids',default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--max-batches',type=int,default=0,help='partial engineering check only')
    args=p.parse_args(); torch.set_num_threads(4)
    state=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    model=PlainPolicy(PolicyConfig(**state['config']),load_pretrained=False).to(args.device).eval()
    model.load_state_dict(state['model']); an=AffineNormalizer.from_state_dict(state['action_norm']); pn=AffineNormalizer.from_state_dict(state['proprio_norm'])
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True); summaries={}; meter=ActionMetrics()
    for path in tqdm(sorted(Path(state['args']['data_dir']).glob('*.hdf5')),desc='ordered offline audit'):
        ds=LiberoHDF5Dataset(path,horizon=model.config.horizon,observation_frames=model.config.frames,demo_ids=range(40,50))
        tid=state['tasks'].index(ds.language); trajectories={}
        if tid not in list(map(int,args.task_ids.split(','))): continue
        for i,batch in enumerate(DataLoader(ds,batch_size=args.batch_size,collate_fn=collate_libero,num_workers=2)):
            if args.max_batches and i>=args.max_batches: break
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=args.device.startswith('cuda')):
                pred=an.denormalize(model(batch.observation.rgb.to(args.device),pn.normalize(batch.observation.proprio.to(args.device)),torch.full((len(batch.actions),),tid,device=args.device))).float().cpu()
            meter.add(pred,batch.actions,torch.full((len(pred),),tid))
            for i,key in enumerate(batch.demo_key):
                trajectories.setdefault(key,[]).append((int(batch.timestep[i]),pred[i,0].numpy(),batch.actions[i,0].numpy()))
        for demo,rows in trajectories.items():
            rows.sort(key=lambda x:x[0]); predicted=np.stack([x[1] for x in rows]); target=np.stack([x[2] for x in rows])
            key=f'{tid}_{demo}'; np.savez_compressed(out/f'{key}.npz',timesteps=[x[0] for x in rows],predicted=predicted,target=target)
            summaries[key]=transitions(predicted[:,6],target[:,6])
    (out/'metrics.json').write_text(json.dumps({'partial':bool(args.max_batches),'actions':meter.compute(),'transitions':summaries},indent=2))


if __name__=='__main__': main()
