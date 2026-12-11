"""Epoch-based LIBERO training with complete resumable state."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import random
import time
import subprocess
import sys
import gc
from datetime import timedelta
import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, WeightedRandomSampler
from tqdm.auto import tqdm
from plain_policy.model import PlainPolicy, PolicyConfig, PREPROCESSING
from plain_policy.data.libero import LiberoHDF5Dataset, collate_libero
from plain_policy.data.normalization import AffineNormalizer
from plain_policy.losses import action_regression_loss
from plain_policy.metrics import ActionMetrics


def atomic_save(payload, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_suffix(path.suffix+'.tmp')
    torch.save(payload,temporary); os.replace(temporary,path)


def evaluation_checkpoint(checkpoint):
    """Retain all inference/provenance fields; keep resumable state in last/best."""
    training_keys={'optimizer','scheduler','rng','sampler_rng','python_rng','numpy_rng','cuda_rng','cuda_rngs'}
    return {**{k:v for k,v in checkpoint.items() if k not in training_keys},
            'checkpoint_role':'evaluation_only'}


def prepare_rollout_device(device):
    """Keep live training state, release unused allocator blocks before child inference."""
    if device.type != 'cuda': return
    torch.cuda.synchronize(device)
    before=torch.cuda.memory_reserved(device)
    gc.collect()
    with torch.cuda.device(device): torch.cuda.empty_cache()
    print(f'Rollout handoff: CUDA reserved {before/1e9:.2f} -> '
          f'{torch.cuda.memory_reserved(device)/1e9:.2f} GB; live '
          f'{torch.cuda.memory_allocated(device)/1e9:.2f} GB',flush=True)


def augment(rgb):
    # Shared geometry/color across a camera's history, independent per sample/view.
    b,t,v,c,h,w=rgb.shape
    x=rgb.permute(0,2,1,3,4,5).reshape(b*v,t*c,h,w).float()
    padding=max(1,round(h/32))
    x=torch.nn.functional.pad(x,(padding,padding,padding,padding),mode='replicate')
    offsets=torch.randint(2*padding+1,(b*v,2),device=x.device)
    rows=torch.arange(h,device=x.device)[None,:,None]+offsets[:,0,None,None]
    cols=torch.arange(w,device=x.device)[None,None,:]+offsets[:,1,None,None]
    indices=(rows*(w+2*padding)+cols).reshape(b*v,1,h*w).expand(-1,t*c,-1)
    x=x.flatten(2).gather(2,indices).reshape(b*v,t*c,h,w)
    x=x.reshape(b,v,t,c,h,w)
    gain=torch.empty(b,v,1,1,1,1,device=x.device).uniform_(.9,1.1)
    shift=torch.empty(b,v,1,1,1,1,device=x.device).uniform_(-10,10)
    return (x*gain+shift).clamp(0,255).permute(0,2,1,3,4,5)


def accumulation_weight(loader,index,accum,limit,batch_samples):
    group_start=(index//accum)*accum
    group_size=min(accum,limit-group_start)
    samples=min(len(loader.sampler)-group_start*loader.batch_size,group_size*loader.batch_size)
    return batch_samples/samples


def fit_normalizers(paths, demos):
    import h5py
    actions=[]; states=[]
    for path in paths:
        with h5py.File(path,'r') as f:
            for i in (demos[str(path)] if isinstance(demos,dict) else demos):
                d=f[f'data/demo_{i}']
                actions.append(torch.tensor(d['actions'][:]))
                states.append(torch.cat([torch.tensor(d['obs/ee_states'][:]),torch.tensor(d['obs/gripper_states'][:])],-1))
    return AffineNormalizer.fit(torch.cat(actions)),AffineNormalizer.fit(torch.cat(states))


def main():
    from plain_policy.suites import MAX_STEPS,checkpoint_suite
    from plain_policy.selection import screen_counts,screen_improves
    p=argparse.ArgumentParser()
    p.add_argument('--suite',choices=tuple(MAX_STEPS),default='libero_object')
    p.add_argument('--min-validation-demos',type=int,default=1,
                   help='reserve at least this many episodes per task; train on at most the first 40')
    p.add_argument('--data-dir',required=True); p.add_argument('--output',required=True)
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch-size',type=int,default=64)
    p.add_argument('--effective-batch',type=int,default=256); p.add_argument('--workers',type=int,default=8)
    p.add_argument('--seed',type=int,default=2); p.add_argument('--device',default='cuda:0')
    p.add_argument('--resume'); p.add_argument('--no-pretrained',action='store_true')
    p.add_argument('--small',action='store_true',help='engineering tests only')
    p.add_argument('--image-size',type=int,default=128)
    p.add_argument('--render-size',type=int,default=None)
    p.add_argument('--observation-frames',type=int,default=2)
    p.add_argument('--separate-camera-encoders',action='store_true')
    p.add_argument('--rollout-render-mode',choices=('visual-only','legacy'),default='visual-only')
    p.add_argument('--max-batches',type=int,default=0,help='smoke only, not an experiment')
    p.add_argument('--no-augment',action='store_true')
    p.add_argument('--rollout-every',type=int,default=20,help='0 disables; default evaluates all ten tasks at five init states')
    p.add_argument('--rollout-workers',type=int,default=8)
    p.add_argument('--stop-after-epoch',type=int,default=0,help='clean interruption for resume validation; does not change scheduler budget')
    p.add_argument('--baseline-rollout',help='completed five-init screen for the resume checkpoint, used as the initial best score')
    p.add_argument('--evaluation-only-snapshots',action='store_true',
                   help='periodic epoch files omit optimizer/RNG; last.pt and best_rollout.pt remain fully resumable')
    args=p.parse_args()
    if args.epochs<1 or args.batch_size<1 or args.effective_batch<1 or args.workers<0 or args.min_validation_demos<1:
        raise ValueError('invalid training budget or loader configuration')
    distributed=int(os.environ.get('WORLD_SIZE','1'))>1
    rank=int(os.environ.get('RANK','0')); world=int(os.environ.get('WORLD_SIZE','1'))
    if distributed:
        torch.distributed.init_process_group('nccl',timeout=timedelta(hours=6))
        local=int(os.environ['LOCAL_RANK']); torch.cuda.set_device(local); args.device=f'cuda:{local}'
    if args.effective_batch%(args.batch_size*world): raise ValueError('effective batch must be divisible by physical batch times world size')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    if (out/'last.pt').exists() and not args.resume: raise ValueError('output contains checkpoint; use --resume')
    torch.set_num_threads(4); random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    device=torch.device(args.device)
    print(f'Loading {args.suite} metadata on {device}, rank={rank}/{world}',flush=True)
    paths=sorted(Path(args.data_dir).glob('*.hdf5'))
    if len(paths)!=10: raise ValueError('each supported suite requires exactly ten HDF5 task files')
    conversion=Path(args.data_dir)/'conversion_manifest.json'
    if conversion.exists() and json.loads(conversion.read_text()).get('suite','libero_object')!=args.suite:
        raise ValueError('dataset manifest suite differs from requested training suite')
    languages=[LiberoHDF5Dataset(x,demo_ids=[0]).language for x in paths]
    architecture=dict(image_size=args.image_size,frames=args.observation_frames,render_size=args.render_size,
                      separate_camera_encoders=args.separate_camera_encoders)
    config=PolicyConfig(pretrained=not args.no_pretrained,**architecture)
    if args.small: config=PolicyConfig(width=64,layers=1,heads=4,ff_dim=128,pretrained=False,**architecture)
    state=torch.load(args.resume,map_location='cpu',weights_only=False) if args.resume else None
    if state:
        if state.get('checkpoint_role')=='evaluation_only':
            raise ValueError('evaluation-only snapshot cannot resume training; use last.pt or best_rollout.pt')
        if checkpoint_suite(state)!=args.suite:raise ValueError('resume changed suite')
        if state['args'].get('min_validation_demos',1)!=args.min_validation_demos:
            raise ValueError('resume changed validation split')
        if state['tasks']!=languages or state['args']['effective_batch']!=args.effective_batch or state['args']['epochs']!=args.epochs or state.get('world_size',1)!=world:
            raise ValueError('resume must preserve task mapping, effective batch and schedule budget')
        for key in ('batch_size','seed','no_augment','max_batches'):
            if state['args'][key]!=getattr(args,key): raise ValueError(f'resume changed {key}')
        if Path(state['args']['data_dir']).resolve()!=Path(args.data_dir).resolve():
            raise ValueError('resume changed dataset source')
        config=PolicyConfig(**state['config'])
        for key,value in architecture.items():
            if getattr(config,key)!=value:raise ValueError(f'resume changed architecture: {key}')
    from plain_policy.suites import episode_splits
    import h5py
    split_ids={}
    for path in paths:
        with h5py.File(path,'r') as handle:
            ids=[int(name.removeprefix('demo_')) for name in handle['data']]
        split_ids[str(path)]=episode_splits(ids,args.min_validation_demos)
    if rank==0:
        (out/'episode_splits.json').write_text(json.dumps(split_ids,indent=2)+'\n')
        print('Episode split: '+json.dumps({split:sum(len(row[split]) for row in split_ids.values())
                                          for split in ('train','validation')}),flush=True)
    parts={split:[LiberoHDF5Dataset(x,demo_ids=split_ids[str(x)][split],
                                 horizon=config.horizon,observation_frames=config.frames) for x in paths]
           for split in ('train','validation')}
    datasets={k:ConcatDataset(v) for k,v in parts.items()}
    weights=torch.cat([torch.full((len(d),),1/len(d),dtype=torch.double) for d in parts['train']])
    generator=torch.Generator().manual_seed(args.seed)
    class BalancedDistributedSampler(torch.utils.data.Sampler):
        def __iter__(self):
            indices=torch.multinomial(weights,math.ceil(len(weights)/world)*world,replacement=True,generator=generator)
            return iter(indices[rank::world].tolist())
        def __len__(self): return math.ceil(len(weights)/world)
    sampler=BalancedDistributedSampler() if distributed else WeightedRandomSampler(weights,len(weights),replacement=True,generator=generator)
    loaders={k:DataLoader(d,batch_size=args.batch_size,num_workers=args.workers,pin_memory=device.type=='cuda',
                          persistent_workers=args.workers>0,collate_fn=collate_libero,
                          sampler=sampler if k=='train' else None) for k,d in datasets.items()}
    an,pn=fit_normalizers(paths,{path:row['train'] for path,row in split_ids.items()}) if not state else (
        AffineNormalizer.from_state_dict(state['action_norm']),AffineNormalizer.from_state_dict(state['proprio_norm']))
    model=PlainPolicy(config,load_pretrained=not bool(state)).to(device)
    print(f'Model ready: {sum(p.numel() for p in model.parameters()):,} parameters; '
          f'train_windows={len(datasets["train"])} validation_windows={len(datasets["validation"])}',flush=True)
    if state: model.load_state_dict(state['model'])
    vision_ids={id(x) for x in model.vision.parameters()}
    optimizer=torch.optim.AdamW([
        {'params':model.vision.parameters(),'lr':1e-5},
        {'params':[x for x in model.parameters() if id(x) not in vision_ids],'lr':2e-4}],weight_decay=.01,
        fused=device.type=='cuda')
    accum=args.effective_batch//(args.batch_size*world)
    steps_epoch=math.ceil((min(len(loaders['train']),args.max_batches) if args.max_batches else len(loaders['train']))/accum)
    total=steps_epoch*args.epochs; warm=max(1,int(total*.05))
    scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer,lambda s:min(1,(s+1)/warm)*(.01+.99*.5*(1+math.cos(math.pi*min(1,max(0,(s-warm)/max(1,total-warm)))))))
    start=0
    if state:
        optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        start=state['epoch']; torch.set_rng_state(state['rng']); generator.set_state(state['sampler_rng'])
        random.setstate(state['python_rng']); np.random.set_state(state['numpy_rng'])
        if device.type=='cuda': torch.cuda.set_rng_state(state.get('cuda_rngs',[state['cuda_rng']])[rank],device)
    task_map={k:i for i,k in enumerate(languages)}
    manifest=Path(args.data_dir)/'source_manifest.json'
    provenance=json.loads(manifest.read_text()) if manifest.exists() else [str(x.resolve()) for x in paths]
    if args.baseline_rollout and rank==0 and not (out/'best_rollout.json').exists():
        baseline=json.loads(Path(args.baseline_rollout).read_text())
        expected={f'{t}/{i}' for t in range(10) for i in range(5)}
        protocol=baseline['protocol']
        if protocol.get('suite','libero_object')!=args.suite:
            raise ValueError('baseline rollout uses a different suite')
        if protocol.get('render_mode','legacy')!=args.rollout_render_mode:
            raise ValueError('baseline rollout uses a different rendering mode')
        if not state or protocol['epoch']!=start or set(baseline['episodes'])!=expected \
                or protocol['max_steps']!=MAX_STEPS[args.suite] or protocol['warmup']!=10 or protocol['inference']!='serial_exact':
            raise ValueError('baseline must be a complete same-epoch ten-task five-init rollout')
        score=sum(bool(x['success']) for x in baseline['episodes'].values())/50
        (out/'best_rollout.json').write_text(json.dumps({'epoch':start,'score':score,'successes':round(score*50),'episodes':50,
            'protocol':'five init screening','checkpoint':str(Path(args.resume).resolve()),
            'results':str(Path(args.baseline_rollout).resolve())}))
    raw_model=model
    if distributed:
        model=torch.nn.parallel.DistributedDataParallel(model,device_ids=[int(os.environ['LOCAL_RANK'])],broadcast_buffers=False)
    try:
        from torch.utils.tensorboard import SummaryWriter
        writer=SummaryWriter(str(out/'tensorboard')) if rank==0 else None
    except ImportError: writer=None
    for epoch in range(start,args.epochs):
        report={'epoch':epoch+1}; tick=time.monotonic()
        for split,loader in loaders.items():
            train=split=='train'; model.train(train); meter=ActionMetrics(); loss_sum=0.; count=0
            waiting=0.; compute=0.; last=time.monotonic()
            optimizer.zero_grad(set_to_none=True)
            limit=min(len(loader),args.max_batches) if args.max_batches else len(loader)
            stop=min(args.epochs,args.stop_after_epoch or args.epochs)
            bar=tqdm(loader,total=limit,desc=f'{split} epoch {epoch+1}/{stop}',mininterval=1,disable=rank!=0)
            for i,batch in enumerate(bar):
                if i>=limit: break
                waiting+=time.monotonic()-last; batch_start=time.monotonic()
                rgb=batch.observation.rgb.to(device,non_blocking=True)
                prop=pn.normalize(batch.observation.proprio.to(device)); target=batch.actions.to(device)
                ids=torch.tensor([task_map[x] for x in batch.language],device=device)
                if train and not args.no_augment: rgb=augment(rgb)
                update=(i+1)%accum==0 or i+1==limit
                # DDP requires the forward to be inside no_sync as well as backward.
                sync_context=model.no_sync() if distributed and train and not update else nullcontext()
                with sync_context:
                    with torch.set_grad_enabled(train),torch.autocast(device.type,dtype=torch.bfloat16,enabled=device.type=='cuda'):
                        prediction=model(rgb,prop,ids)
                        dw=prediction.new_tensor([1,1,1,1,1,1,2])
                        loss=action_regression_loss(prediction.float(),an.normalize(target),valid=batch.action_valid.to(device),dimension_weights=dw)
                    if not torch.isfinite(loss): raise RuntimeError('non-finite loss')
                    if train:
                        (loss*accumulation_weight(loader,i,accum,limit,len(ids))).backward()
                if train:
                    if update:
                        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
                        optimizer.step(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                        report['grad_norm']=float(norm)
                loss_sum+=float(loss.detach())*len(ids); count+=len(ids)
                meter.add(an.denormalize(prediction.detach()),target,ids)
                bar.set_postfix(loss=f'{loss_sum/count:.4f}',lr=f'{optimizer.param_groups[-1]["lr"]:.2g}')
                if device.type=='cuda': torch.cuda.synchronize(device)
                compute+=time.monotonic()-batch_start; last=time.monotonic()
            if distributed and train:
                rows=[None]*world; torch.distributed.all_gather_object(rows,meter.rows)
                meter.rows=[row for group in rows for row in group]
                totals=torch.tensor([loss_sum,count],device=device,dtype=torch.float64)
                torch.distributed.all_reduce(totals); loss_sum,count=totals.tolist()
            report[split]={'loss':loss_sum/count,'metrics':meter.compute(),
                           'data_wait_seconds':waiting,'compute_seconds':compute,'samples_per_second':count/max(waiting+compute,1e-6)}
        report['seconds']=time.monotonic()-tick
        report['peak_gpu_gb']=torch.cuda.max_memory_allocated(device)/1e9 if device.type=='cuda' else 0
        if rank==0:
            with (out/'metrics.jsonl').open('a') as f: f.write(json.dumps(report)+'\n')
        if writer:
            def log_scalars(prefix,value):
                if isinstance(value,dict):
                    for key,child in value.items(): log_scalars(f'{prefix}/{key}',child)
                elif isinstance(value,(int,float)): writer.add_scalar(prefix,value,epoch+1)
            for split in loaders: log_scalars(split,report[split])
            writer.flush()
        checkpoint={'format_version':1,'suite':args.suite,'config':asdict(config),'model':raw_model.state_dict(),'world_size':world,
            'preprocessing':PREPROCESSING,'dataset_manifest':provenance,'episode_splits':split_ids,
            'loss_definition':{'kind':'smooth_l1','coordinates':'training_zscore','dimension_weights':[1,1,1,1,1,1,2]},
            'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict(),'epoch':epoch+1,
            'tasks':languages,'action_norm':an.state_dict(),'proprio_norm':pn.state_dict(),
            'args':vars(args),'rng':torch.get_rng_state(),'sampler_rng':generator.get_state(),
            'python_rng':random.getstate(),'numpy_rng':np.random.get_state(),
            'cuda_rng':torch.cuda.get_rng_state(device) if device.type=='cuda' else None,
            'report':report}
        if distributed:
            rngs=[None]*world
            torch.distributed.all_gather_object(rngs,checkpoint['cuda_rng'])
            checkpoint['cuda_rngs']=rngs
        if rank==0:
            atomic_save(checkpoint,out/'last.pt')
            snapshot_state=evaluation_checkpoint(checkpoint) if args.evaluation_only_snapshots else checkpoint
            if (epoch+1)%10==0: atomic_save(snapshot_state,out/f'epoch_{epoch+1:03d}.pt')
            print(json.dumps({'epoch':epoch+1,'train_loss':report['train']['loss'],'val_loss':report['validation']['loss'],'seconds':report['seconds']}),flush=True)
            if args.rollout_every and (epoch+1)%args.rollout_every==0:
                eval_out=out/f'rollout_epoch_{epoch+1:03d}'
                snapshot=out/f'epoch_{epoch+1:03d}.pt'
                if (epoch+1)%10: atomic_save(snapshot_state,snapshot)
                prepare_rollout_device(device)
                subprocess.run([sys.executable,'-m','plain_policy.evaluate','--checkpoint',str(snapshot),
                                '--output',str(eval_out),'--device',args.device,'--workers',str(args.rollout_workers),'--trials','5',
                                '--render-mode',args.rollout_render_mode,'--suite',args.suite],check=True)
                result=json.loads((eval_out/'results.json').read_text())
                successes,total_episodes=screen_counts(result);score=successes/total_episodes
                best=out/'best_rollout.json'
                if screen_improves(result,json.loads(best.read_text()) if best.exists() else None):
                    atomic_save(checkpoint,out/'best_rollout.pt')
                    best.write_text(json.dumps({'epoch':epoch+1,'score':score,'successes':successes,'episodes':total_episodes,'protocol':'five init screening',
                                                'checkpoint':str(snapshot.resolve())}))
        if distributed: torch.distributed.barrier()
        if args.stop_after_epoch and epoch+1>=args.stop_after_epoch: break
    if writer: writer.close()
    if distributed: torch.distributed.destroy_process_group()


if __name__=='__main__': main()
