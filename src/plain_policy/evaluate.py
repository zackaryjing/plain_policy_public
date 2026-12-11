"""One model, independent LIBERO environment processes, batch-one inference."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
import io
import json
import multiprocessing as mp
from pathlib import Path
import os
import time
import numpy as np
import torch
from tqdm.auto import tqdm
from plain_policy.model import PlainPolicy, PolicyConfig, PREPROCESSING
from plain_policy.data.normalization import AffineNormalizer
from plain_policy.suites import MAX_STEPS,checkpoint_suite


def ordered_rollout_jobs(tasks, init_start, trials):
    """Cover every task's five-init screen before scheduling the expansion."""
    tasks=tuple(tasks)
    inits=range(init_start,init_start+trials)
    screen=[(task,i) for i in inits if i<5 for task in tasks]
    expansion=[(task,i) for task in tasks for i in inits if i>=5]
    return screen+expansion


def five_init_summary(episodes, tasks):
    per_task={}
    for task in tasks:
        values=[bool(episodes[f'{task}/{i}']['success']) for i in range(5) if f'{task}/{i}' in episodes]
        per_task[str(task)]={'successes':sum(values),'episodes':len(values),
                             'rate':sum(values)/5 if len(values)==5 else None}
    count=sum(row['episodes'] for row in per_task.values())
    successes=sum(row['successes'] for row in per_task.values())
    complete=count==5*len(per_task)
    return {'complete':complete,'successes':successes,'episodes':count,
            'expected_episodes':5*len(per_task),'success_rate':successes/count if complete and count else None,
            'per_task':per_task}


def rgb_from_obs(obs,image_size=None):
    from plain_policy.images import resize_rgb
    return torch.stack([torch.from_numpy(np.ascontiguousarray(
        (resize_rgb(obs[k],image_size) if image_size is not None else obs[k])[::-1,::-1])).permute(2,0,1)
                        for k in ('agentview_image','robot0_eye_in_hand_image')])


def proprio_from_obs(obs):
    from robosuite.utils.transform_utils import quat2axisangle
    return torch.tensor(np.concatenate([obs['robot0_eef_pos'],quat2axisangle(obs['robot0_eef_quat']),
                                        obs['robot0_gripper_qpos']]),dtype=torch.float32)


def env_actor(connection):
    os.environ.setdefault('MUJOCO_GL','egl')
    env=None
    plus_benchmark=None
    try:
        from libero.libero.envs import OffScreenRenderEnv
        from libero.libero import benchmark, get_libero_path
        from plain_policy.rendering import configure_visual_mask,verify_visual_mask
        while True:
            command,payload=connection.recv()
            if command=='close': break
            if command=='start':
                render_mode=payload['render_mode']
                if env is not None: env.close()
                suite=payload.get('suite','libero_object')
                variant=payload.get('variant')
                if variant is None:
                    task=benchmark.get_benchmark_dict()[suite]().get_task(payload['task'])
                else:
                    if plus_benchmark is None:
                        with redirect_stdout(io.StringIO()):
                            plus_benchmark=benchmark.get_benchmark_dict()[suite]()
                    task=plus_benchmark.get_task(payload['task'])
                    if task.name!=variant['name']:
                        raise ValueError(f'LIBERO-Plus task registry mismatch for {variant["name"]}')
                root=Path(get_libero_path('bddl_files'))
                env=OffScreenRenderEnv(bddl_file_name=str(root/task.problem_folder/task.bddl_file),
                                      camera_heights=payload['render_size'],camera_widths=payload['render_size'])
                env.seed(0); env.reset()
                rendering=configure_visual_mask(env,render_mode)
                if variant is None:
                    states=torch.load(Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file,weights_only=False)
                else:
                    states=plus_benchmark.get_task_init_states(payload['task'])
                obs=env.set_init_state(states[payload['init']]); steps=0; done=False
                verify_visual_mask(env,render_mode)
                for _ in range(10): obs,_,_,_=env.step([0,0,0,0,0,0,-1])
                verify_visual_mask(env,render_mode)
                image_size=payload['image_size']
                history=deque([rgb_from_obs(obs,image_size).numpy()]*payload['frames'],maxlen=payload['frames'])
                trace={'eef':[],'actions':[],'gripper':[],'bodies':[],'frames':[]}
            elif command=='step':
                for action in payload:
                    obs,_,done,_=env.step(action.tolist()); steps+=1
                    verify_visual_mask(env,render_mode)
                    history.append(rgb_from_obs(obs,image_size).numpy())
                    trace['eef'].append(np.asarray(obs['robot0_eef_pos']).copy())
                    trace['actions'].append(action); trace['gripper'].append(np.asarray(obs['robot0_gripper_qpos']).copy())
                    trace['bodies'].append(env.sim.data.body_xpos.copy())
                    trace['frames'].append(np.ascontiguousarray(obs['agentview_image'][::-1,::-1]))
                    if done or steps>=maximum: break
            else: raise ValueError(command)
            if command=='start': maximum=payload['max_steps']
            finished=done or steps>=maximum
            connection.send({'rgb':np.stack(history),'proprio':proprio_from_obs(obs).numpy(),
                             'finished':finished,'success':bool(done),'steps':steps,
                             'trace':trace if finished else None,
                             'body_names':list(env.sim.model.body_names) if finished else None,
                             'language':task.language,'rendering':rendering})
    except BaseException:
        import traceback
        try: connection.send({'error':traceback.format_exc()})
        except (BrokenPipeError,EOFError): pass
    finally:
        if env is not None: env.close()
        connection.close()


def trace_metrics(trace):
    xyz=np.asarray(trace['eef']); actions=np.asarray(trace['actions'])
    if len(xyz)<2: return {}
    delta=np.diff(xyz,axis=0); speed=np.linalg.norm(delta,axis=-1)
    grip=actions[:,6]>0
    return {'eef_path_length_m':float(speed.sum()),'eef_endpoint_distance_m':float(np.linalg.norm(xyz[-1]-xyz[0])),
            'stall_fraction':float((speed<1e-4).mean()),
            'gripper_switches':int((grip[1:]!=grip[:-1]).sum()),
            'first_close_step':int(np.argmax(grip)) if grip.any() else None,
            'action_clip_fraction':float((np.abs(actions)>=.999).mean())}


def main():
    from plain_policy.runtime import configure_rendering
    configure_rendering()
    p=argparse.ArgumentParser(); p.add_argument('--checkpoint',required=True); p.add_argument('--output',required=True)
    p.add_argument('--suite',choices=tuple(MAX_STEPS),default='libero_object')
    p.add_argument('--workers',type=int,default=8); p.add_argument('--trials',type=int,default=50)
    p.add_argument('--init-start',type=int,default=0); p.add_argument('--max-steps',type=int)
    p.add_argument('--device',default='cuda:0'); p.add_argument('--timeout',type=float,default=300)
    p.add_argument('--task-ids',default='0,1,2,3,4,5,6,7,8,9')
    p.add_argument('--plus-manifest',type=Path,help='Evaluate LIBERO-Plus variants listed in this manifest')
    p.add_argument('--render-mode',choices=('visual-only','legacy'),default='visual-only')
    args=p.parse_args(); torch.set_num_threads(2)
    variants={}
    manifest=None
    if args.plus_manifest:
        manifest=json.loads(args.plus_manifest.read_text())
        variants={int(row['index']):row for row in manifest['variants']}
        if manifest['suite']!=args.suite or not variants or len(variants)!=len(manifest['variants']):
            raise ValueError('invalid LIBERO-Plus manifest')
        if (args.init_start,args.trials)!=(0,1):
            raise ValueError('LIBERO-Plus requires one rollout per variant at init 0')
        args.task_ids=','.join(map(str,variants))
    if args.max_steps is None:args.max_steps=MAX_STEPS[args.suite]
    if args.trials<1 or args.init_start<0 or args.init_start+args.trials>50 or args.workers<1: raise ValueError('invalid trials/workers')
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    result_path=out/'results.json'
    expected_keys={f'{task}/{i}' for task in map(int,args.task_ids.split(','))
                   for i in range(args.init_start,args.init_start+args.trials)}
    existing=json.loads(result_path.read_text()) if result_path.exists() else None
    checkpoint_mtime=Path(args.checkpoint).stat().st_mtime_ns
    from plain_policy.rendering import RENDER_FIX_VERSION,runtime_provenance
    runtime=runtime_provenance()
    render_identity={'render_mode':args.render_mode,
                     'render_fix_version':RENDER_FIX_VERSION if args.render_mode=='visual-only' else None}
    if manifest is not None:
        render_identity['libero_plus']=manifest
    arguments={key:value for key,value in vars(args).items() if key!='plus_manifest'}
    if existing and expected_keys.issubset(existing['episodes']):
        old=existing['protocol']
        if old.get('runtime') is not None and old['runtime']!=runtime:
            raise ValueError('evaluation runtime differs; use a new output directory')
        expected={**arguments,'checkpoint':str(Path(args.checkpoint).resolve())}
        old={**old,'suite':old.get('suite','libero_object'),'render_mode':old.get('render_mode','legacy'),
             'render_fix_version':old.get('render_fix_version')}
        if all(old.get(k)==v for k,v in {**expected,**render_identity}.items()) and old.get('checkpoint_mtime_ns')==checkpoint_mtime:
            print('All requested episodes already complete; model not loaded',flush=True)
            return
    print(f'Loading checkpoint {args.checkpoint}',flush=True)
    checkpoint=torch.load(args.checkpoint,map_location='cpu',weights_only=False)
    if checkpoint_suite(checkpoint)!=args.suite:
        raise ValueError('checkpoint suite differs from requested environment suite')
    if checkpoint.get('preprocessing',PREPROCESSING)!=PREPROCESSING:
        raise ValueError('checkpoint preprocessing differs from this evaluator')
    variant_task_ids={i:checkpoint['tasks'].index(row['base_language']) for i,row in variants.items()}
    model=PlainPolicy(PolicyConfig(**checkpoint['config']),load_pretrained=False).to(args.device).eval()
    model.load_state_dict(checkpoint['model']); an=AffineNormalizer.from_state_dict(checkpoint['action_norm']); pn=AffineNormalizer.from_state_dict(checkpoint['proprio_norm'])
    print(f'Model loaded, starting {args.workers} environment workers',flush=True)
    protocol={**arguments,'checkpoint':str(Path(args.checkpoint).resolve()),'epoch':checkpoint['epoch'],
              'warmup':10,'inference':'serial_exact','render_backend':os.environ.get('MUJOCO_GL','egl'),
              'egl_vendor':os.environ.get('__EGL_VENDOR_LIBRARY_FILENAMES'),
              'checkpoint_mtime_ns':checkpoint_mtime,'runtime':runtime,**render_identity}
    protocol.update(image_size=model.config.image_size,observation_frames=model.config.frames,
                    separate_camera_encoders=model.config.separate_camera_encoders,
                    render_size=model.config.render_size or model.config.image_size)
    record=json.loads(result_path.read_text()) if result_path.exists() else {'protocol':protocol,'episodes':{}}
    record['protocol'].setdefault('suite','libero_object')
    record['protocol'].setdefault('render_mode','legacy')
    record['protocol'].setdefault('render_fix_version',None)
    record['protocol'].setdefault('image_size',128)
    record['protocol'].setdefault('observation_frames',2)
    record['protocol'].setdefault('separate_camera_encoders',False)
    record['protocol'].setdefault('render_size',record['protocol']['image_size'])
    if record['protocol']!=protocol: raise ValueError('evaluation resume protocol differs')
    tasks=tuple(map(int,args.task_ids.split(',')))
    jobs=deque((task,i) for task,i in ordered_rollout_jobs(tasks,args.init_start,args.trials)
               if f'{task}/{i}' not in record['episodes'])
    from multiprocessing.connection import wait
    context=mp.get_context('spawn'); actors=[]; active={}; idle=set()
    def start(conn):
        if not jobs: return
        # Finish the cross-task screen before starting any expanded init state.
        if jobs[0][1]>=5 and any(s['init']<5 for s in active.values()):
            idle.add(conn)
            return
        idle.discard(conn)
        task,i=jobs.popleft(); active[conn]={'task':task,'init':i,'history':deque(maxlen=model.config.frames),'sent':time.monotonic()}
        conn.send(('start',{'task':task,'init':i,'max_steps':args.max_steps,'frames':model.config.frames,
                            'render_mode':args.render_mode,'image_size':model.config.image_size,
                            'render_size':model.config.render_size or model.config.image_size,'suite':args.suite,
                            'variant':variants.get(task)}))
    screen_announced=False
    def save():
        nonlocal screen_announced
        rates={str(t):[r['success'] for k,r in record['episodes'].items() if k.startswith(f'{t}/')] for t in map(int,args.task_ids.split(','))}
        record['per_task']={k:sum(v)/len(v) if v else None for k,v in rates.items()}
        record['success_rate']=float(np.mean([v for v in record['per_task'].values() if v is not None])) if record['episodes'] else 0.
        if variants:
            groups={}
            for i,row in variants.items():
                group=groups.setdefault(row['category'],{'expected':0,'episodes':0,'successes':0})
                group['expected']+=1
                episode=record['episodes'].get(f'{i}/0')
                if episode is not None:
                    group['episodes']+=1
                    group['successes']+=episode['success']
            record['by_perturbation']=groups
        if args.init_start==0 and args.trials>=5:
            screen=five_init_summary(record['episodes'],tasks)
            record['five_init_screen']=screen
            if screen['complete']:
                screen_path=out/'five_init_screen.json'
                screen_temp=screen_path.with_suffix('.tmp')
                screen_temp.write_text(json.dumps({'protocol':protocol,**screen},indent=2))
                os.replace(screen_temp,screen_path)
                if not screen_announced:
                    print(json.dumps({'five_init_screen':screen}),flush=True)
                    screen_announced=True
        temp=result_path.with_suffix('.tmp'); temp.write_text(json.dumps(record,indent=2)); os.replace(temp,result_path)
    bar=tqdm(total=len(jobs),desc=f'{args.suite} rollout')
    try:
        for _ in range(min(args.workers,len(jobs))):
            parent,child=context.Pipe(); process=context.Process(target=env_actor,args=(child,)); process.start(); child.close(); actors.append((process,parent)); start(parent)
        while active:
            ready=wait(list(active),timeout=1)
            if any(time.monotonic()-s['sent']>args.timeout for s in active.values()): raise TimeoutError('environment actor timed out; results saved, rerun to resume')
            for conn in ready:
                try: r=conn.recv()
                except (EOFError,ConnectionResetError) as error:
                    raise RuntimeError('environment worker exited; partial results saved, rerun evaluation to resume') from error
                s=active[conn]
                if 'error' in r: raise RuntimeError(r['error'])
                if r['finished']:
                    key=f'{s["task"]}/{s["init"]}'; trace=r['trace']
                    episode={'success':r['success'],'steps':r['steps'],'rendering':r['rendering'],
                             'language':r['language'],**trace_metrics(trace)}
                    if s['task'] in variants:
                        episode['variant']=variants[s['task']]
                    folder=out/f'task_{s["task"]}'/f'init_{s["init"]:02d}'; folder.mkdir(parents=True,exist_ok=True)
                    frames=trace.pop('frames'); np.savez_compressed(folder/'trace.npz',**{k:np.asarray(v) for k,v in trace.items()},body_names=np.asarray(r['body_names']))
                    try:
                        import imageio.v2 as imageio
                        if frames: imageio.mimsave(folder/'rollout.mp4',frames,fps=20)
                    except ImportError: pass
                    record['episodes'][key]=episode; save(); bar.update(); active.pop(conn); start(conn)
                    for waiting in tuple(idle): start(waiting)
                    continue
                if s['task'] in variant_task_ids:
                    tid=variant_task_ids[s['task']]
                else:
                    try: tid=checkpoint['tasks'].index(r['language'])
                    except ValueError: raise ValueError('environment task is absent from checkpoint')
                rgb=torch.from_numpy(r['rgb'])[None].to(args.device)
                prop=pn.normalize(torch.from_numpy(r['proprio'])[None].to(args.device))
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16,enabled=str(args.device).startswith('cuda')):
                    actions=an.denormalize(model(rgb,prop,torch.tensor([tid],device=args.device))).float()[0].cpu().numpy()
                conn.send(('step',np.clip(actions[:model.config.prefix],-1,1))); s['sent']=time.monotonic()
    finally:
        save(); bar.close()
        for process,conn in actors:
            if process.is_alive():
                try: conn.send(('close',None))
                except (BrokenPipeError,EOFError): pass
                process.join(timeout=5)
                if process.is_alive(): process.terminate(); process.join()
            conn.close()
    print(json.dumps({'success_rate':record['success_rate'],'per_task':record['per_task']}))


if __name__=='__main__': main()
