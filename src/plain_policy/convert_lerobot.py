"""Convert the local 512px LIBERO v2.1 videos with explicit action conventions."""
import argparse
from concurrent.futures import ProcessPoolExecutor,as_completed
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import time


def convert_actions(actions):
    import numpy as np
    values=np.asarray(actions,dtype=np.float32).copy()
    if values.ndim!=2 or values.shape[1]!=7 or not np.isfinite(values).all():raise ValueError('invalid actions')
    if not np.isin(values[:,-1],[0.,1.]).all():raise ValueError('expected LeRobot gripper: 1=open, 0=close')
    # LIBERO simulator: -1=open, +1=close, as in LightWAM's eval conversion.
    values[:,-1]=1.-2.*values[:,-1]
    return values


def convert_task(root,output,task,episodes,resolution):
    import h5py
    import numpy as np
    import pyarrow.parquet as pq
    import imageio.v2 as imageio
    from tqdm.auto import tqdm
    from plain_policy.images import resize_rgb
    root=Path(root);output=Path(output)
    task_ids={row['task']:row['task_index'] for row in
              (json.loads(line) for line in (root/'meta/tasks.jsonl').read_text().splitlines() if line.strip())}
    destination=output/(task.replace(' ','_')+'_demo.hdf5')
    identity=hashlib.sha256(json.dumps({'task':task,'episodes':episodes,'resolution':resolution,
        'method':'lerobot512_to_libero_rgb_v1'},sort_keys=True).encode()).hexdigest()
    if destination.exists():
        with h5py.File(destination,'r') as f:
            if f.attrs.get('conversion_identity')!=identity:raise ValueError('existing converted file differs')
            return json.loads(f.attrs['conversion_report'])
    temporary=destination.with_suffix('.partial.hdf5');tick=time.monotonic();frames=0;sources=[]
    with h5py.File(temporary,'w') as handle:
        data=handle.create_group('data')
        data.attrs['image_convention']='raw_simulator_rotate180_to_upright'
        for demo_id,episode in enumerate(tqdm(episodes,desc=task,mininterval=10)):
            index=episode['episode_index'];chunk=index//1000
            parquet=root/f'data/chunk-{chunk:03d}/episode_{index:06d}.parquet'
            table=pq.read_table(parquet,use_threads=False)
            actions=convert_actions(table['action'].to_pylist());length=len(actions)
            state=np.array(table['observation.state'].to_pylist(),dtype=np.float32)
            ee=np.array(table['observation.states.ee_state'].to_pylist(),dtype=np.float32)
            grip=np.array(table['observation.states.gripper_state'].to_pylist(),dtype=np.float32)
            if length!=episode['length'] or state.shape!=(length,8):raise ValueError('metadata/state length mismatch')
            if not np.isfinite(state).all() or not np.allclose(state,np.concatenate([ee,grip],-1),atol=1e-6):
                raise ValueError('state convention differs from EEF pose + gripper joints')
            if table['frame_index'].to_pylist()!=list(range(length)):raise ValueError('frames are not contiguous')
            if set(table['episode_index'].to_pylist())!={index}:raise ValueError('episode identity mismatch')
            if set(table['task_index'].to_pylist())!={task_ids[task]}:raise ValueError('task identity mismatch')
            demo=data.create_group(f'demo_{demo_id}');demo.attrs['source_episode_index']=index
            demo.attrs['num_samples']=length;demo.create_dataset('actions',data=actions)
            obs=demo.create_group('obs');obs.create_dataset('ee_states',data=ee);obs.create_dataset('gripper_states',data=grip)
            obs.create_dataset('joint_states',data=np.array(table['observation.states.joint_state'].to_pylist(),dtype=np.float32))
            videos=[]
            for source_key,target_key in (('image','agentview_rgb'),('wrist_image','eye_in_hand_rgb')):
                path=root/f'videos/chunk-{chunk:03d}/observation.images.{source_key}/episode_{index:06d}.mp4'
                videos.append({'path':str(path),'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns})
                image_array=obs.create_dataset(target_key,shape=(length,resolution,resolution,3),dtype='uint8',
                    chunks=(1,resolution,resolution,3),compression='lzf')
                reader=imageio.get_reader(str(path),input_params=['-threads','1'])
                try:
                    if abs(reader.get_meta_data()['fps']-20.)>1e-3:raise ValueError('video control frequency differs')
                    for t in range(length):
                        image=reader.get_next_data()
                        if image.shape!=(512,512,3):raise ValueError(f'expected native512 frame: {image.shape}')
                        # Videos are upright; HDF5 and live cameras share raw orientation.
                        image_array[t]=resize_rgb(image[::-1,::-1],resolution)
                    try:reader.get_next_data()
                    except (IndexError,StopIteration):pass
                    else:raise ValueError('video has more frames than action table')
                finally:reader.close()
            sources.append({'episode':index,'demo_id':demo_id,'frames':length,'parquet':str(parquet),
                'parquet_sha256':hashlib.sha256(parquet.read_bytes()).hexdigest(),'videos':videos})
            frames+=length
        report={'task':task,'output':str(destination),'source':str(root),'demos':len(episodes),'frames':frames,
                'input_resolution':512,'image_size':resolution,'seconds':time.monotonic()-tick,
                'gripper_conversion':'simulator = 1 - 2 * lerobot','sources':sources}
        handle.attrs['conversion_identity']=identity;handle.attrs['conversion_report']=json.dumps(report)
    os.replace(temporary,destination);return report


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--image-size',type=int,default=224);p.add_argument('--workers',type=int,default=4);args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    info=json.loads((args.source/'meta/info.json').read_text())
    episodes=[json.loads(s) for s in (args.source/'meta/episodes.jsonl').read_text().splitlines() if s.strip()]
    tasks=[json.loads(s)['task'] for s in (args.source/'meta/tasks.jsonl').read_text().splitlines() if s.strip()]
    if len(tasks)!=10 or len(episodes)!=info['total_episodes']:raise ValueError('unexpected Object dataset scope')
    groups={task:[e for e in episodes if e['tasks']==[task]] for task in tasks}
    if any(not 41<=len(rows)<=50 for rows in groups.values()):raise ValueError('need40 train demos and held-out demos per task')
    with ProcessPoolExecutor(max_workers=args.workers,mp_context=mp.get_context('spawn')) as pool:
        futures=[pool.submit(convert_task,str(args.source),str(args.output),task,rows,args.image_size) for task,rows in groups.items()]
        reports=[]
        for future in as_completed(futures):
            report=future.result();reports.append(report)
            print(json.dumps({'task_complete':report['task'],'demos':report['demos'],'frames':report['frames']}),flush=True)
    (args.output/'conversion_manifest.json').write_text(json.dumps({'complete':True,'source':str(args.source),
        'image_size':args.image_size,'native_source_resolution':512,'tasks':sorted(reports,key=lambda x:x['task']),
        'episodes':sum(r['demos'] for r in reports),'frames':sum(r['frames'] for r in reports),
        'train_demos_per_task':40,'validation_demos':'remaining local demo IDs>=40'},indent=2))


if __name__=='__main__':main()
