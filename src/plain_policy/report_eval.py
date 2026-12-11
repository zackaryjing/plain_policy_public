"""Merge disjoint evaluation shards and preserve a labelled video selection."""
import argparse
import json
from pathlib import Path
import statistics
import shutil
import hashlib

OBJECTS=['alphabet_soup','cream_cheese','salad_dressing','bbq_sauce','ketchup',
         'tomato_sauce','butter','milk','chocolate_pudding','orange_juice']


def merge_results(inputs, *, require_full=True):
    episodes={}; sources={}; reference=None; source_protocols={}
    keys=('suite','checkpoint','checkpoint_mtime_ns','epoch','warmup','max_steps','inference',
          'render_backend','egl_vendor','device','render_mode','render_fix_version','runtime')
    for filename in map(Path,inputs):
        payload=json.loads(filename.read_text()); protocol=payload['protocol']
        source_protocols[str(filename.resolve())]=protocol
        identity={key:protocol.get(key) for key in keys}
        identity['suite']=protocol.get('suite','libero_object')
        identity['render_mode']=protocol.get('render_mode','legacy')
        if reference is None: reference=identity
        if identity!=reference: raise ValueError('incompatible checkpoint or rollout protocol')
        tasks=set(map(int,protocol['task_ids'].split(',')))
        start=protocol['init_start']; stop=start+protocol['trials']
        for key,episode in payload['episodes'].items():
            task,init=map(int,key.split('/'))
            if task not in tasks or not start<=init<stop: raise ValueError('episode outside declared protocol')
            if key in episodes: raise ValueError(f'duplicate episode {key}')
            episodes[key]=episode
            sources[key]=str(filename.parent.resolve()/f'task_{task}'/f'init_{init:02d}')
    expected={f'{task}/{init}' for task in range(10) for init in range(50)}
    if require_full and set(episodes)!=expected:
        raise ValueError(f'full evaluation incomplete: {len(episodes)}/500 episodes')
    names={}
    for task in range(10):
        languages={episode['language'] for key,episode in episodes.items()
                   if int(key.split('/')[0])==task and 'language' in episode}
        if len(languages)>1:raise ValueError('task language changes across episodes')
        names[str(task)]=(next(iter(languages)).replace(' ','_') if languages
                         else OBJECTS[task] if reference['suite']=='libero_object' else f'task_{task}')
    def summarize(init_start,init_stop):
        rows={}
        for task in range(10):
            name=names[str(task)]
            values=[v['success'] for key,v in episodes.items()
                    if int(key.split('/')[0])==task and init_start<=int(key.split('/')[1])<init_stop]
            rows[str(task)]={'object':name,'successes':sum(values),'episodes':len(values),
                             'rate':sum(values)/len(values) if values else None}
        successes=sum(r['successes'] for r in rows.values()); count=sum(r['episodes'] for r in rows.values())
        return {'successes':successes,'episodes':count,'rate':successes/count if count else None,'per_task':rows}
    return {'protocol':reference,'source_protocols':source_protocols,'complete':set(episodes)==expected,
            'screening':summarize(0,5),'heldout':summarize(5,50),'combined':summarize(0,50),
            'episodes':episodes,'artifact_directories':sources}


def curate_videos(record, output):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    selected=[]
    rows=record.get('combined',{}).get('per_task',{str(t):{'object':name} for t,name in enumerate(OBJECTS)})
    for task,row in rows.items():
        task=int(task)
        name=row['object']
        for success in (True,False):
            candidates=[(key,v) for key,v in record['episodes'].items()
                        if key.startswith(f'{task}/') and bool(v['success'])==success]
            if not candidates: continue
            # Prefer independent init states once they exist. Choose the success
            # nearest median duration; choose the lowest-index failure, not the
            # most dramatic failure. These clips are illustrations, not estimates.
            heldout=[x for x in candidates if int(x[0].split('/')[1])>=5]
            candidates=heldout or candidates
            median=statistics.median(v['steps'] for _,v in candidates)
            key,episode=min(candidates,key=lambda x:(abs(x[1]['steps']-median),int(x[0].split('/')[1]))) if success \
                else min(candidates,key=lambda x:int(x[0].split('/')[1]))
            original=Path(record['artifact_directories'][key])/'rollout.mp4'
            if not original.is_file(): raise FileNotFoundError(original)
            init=int(key.split('/')[1]); outcome='success' if success else 'failure'
            filename=f'{int(task):02d}_{name}_{outcome}_init{init:02d}.mp4'
            link=output/filename
            if link.is_symlink():
                if link.resolve()!=original.resolve(): raise ValueError(f'existing clip points elsewhere: {link}')
            elif link.exists():
                if hashlib.sha256(link.read_bytes()).digest()!=hashlib.sha256(original.read_bytes()).digest():
                    raise FileExistsError(f'existing clip differs from its source: {link}')
            else: shutil.copy2(original,link)
            selected.append({'file':filename,'task':task,'object':name,'init':init,
                             'success':success,'steps':episode['steps'],'original':str(original)})
    (output/'manifest.json').write_text(json.dumps(selected,indent=2))
    lines=['# Rollout clips for inspection','','Each filename includes task, outcome and init index.',
           'One median-duration success and one lowest-index failure per task, when available.',
           'Independent init states 5–49 are preferred. Selection is for illustration only.',
           'All original complete videos and trajectories remain in their source directories.',
           'Newly selected MP4 files are real copies for transfer; original source paths are in manifest.json.','',
           '| Clip | Outcome | Init | Policy steps |','|---|---|---:|---:|']
    for clip in selected:
        lines.append(f'| [{clip["file"]}]({clip["file"]}) | {"success" if clip["success"] else "failure"} | {clip["init"]} | {clip["steps"]} |')
    (output/'README.md').write_text('\n'.join(lines)+'\n')


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--inputs',nargs='+',required=True)
    parser.add_argument('--output',required=True); parser.add_argument('--screen-only',action='store_true')
    args=parser.parse_args()
    record=merge_results(args.inputs,require_full=not args.screen_only)
    out=Path(args.output); out.mkdir(parents=True,exist_ok=True)
    (out/'summary.json').write_text(json.dumps(record,indent=2))
    curate_videos(record,out/'meeting_videos')
    shutil.make_archive(str(out/'meeting_videos'),'zip',out/'meeting_videos')
    lines=[f'# {record["protocol"]["suite"]} evaluation summary','',f'Complete 500-episode evaluation: {record["complete"]}',
           '', '| Partition | Successes | Episodes | Rate |','|---|---:|---:|---:|']
    for name in ('screening','heldout','combined'):
        r=record[name]; rate=f'{r["rate"]:.2%}' if r['rate'] is not None else 'not evaluated'
        lines.append(f'| {name} | {r["successes"]} | {r["episodes"]} | {rate} |')
    lines+=['','| Object | Screening 0–4 | Held-out 5–49 | Combined |','|---|---:|---:|---:|']
    for task,row in record['combined']['per_task'].items():
        name=row['object']
        values=[record[p]['per_task'][str(task)] for p in ('screening','heldout','combined')]
        lines.append('| '+name+' | '+' | '.join(f'{r["successes"]}/{r["episodes"]}' for r in values)+' |')
    lines+=['','Checkpoint was selected using the screening partition. Held-out results must be reported separately.',
            'Held-out here means not used in the five-init checkpoint screen; it does not assert that these states are absent from demonstrations.',
            'These results use task IDs, two cameras and proprioception; protocol similarity does not make all inputs identical to other published policies.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({p:record[p]['rate'] for p in ('screening','heldout','combined')}),flush=True)


if __name__=='__main__': main()
