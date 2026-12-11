"""Check every data instruction against the actual benchmark and initial states."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    from plain_policy.runtime import configure_rendering
    configure_rendering()
    import torch
    from libero.libero import benchmark,get_libero_path
    manifest=json.loads(args.manifest.read_text());name=manifest.get('suite','libero_object')
    suite=benchmark.get_benchmark_dict()[name]();counts=manifest['task_counts'];rows=[]
    for task_id in range(suite.n_tasks):
        task=suite.get_task(task_id)
        bddl=Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file
        states=Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file
        array=torch.load(states,map_location='cpu',weights_only=False)
        if task.language not in counts or len(array)<50:raise ValueError('suite/data instruction or init coverage differs')
        rows.append({'task_id':task_id,'language':task.language,'source_episodes':counts[task.language],
                     'initial_states':len(array),'bddl_sha256':hashlib.sha256(bddl.read_bytes()).hexdigest(),
                     'init_states_sha256':hashlib.sha256(states.read_bytes()).hexdigest()})
    if len(rows)!=10 or {x['language'] for x in rows}!=set(counts):raise ValueError('task coverage differs')
    args.output.write_text(json.dumps({'passed':True,'suite':name,'tasks':rows},indent=2)+'\n')
    print(f'PASS: all ten {name} data instructions match benchmark and >=50 init states',flush=True)


if __name__=='__main__':main()
