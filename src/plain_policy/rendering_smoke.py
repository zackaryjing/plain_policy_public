"""Real reset/render/step acceptance for the collision-mask compatibility fix."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--output',required=True)
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS)
    args=p.parse_args()
    if not args.child:
        from plain_policy.runtime import configure_rendering
        configure_rendering()
        subprocess.run([sys.executable,'-m','plain_policy.rendering_smoke',
                        '--output',args.output,'--child'],check=True)
        return
    import numpy as np
    import torch
    from PIL import Image
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from plain_policy.rendering import configure_visual_mask,native_geomgroup
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    task=benchmark.get_benchmark_dict()['libero_object']().get_task(0)
    env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),
                          camera_heights=128,camera_widths=128,
                          render_collision_mesh=False,render_visual_mesh=True)
    records=[]
    try:
        states=torch.load(Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file,weights_only=False)
        for init in (0,1):
            env.seed(0);env.reset()
            # Reproduce the legacy state even on a future environment with fixed bindings.
            native_geomgroup(env.sim._render_context_offscreen.vopt)[0]=1
            legacy=env.set_init_state(states[init])
            state=env.get_sim_state().copy()
            info=configure_visual_mask(env,'visual-only')
            fixed=env.regenerate_obs_from_state(state)
            if not np.array_equal(state,env.get_sim_state()):
                raise RuntimeError('render-only correction changed the physical state')
            differences={}
            for key in ('agentview_image','robot0_eye_in_hand_image'):
                differences[key]=int(np.any(legacy[key]!=fixed[key],axis=-1).sum())
                if not differences[key]: raise RuntimeError(f'camera did not change: {key}')
                for name,obs in [('legacy',legacy),('fixed',fixed)]:
                    Image.fromarray(obs[key][::-1,::-1].copy()).save(out/f'init{init}_{name}_{key}.png')
            for _ in range(5):
                env.step([0,0,0,0,0,0,-1])
                if native_geomgroup(env.sim._render_context_offscreen.vopt)[:2].tolist()!=[0,1]:
                    raise RuntimeError('step restored the incorrect mask')
            records.append({'init':init,'renderer':info,'changed_pixels':differences,
                            'physics_state_unchanged':True,'verified_steps':5})
        (out/'acceptance.json').write_text(json.dumps(records,indent=2))
        print(json.dumps({'passed':True,'resets':len(records),'verified_steps':10}),flush=True)
    finally: env.close()


if __name__=='__main__': main()
