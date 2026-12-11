"""Independent dataset/state, gripper, renderer and import-path acceptance."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--child',action='store_true',help=argparse.SUPPRESS);args=p.parse_args()
    if not args.child:
        from plain_policy.runtime import configure_rendering
        configure_rendering();subprocess.run([sys.executable,'-m','plain_policy.environment_gate',*sys.argv[1:],'--child'],check=True);return
    import numpy as np
    import mujoco
    import pyarrow.parquet as pq
    from PIL import Image
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from robosuite.utils.transform_utils import quat2axisangle,axisangle2quat
    from plain_policy.rendering import configure_visual_mask,runtime_provenance,native_geomgroup
    args.output.mkdir(parents=True,exist_ok=True)
    assert not any('fastwam/lib/python3.10/site-packages' in path for path in sys.path)
    assert mujoco.MjvOption().geomgroup.strides==(1,),'native MuJoCo view must be valid in the new environment'
    task=benchmark.get_benchmark_dict()['libero_object']().get_task(0)
    env=OffScreenRenderEnv(bddl_file_name=str(Path(get_libero_path('bddl_files'))/task.problem_folder/task.bddl_file),
                          camera_heights=512,camera_widths=512,render_collision_mesh=False,render_visual_mesh=True)
    checks=[]
    fps=float(json.loads((args.source/'meta/info.json').read_text())['fps'])
    physics_dt=float(env.sim.model.opt.timestep)
    def pose_error(obs,expected):
        xyz=float(np.linalg.norm(np.asarray(obs['robot0_eef_pos'])-expected[:3]))
        quat=np.asarray(obs['robot0_eef_quat']);target=axisangle2quat(expected[3:6])
        dot=abs(np.dot(quat,target)/np.linalg.norm(quat)/np.linalg.norm(target))
        return xyz,float(2*np.arccos(np.clip(dot,0,1)))
    try:
        env.seed(0);env.reset();configure_visual_mask(env,'visual-only')
        robot=env.env.robots[0]
        joint_ids=robot._ref_joint_pos_indexes;grip_ids=robot._ref_gripper_joint_pos_indexes
        for episode in (0,50):
            table=pq.read_table(args.source/f'data/chunk-000/episode_{episode:06d}.parquet')
            rows=table.to_pydict()
            for t in (0,len(table)//2,len(table)-1):
                env.sim.data.qpos[joint_ids]=rows['observation.states.joint_state'][t]
                env.sim.data.qpos[grip_ids]=rows['observation.states.gripper_state'][t]
                obs=env.regenerate_obs_from_state(env.get_sim_state())
                expected=np.asarray(rows['observation.state'][t])
                xyz,angle=pose_error(obs,expected)
                # MuJoCo step integrates qpos after computing site/body poses.
                # A 271-frame audit found ~0.4mm current-qpos discrepancy;
                # backing up one physics step reduced median error to ~0.015mm.
                # Use a finite-difference estimate only for this audit, never
                # alter the dataset labels or policy observations.
                q=np.asarray(rows['observation.states.joint_state'][t])
                previous=np.asarray(rows['observation.states.joint_state'][max(0,t-1)])
                env.sim.data.qpos[joint_ids]=q-(q-previous)*physics_dt*fps
                backed=env.regenerate_obs_from_state(env.get_sim_state())
                backed_xyz,backed_angle=pose_error(backed,expected)
                if xyz>1e-3 or angle>2e-3 or backed_xyz>5e-4 or backed_angle>5e-4:
                    raise RuntimeError(f'dataset joint/EEF convention differs: episode={episode} t={t} '
                        f'current_xyz={xyz} rotation={angle} backed_xyz={backed_xyz} rotation={backed_angle}')
                checks.append({'episode':episode,'frame':t,'xyz_error_m':xyz,'rotation_error_rad':angle,
                               'one_step_back_xyz_error_m':backed_xyz,'one_step_back_rotation_error_rad':backed_angle})
        env.reset();configure_visual_mask(env,'visual-only')
        env.sim.data.qpos[grip_ids]=0
        env.regenerate_obs_from_state(env.get_sim_state())
        for _ in range(15):obs,_,_,_=env.step([0,0,0,0,0,0,-1])
        opened=float(np.linalg.norm(obs['robot0_gripper_qpos']))
        for _ in range(15):obs,_,_,_=env.step([0,0,0,0,0,0,1])
        closed=float(np.linalg.norm(obs['robot0_gripper_qpos']))
        if opened<=closed+.02:raise RuntimeError(f'gripper convention check failed: open={opened} close={closed}')
        for key in ('agentview_image','robot0_eye_in_hand_image'):
            assert obs[key].shape==(512,512,3) and obs[key].dtype==np.uint8
            Image.fromarray(obs[key][::-1,::-1].copy()).save(args.output/f'{key}.png')
        report={'passed':True,'runtime':runtime_provenance(),'kinematic_checks':checks,
                'kinematic_audit_physics_dt':physics_dt,'source_fps':fps,
                'gripper_open_norm':opened,'gripper_closed_norm':closed,
                'geomgroup':native_geomgroup(env.sim._render_context_offscreen.vopt).tolist(),
                'libero_paths':{key:get_libero_path(key) for key in ('benchmark_root','assets','bddl_files','init_states')}}
        (args.output/'acceptance.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
    finally:env.close()


if __name__=='__main__':main()
