"""Convert verified official OpenVLA RLDS episodes to the policy's HDF5 layout."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
from plain_policy.source_identity import converted_task_filename


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=Path, required=True, help='libero_<suite>_no_noops/1.0.0')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resolution', type=int, default=224)
    parser.add_argument('--limit-episodes', type=int, default=0, help='smoke only; does not produce a training-ready manifest')
    args = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
    import h5py
    import numpy as np
    import tensorflow as tf
    import tensorflow_datasets as tfds
    from tqdm.auto import tqdm
    from plain_policy.images import resize_rgb
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    source_manifest = args.source.parent.parent / 'upstream_manifest.json'
    upstream = json.loads(source_manifest.read_text())
    if upstream.get('repo_id') != 'openvla/modified_libero_rlds' or not upstream.get('complete'):
        raise ValueError('requires the verified, complete official OpenVLA download')
    suite=upstream.get('suite','libero_object')
    if args.source.parent.name!=f'{suite}_no_noops':
        raise ValueError('source directory and verified suite differ')
    args.output.mkdir(parents=True, exist_ok=True)
    if list(args.output.glob('*.hdf5')):
        raise ValueError('output already contains HDF5 files; use a fresh conversion directory')
    builder = tfds.builder_from_directory(str(args.source))
    expected_episodes = builder.info.splits['train'].num_examples
    options = tf.data.Options()
    options.threading.private_threadpool_size = 4
    options.threading.max_intra_op_parallelism = 2
    config = tfds.ReadConfig(interleave_cycle_length=1, interleave_block_length=1,
                            add_tfds_id=True, options=options)
    episodes = builder.as_dataset(split='train', shuffle_files=False, read_config=config)
    if args.limit_episodes:
        episodes = episodes.take(args.limit_episodes)
    handles = {}; counts = Counter(); records = []; source_ids = set(); total_frames = 0
    try:
        for episode in tqdm(episodes, total=args.limit_episodes or expected_episodes,
                            desc='Official OpenVLA episodes', mininterval=5):
            source_id = episode['tfds_id'].numpy().decode()
            if source_id in source_ids:
                raise ValueError('duplicate source episode')
            source_ids.add(source_id)
            source_path = episode['episode_metadata']['file_path'].numpy().decode()
            batches = list(tfds.as_numpy(episode['steps'].batch(64)))
            if not batches:
                raise ValueError('empty RLDS episode')
            instructions = np.concatenate([x['language_instruction'] for x in batches])
            names = {x.decode() for x in instructions}
            if len(names) != 1:
                raise ValueError('language changes inside an episode')
            language = names.pop()
            filename = converted_task_filename(language,source_path)
            actions = np.concatenate([x['action'] for x in batches]).astype('float32', copy=False)
            states = np.concatenate([x['observation']['state'] for x in batches]).astype('float32', copy=False)
            joints = np.concatenate([x['observation']['joint_state'] for x in batches]).astype('float32', copy=False)
            length = len(actions)
            if actions.shape != (length, 7) or states.shape != (length, 8) or joints.shape != (length, 7):
                raise ValueError('RLDS action/state shapes differ')
            if not all(np.isfinite(x).all() for x in (actions, states, joints)):
                raise ValueError('non-finite RLDS controls or state')
            # The official RLDS builder retains simulator -1/+1 controls.
            # The 0/1 conversion used by the rejected LeRobot source does not apply.
            if not np.isin(actions[:, -1], [-1., 1.]).all():
                raise ValueError('official OpenVLA gripper convention differs')
            for key in ('is_first', 'is_last', 'is_terminal'):
                flags = np.concatenate([x[key] for x in batches])
                expected = np.zeros(length, dtype=bool)
                expected[0 if key == 'is_first' else -1] = True
                if not np.array_equal(flags, expected):
                    raise ValueError(f'RLDS episode boundary differs: {key}')
            if language not in handles:
                path = args.output / filename
                handle = h5py.File(path.with_suffix('.partial.hdf5'), 'w')
                handle.attrs.update(source_repo=upstream['repo_id'], source_revision=upstream['revision'],
                                    suite=suite, render_size=256, image_size=args.resolution)
                data = handle.create_group('data')
                data.attrs['image_convention'] = 'raw_simulator_rotate180_to_upright'
                handles[language] = (handle, path)
            handle, path = handles[language]
            demo_id = counts[language]; counts[language] += 1
            demo = handle['data'].create_group(f'demo_{demo_id}')
            demo.attrs.update(source_episode_id=source_id, source_file_path=source_path, num_samples=length)
            demo.create_dataset('actions', data=actions)
            obs = demo.create_group('obs')
            obs.create_dataset('ee_states', data=states[:, :6])
            obs.create_dataset('gripper_states', data=states[:, 6:])
            obs.create_dataset('joint_states', data=joints)
            for source_key, target_key in (('image', 'agentview_rgb'), ('wrist_image', 'eye_in_hand_rgb')):
                images = np.concatenate([x['observation'][source_key] for x in batches])
                if images.shape != (length, 256, 256, 3) or images.dtype != np.uint8:
                    raise ValueError('official OpenVLA RGB is expected to be native 256px uint8')
                # RLDS is already upright. Store the loader's raw-simulator
                # orientation, using the same uint8 bilinear resize as live RGB.
                resized = np.stack([resize_rgb(image[::-1, ::-1], args.resolution) for image in images])
                obs.create_dataset(target_key, data=resized, chunks=(1, args.resolution, args.resolution, 3), compression='lzf')
            records.append({'task': language, 'demo_id': demo_id, 'source_episode_id': source_id,
                            'source_file_path': source_path, 'frames': length,
                            'action_sha256': hashlib.sha256(actions.tobytes()).hexdigest(),
                            'state_sha256': hashlib.sha256(states.tobytes()).hexdigest()})
            total_frames += length
        if not args.limit_episodes:
            if len(records) != expected_episodes or len(counts) != 10 or min(counts.values()) < 2:
                raise ValueError(f'incomplete {suite} conversion: {len(records)} episodes; {dict(counts)}')
        for handle, path in handles.values():
            handle.flush(); handle.close()
            os.replace(path.with_suffix('.partial.hdf5'), path)
    finally:
        for handle, _ in handles.values():
            if handle.id.valid:
                handle.close()
    report = {'complete': not bool(args.limit_episodes), 'suite':suite, 'source_repo': upstream['repo_id'],
              'source_revision': upstream['revision'], 'source_manifest': str(source_manifest),
              'source_manifest_sha256': hashlib.sha256(source_manifest.read_bytes()).hexdigest(),
              'source_format': 'official OpenVLA RLDS', 'source_resolution': 256,
              'resolution': args.resolution, 'render_size': 256, 'episodes': len(records),
              'frames': total_frames, 'task_counts': dict(counts), 'episodes_detail': records,
              'gripper': 'simulator -1=open,+1=close; preserved without remapping',
              'episode_order': 'deterministic TFDS shard/record order; training records its per-task split'}
    target = args.output / ('smoke_manifest.json' if args.limit_episodes else 'conversion_manifest.json')
    target.write_text(json.dumps(report, indent=2))
    print(json.dumps({k: report[k] for k in ('complete', 'episodes', 'frames', 'task_counts')}), flush=True)


if __name__ == '__main__':
    main()
