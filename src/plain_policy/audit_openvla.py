"""Check HDF5 round trips and compare a converted episode to the official RLDS."""
import argparse
import hashlib
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--reference', type=Path, help='official RLDS version directory for independent image/action checks')
    args = parser.parse_args()
    import h5py
    import numpy as np
    manifest_path = args.dataset / 'conversion_manifest.json'
    if not manifest_path.exists():
        manifest_path = args.dataset / 'smoke_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    if manifest['source_repo'] != 'openvla/modified_libero_rlds':
        raise ValueError('source differs')
    count = 0; frames = 0; ids = set()
    for record in manifest['episodes_detail']:
        path = args.dataset / (record['task'].replace(' ', '_') + '_demo.hdf5')
        with h5py.File(path, 'r') as handle:
            demo = handle[f'data/demo_{record["demo_id"]}']
            actions = demo['actions'][:]
            state = np.concatenate([demo['obs/ee_states'][:], demo['obs/gripper_states'][:]], -1)
            assert hashlib.sha256(actions.tobytes()).hexdigest() == record['action_sha256']
            assert hashlib.sha256(state.tobytes()).hexdigest() == record['state_sha256']
            assert demo.attrs['source_episode_id'] == record['source_episode_id']
            assert record['source_episode_id'] not in ids
            ids.add(record['source_episode_id'])
            for camera in ('agentview_rgb', 'eye_in_hand_rgb'):
                assert demo[f'obs/{camera}'].shape == (len(actions), 224, 224, 3)
            assert len(actions) == record['frames']
            frames += len(actions); count += 1
    assert count == manifest['episodes'] and frames == manifest['frames']
    report = {'passed': True, 'complete_dataset': manifest['complete'], 'episodes': count,
              'frames': frames, 'all_action_state_hashes_match': True}
    if args.reference:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
        import tensorflow as tf
        import tensorflow_datasets as tfds
        from PIL import Image
        tf.config.threading.set_intra_op_parallelism_threads(2)
        tf.config.threading.set_inter_op_parallelism_threads(2)
        builder = tfds.builder_from_directory(str(args.reference))
        options = tf.data.Options(); options.threading.private_threadpool_size = 2
        config = tfds.ReadConfig(interleave_cycle_length=1, interleave_block_length=1,
                                add_tfds_id=True, options=options)
        episode = next(iter(builder.as_dataset(split='train[:1]', shuffle_files=False, read_config=config)))
        batch = next(iter(tfds.as_numpy(episode['steps'].batch(100000))))
        source_id = episode['tfds_id'].numpy().decode()
        language = batch['language_instruction'][0].decode()
        assert source_id == manifest['episodes_detail'][0]['source_episode_id']
        path = args.dataset / (language.replace(' ', '_') + '_demo.hdf5')
        checks = []
        with h5py.File(path, 'r') as handle:
            demo = handle['data/demo_0']
            np.testing.assert_array_equal(demo['actions'][:], batch['action'])
            stored = np.concatenate([demo['obs/ee_states'][:], demo['obs/gripper_states'][:]], -1)
            np.testing.assert_array_equal(stored, batch['observation']['state'])
            np.testing.assert_array_equal(demo['obs/joint_states'][:], batch['observation']['joint_state'])
            for frame in (0, len(stored)//2, len(stored)-1):
                for source_key, target_key in (('image', 'agentview_rgb'), ('wrist_image', 'eye_in_hand_rgb')):
                    upstream = batch['observation'][source_key][frame]
                    expected = np.asarray(Image.fromarray(upstream).resize((224, 224), Image.Resampling.BILINEAR))
                    actual = demo[f'obs/{target_key}'][frame][::-1, ::-1]
                    np.testing.assert_array_equal(actual, expected)
                    checks.append({'frame': frame, 'camera': source_key, 'pixel_equal': True})
                    if frame == 0:
                        args.output.parent.mkdir(parents=True, exist_ok=True)
                        Image.fromarray(actual).save(args.output.parent/f'converted224_{source_key}.png')
        report.update(independent_reference_episode=source_id,
                      all_reference_actions_states_joints_equal=True, image_checks=checks)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
