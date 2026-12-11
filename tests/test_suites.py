import copy
import json
from pathlib import Path

import pytest
from plain_policy.fetch_openvla import validate_manifest
from plain_policy.suites import checkpoint_suite,MAX_STEPS,episode_splits
from plain_policy.report_eval import merge_results


def test_pinned_manifests_cover_complete_distinct_suites():
    root=Path(__file__).resolve().parents[1]/'data_sources'
    for name in ('object','spatial','goal','long'):
        manifest=json.loads((root/f'openvla_{name}.json').read_text())
        validate_manifest(manifest)
        missing=copy.deepcopy(manifest);missing['files'].pop()
        with pytest.raises(ValueError,match='incomplete'):validate_manifest(missing)
        wrong=copy.deepcopy(manifest);wrong['suite']='libero_spatial' if name=='goal' else 'libero_goal'
        with pytest.raises(ValueError,match='different suite'):validate_manifest(wrong)


def test_old_object_checkpoints_and_explicit_suite_identity():
    assert checkpoint_suite({'args':{'seed':2}})=='libero_object'
    assert checkpoint_suite({'args':{'suite':'libero_spatial'}})=='libero_spatial'
    assert checkpoint_suite({'suite':'libero_spatial','args':{}})=='libero_spatial'
    assert MAX_STEPS['libero_spatial']==220


def test_variable_episode_counts_keep_train_validation_disjoint():
    for count in (35,39,42,50):
        split=episode_splits(range(count),5)
        assert len(split['train'])==min(40,count-5)
        assert len(split['validation'])>=5
        assert set(split['train']).isdisjoint(split['validation'])
        assert sorted(split['train']+split['validation'])==list(range(count))
    assert episode_splits(range(44))=={'train':list(range(40)),'validation':list(range(40,44))}
    with pytest.raises(ValueError):episode_splits(range(5),5)


def test_merge_distinguishes_suites_and_keeps_spatial_language(tmp_path):
    payload={'protocol':{'suite':'libero_spatial','task_ids':'0','init_start':0,'trials':1},
             'episodes':{'0/0':{'success':True,'steps':10,'language':'pick up the black bowl between the plate and the ramekin and place it on the plate'}}}
    a=tmp_path/'spatial.json';a.write_text(json.dumps(payload))
    merged=merge_results([a],require_full=False)
    assert 'black_bowl' in merged['combined']['per_task']['0']['object']
    payload['protocol']['suite']='libero_object';payload['protocol']['task_ids']='1';payload['episodes']={'1/0':{'success':True}}
    b=tmp_path/'object.json';b.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='incompatible'):merge_results([a,b],require_full=False)


def test_long_scene_prefix_matches_language_without_entering_task_condition():
    from plain_policy.source_identity import converted_task_filename
    assert converted_task_filename('pick up the milk and place it in the basket',
        '/source/pick_up_the_milk_and_place_it_in_the_basket_demo.hdf5')=='pick_up_the_milk_and_place_it_in_the_basket_demo.hdf5'
    for prefix in ('KITCHEN_SCENE3_','LIVING_ROOM_SCENE10_'):
        assert converted_task_filename('put both bowls on the plate',
            '/source/'+prefix+'put_both_bowls_on_the_plate_demo.hdf5')=='put_both_bowls_on_the_plate_demo.hdf5'
    with pytest.raises(ValueError,match='identity'):
        converted_task_filename('close the drawer','/source/KITCHEN_SCENE3_open_the_drawer_demo.hdf5')
