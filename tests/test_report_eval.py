import json
from pathlib import Path
import pytest
from plain_policy.report_eval import merge_results,curate_videos


def shard(path,tasks,start,count,epoch=40):
    payload={'protocol':{'checkpoint':'/run/epoch_040.pt','checkpoint_mtime_ns':123,
                        'epoch':epoch,'max_steps':280,'warmup':10,'inference':'serial_exact',
                        'task_ids':','.join(map(str,tasks)),'init_start':start,'trials':count},
             'episodes':{f'{t}/{i}':{'success':i%2==0,'steps':100+i}
                         for t in tasks for i in range(start,start+count)}}
    path.write_text(json.dumps(payload)); return path


def test_merge_keeps_screening_separate_from_independent_init_states(tmp_path):
    inputs=[shard(tmp_path/'screen.json',range(10),0,5),
            shard(tmp_path/'part0.json',range(5),5,45),
            shard(tmp_path/'part1.json',range(5,10),5,45)]
    result=merge_results(inputs)
    assert result['complete']
    assert result['screening']['successes']==30
    assert result['heldout']['successes']==220
    assert result['combined']['episodes']==500
    assert result['combined']['rate']==.5
    with pytest.raises(ValueError,match='incomplete'): merge_results(inputs[:1])
    with pytest.raises(ValueError,match='duplicate'): merge_results([inputs[0],inputs[0]])
    bad=shard(tmp_path/'wrong_epoch.json',range(5),5,45,epoch=41)
    with pytest.raises(ValueError,match='incompatible'): merge_results([inputs[0],bad])


def test_video_selection_labels_outcomes_and_prefers_heldout_inits(tmp_path):
    record={'episodes':{},'artifact_directories':{}}
    for init,success in [(0,True),(5,False),(6,True)]:
        folder=tmp_path/f'init_{init}'; folder.mkdir(); (folder/'rollout.mp4').touch()
        key=f'0/{init}'; record['episodes'][key]={'success':success,'steps':100}
        record['artifact_directories'][key]=str(folder)
    curate_videos(record,tmp_path/'clips')
    manifest=json.loads((tmp_path/'clips/manifest.json').read_text())
    assert {x['init'] for x in manifest}=={5,6}
    for row in manifest:
        link=tmp_path/'clips'/row['file']
        assert link.is_file() and not link.is_symlink()
        assert link.read_bytes()==Path(row['original']).read_bytes()
