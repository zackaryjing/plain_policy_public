from types import SimpleNamespace
import numpy as np
import pytest
from plain_policy.rendering import native_geomgroup
from plain_policy.report_eval import merge_results
from test_report_eval import shard
from plain_policy.compare_rendering import compare


def test_native_mask_handles_zero_stride_mujoco_view_without_touching_other_groups():
    backing=np.array([1,1,1,0,0,0],dtype=np.uint8)
    broken=np.lib.stride_tricks.as_strided(backing,shape=(6,),strides=(0,))
    broken[0]=0; broken[1]=1
    assert backing.tolist()==[1,1,1,0,0,0]
    native=native_geomgroup(SimpleNamespace(geomgroup=broken))
    native[0]=0; native[1]=1
    assert backing.tolist()==[0,1,1,0,0,0]
    with pytest.raises(RuntimeError,match='unsupported'):
        native_geomgroup(SimpleNamespace(geomgroup=np.zeros(6,dtype=np.float32)))


def test_reports_reject_mixing_legacy_and_fixed_renderer(tmp_path):
    import json
    first=shard(tmp_path/'first.json',range(5),0,50)
    second=shard(tmp_path/'second.json',range(5,10),0,50)
    payload=json.loads(second.read_text())
    payload['protocol'].update(render_mode='visual-only',render_fix_version='native_geomgroup_v1')
    second.write_text(json.dumps(payload))
    with pytest.raises(ValueError,match='incompatible'):
        merge_results([first,second])


def test_paired_comparison_distinguishes_gains_losses_and_epoch_changes(tmp_path):
    import copy
    original=merge_results([shard(tmp_path/'all.json',range(10),0,50)])
    fixed=copy.deepcopy(original)
    fixed['protocol'].update(render_mode='visual-only',render_fix_version='native_geomgroup_v1')
    fixed['episodes']['0/0']['success']=False
    fixed['episodes']['0/1']['success']=True
    continued=copy.deepcopy(fixed)
    continued['protocol'].update(epoch=60,checkpoint='/run/epoch_060.pt')
    continued['episodes']['0/0']['success']=True
    result=compare(original,fixed,continued)
    assert result['successes']=={'legacy40':250,'fixed40':250,'fixed60':251}
    assert result['paired_epoch40']=={'gained':['0/1'],'lost':['0/0'],'unchanged':498,'net_delta_pp':0}
    fixed['protocol']['checkpoint_mtime_ns']=999
    with pytest.raises(ValueError,match='identity differs'): compare(original,fixed,continued)
