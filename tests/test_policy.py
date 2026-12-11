import torch
from plain_policy.model import PlainPolicy, PolicyConfig
from plain_policy.metrics import ActionMetrics
from plain_policy.train import augment, atomic_save
from plain_policy.audit import transitions
from plain_policy.evaluate import rgb_from_obs


def small_model():
    return PlainPolicy(PolicyConfig(width=32,layers=1,heads=4,ff_dim=64,pretrained=False))


def test_real_visual_path_gradients_task_conditioning_and_roundtrip(tmp_path):
    torch.set_num_threads(1); torch.manual_seed(2)
    model=small_model()
    rgb=torch.randint(256,(2,2,2,3,32,32),dtype=torch.uint8)
    prop=torch.randn(2,8); ids=torch.tensor([0,1])
    a=model(rgb,prop,ids)
    assert a.shape==(2,16,7)
    assert not torch.allclose(a,model(rgb,prop,ids.flip(0)))
    a.square().mean().backward()
    assert model.vision[0].weight.grad.abs().sum()>0
    assert model.task_embedding.weight.grad.abs().sum()>0
    atomic_save(model.state_dict(),tmp_path/'model.pt')
    other=small_model(); other.load_state_dict(torch.load(tmp_path/'model.pt',weights_only=True))
    with torch.no_grad(): torch.testing.assert_close(model(rgb,prop,ids),other(rgb,prop,ids))


def test_metric_is_sample_weighted_and_perfect_prediction():
    m=ActionMetrics(); t=torch.randn(3,16,7)
    m.add(t[:2],t[:2],torch.tensor([0,1])); m.add(t[2:],t[2:],torch.tensor([0]))
    r=m.compute()
    assert r['all']['chunk']['samples']==3
    assert r['all']['chunk']['xyz_rmse']==0
    assert r['all']['chunk']['gripper_accuracy']==1


def test_augmentation_preserves_constant_history():
    rgb=torch.randint(256,(2,1,2,3,16,16)).expand(-1,2,-1,-1,-1,-1)
    x=augment(rgb)
    torch.testing.assert_close(x[:,0],x[:,1])


def test_transition_matching_and_live_image_orientation():
    import numpy as np
    truth=np.array([-1,-1,1,1,1,-1,-1])
    pred=np.array([-1,-1,-1,1,1,1,-1])
    report=transitions(pred,truth)
    assert report['signed_timing_error_steps']==[1,1]
    assert report['missed_switches']==0
    image=np.arange(4*4*3,dtype=np.uint8).reshape(4,4,3)
    rgb=rgb_from_obs({'agentview_image':image,'robot0_eye_in_hand_image':image})
    np.testing.assert_array_equal(rgb[0].permute(1,2,0).numpy(),image[::-1,::-1])


def test_completed_rollout_resume_does_not_load_weights(tmp_path,monkeypatch):
    import json
    import sys
    from plain_policy import evaluate,runtime
    monkeypatch.setattr(runtime,'configure_rendering',lambda:None)
    checkpoint=tmp_path/'policy.pt'; checkpoint.touch()
    out=tmp_path/'evaluation'; out.mkdir()
    protocol={'checkpoint':str(checkpoint.resolve()),'output':str(out),'workers':8,'trials':1,
              'init_start':0,'max_steps':280,'device':'cuda:0','timeout':300.,'task_ids':'0',
              'checkpoint_mtime_ns':checkpoint.stat().st_mtime_ns}
    (out/'results.json').write_text(json.dumps({'protocol':protocol,'episodes':{'0/0':{'success':False}}}))
    monkeypatch.setattr(sys,'argv',['eval','--checkpoint',str(checkpoint),'--output',str(out),'--task-ids','0','--trials','1',
                                  '--render-mode','legacy'])
    def unexpected(*a,**kw): raise AssertionError('completed run should not reload model')
    monkeypatch.setattr(torch,'load',unexpected)
    evaluate.main()
