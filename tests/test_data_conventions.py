from types import SimpleNamespace
import numpy as np
import pytest
import torch
from plain_policy.convert_lerobot import convert_actions
from plain_policy.images import resize_rgb
from plain_policy.evaluate import rgb_from_obs
from plain_policy.train import accumulation_weight


def test_lerobot_open_close_mapping_preserves_arm_controls():
    source=np.array([[.2,-.3,.1,0,.5,-.1,1],[.1,.2,.3,.4,.5,.6,0]],dtype='float32')
    result=convert_actions(source)
    np.testing.assert_array_equal(source[:,:6],result[:,:6])
    assert result[:,-1].tolist()==[-1.,1.] and source[:,-1].tolist()==[1.,0.]
    with pytest.raises(ValueError,match='gripper'):convert_actions(np.zeros((3,7))+.5)


def test_upright_video_conversion_matches_live_rgb_resize_exactly():
    rng=np.random.default_rng(3);raw=rng.integers(0,256,(512,512,3),dtype=np.uint8)
    video=raw[::-1,::-1].copy()
    stored=resize_rgb(video[::-1,::-1],224)
    train=torch.from_numpy(stored[::-1,::-1].copy()).permute(2,0,1)
    live=rgb_from_obs({'agentview_image':raw,'robot0_eye_in_hand_image':raw},224)
    assert torch.equal(train,live[0]) and torch.equal(train,live[1])


def test_partial_microbatch_gradients_match_a_single_global_batch():
    torch.manual_seed(4)
    x=torch.randn(5,3);target=torch.randn(5,2)
    full=torch.nn.Linear(3,2);micro=torch.nn.Linear(3,2);micro.load_state_dict(full.state_dict())
    (full(x)-target).square().mean().backward()
    loader=SimpleNamespace(batch_size=3,sampler=range(5))
    for i,start in enumerate((0,3)):
        batch=x[start:start+3];truth=target[start:start+3]
        loss=(micro(batch)-truth).square().mean()
        (loss*accumulation_weight(loader,i,2,2,len(batch))).backward()
    for a,b in zip(full.parameters(),micro.parameters()):torch.testing.assert_close(a.grad,b.grad)
