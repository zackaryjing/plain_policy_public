import copy
from dataclasses import asdict
import torch
from plain_policy.model import PlainPolicy,PolicyConfig


def test_independent_cameras_preserve_token_layout_and_are_separate_parameters():
    torch.set_num_threads(1)
    config=PolicyConfig(frames=4,image_size=32,width=32,layers=1,heads=4,ff_dim=64,pretrained=False)
    shared=PlainPolicy(config,load_pretrained=False)
    split=PlainPolicy(PolicyConfig(**{**asdict(config),'separate_camera_encoders':True}),load_pretrained=False)
    for encoder in split.vision:encoder.load_state_dict(shared.vision.state_dict())
    assert split.vision[0][0].weight.data_ptr()!=split.vision[1][0].weight.data_ptr()
    rgb=torch.randint(256,(1,4,2,3,32,32),dtype=torch.uint8)
    with torch.no_grad():
        expected=shared.features(rgb).final_tokens;actual=split.features(rgb).final_tokens
        torch.testing.assert_close(actual,expected)
    tokens=split.features(rgb).final_tokens
    assert tokens.shape==(1,32,1024)
    tokens[:,:16].square().mean().backward()
    assert split.vision[0][0].weight.grad.abs().sum()>0
    assert split.vision[1][0].weight.grad.abs().sum()==0
    split.zero_grad(set_to_none=True)
    split(rgb,torch.zeros(1,8),torch.tensor([0])).square().mean().backward()
    assert all(encoder[0].weight.grad.abs().sum()>0 for encoder in split.vision)


def test_native256_four_frame_geometry_and_checkpoint_roundtrip():
    torch.set_num_threads(1)
    config=PolicyConfig(frames=4,image_size=256,separate_camera_encoders=True,
                        width=32,layers=1,heads=4,ff_dim=64,pretrained=False)
    model=PlainPolicy(config,load_pretrained=False).eval()
    rgb=torch.zeros(1,4,2,3,256,256,dtype=torch.uint8)
    with torch.inference_mode():
        features=model.features(rgb)
        assert features.final_tokens.shape==(1,2048,1024) and features.token_grid==(4,16,16)
        output=model(rgb,torch.zeros(1,8),torch.tensor([0]))
        restored=PlainPolicy(PolicyConfig(**asdict(config)),load_pretrained=False).eval()
        restored.load_state_dict(model.state_dict())
        torch.testing.assert_close(output,restored(rgb,torch.zeros(1,8),torch.tensor([0])))
    legacy=asdict(PolicyConfig());legacy.pop('separate_camera_encoders')
    assert not PolicyConfig(**legacy).separate_camera_encoders
