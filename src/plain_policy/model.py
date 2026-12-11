from dataclasses import dataclass, asdict
import copy
import torch
from torch import nn
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.ops.misc import FrozenBatchNorm2d
from plain_policy.action_heads.act import ACTActionDecoder
from plain_policy.config import ACTDecoderConfig
from plain_policy.contracts import BackboneOutput

PREPROCESSING = {'orientation':'rotate_180', 'camera_order':['agentview','eye_in_hand'],
                 'rgb_range':[0,255], 'normalization':'imagenet', 'history_stride':1,
                 'proprio':'eef_xyz_axisangle_gripper_joints'}


@dataclass
class PolicyConfig:
    tasks: int = 10
    frames: int = 2
    image_size: int = 128
    horizon: int = 16
    prefix: int = 5
    width: int = 1280
    layers: int = 12
    heads: int = 16
    ff_dim: int = 5120
    pretrained: bool = True
    separate_camera_encoders: bool = False
    render_size: int | None = None
    cameras: int = 2
    proprio_dim: int = 8
    action_dim: int = 7


def freeze_batch_norm(module):
    for name, child in list(module.named_children()):
        if isinstance(child, nn.BatchNorm2d):
            frozen = FrozenBatchNorm2d(child.num_features, eps=child.eps)
            frozen.load_state_dict({k: v for k, v in child.state_dict().items()
                                    if k != 'num_batches_tracked'})
            setattr(module, name, frozen)
        else:
            freeze_batch_norm(child)


class PlainPolicy(nn.Module):
    def __init__(self, config: PolicyConfig, *, load_pretrained=True):
        super().__init__()
        self.config = config
        if config.frames < 1 or config.image_size<16 or not 1 <= config.prefix <= config.horizon:
            raise ValueError('invalid frames/prefix/horizon')
        if not 1<=config.cameras<=4 or config.proprio_dim<1 or config.action_dim<1:
            raise ValueError('invalid camera/proprio/action dimensions')
        net = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2
                       if config.pretrained and load_pretrained else None)
        freeze_batch_norm(net)
        encoder=nn.Sequential(*list(net.children())[:7])  # layer3, stride 16
        # Same initialization, separate parameter storage and optimizer states.
        self.vision = nn.ModuleList([encoder]+[copy.deepcopy(encoder) for _ in range(config.cameras-1)]) if config.separate_camera_encoders else encoder
        self.decoder = ACTActionDecoder(ACTDecoderConfig(
            visual_dim=1024, model_dim=config.width, layers=config.layers,
            heads=config.heads, ff_dim=config.ff_dim, horizon=config.horizon,
            proprio_dim=config.proprio_dim,action_dim=config.action_dim, use_spatial_tokens=True))
        self.task_embedding = nn.Embedding(config.tasks, config.width)
        self.register_buffer('rgb_mean', torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('rgb_std', torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def features(self, rgb):
        b,t,v,c,h,w = rgb.shape
        if t != self.config.frames or v != self.config.cameras:
            raise ValueError('expected configured history and camera count')
        def encode(images,encoder):
            x=images.float()/255.
            x=torch.nn.functional.interpolate(x,(self.config.image_size,)*2,mode='bilinear',align_corners=False)
            return encoder((x-self.rgb_mean)/self.rgb_std)
        if self.config.separate_camera_encoders:
            views=[encode(rgb[:,:,view].reshape(b*t,c,h,w),self.vision[view]) for view in range(v)]
            _,d,gh,gw=views[0].shape
            x=torch.stack([x.reshape(b,t,d,gh,gw) for x in views],dim=1)
            x=x.permute(0,1,2,4,5,3).reshape(b,-1,d)
        else:
            x=encode(rgb.reshape(b*t*v,c,h,w),self.vision)
            _,d,gh,gw=x.shape
            x=x.reshape(b,t,v,d,gh,gw).permute(0,2,1,4,5,3).reshape(b,-1,d)
        return BackboneOutput(final_tokens=x, view_count=v, token_grid=(t,gh,gw))

    def forward(self, rgb, proprio, task_id):
        memory, valid = self.decoder._memory(self.features(rgb), proprio, None, None)
        memory = torch.cat([memory, self.task_embedding(task_id).unsqueeze(1)],1)
        valid = torch.cat([valid, torch.ones(len(rgb),1,device=rgb.device,dtype=torch.bool)],1)
        queries = self.decoder.action_queries[None].expand(len(rgb),-1,-1)
        queries = queries + self.task_embedding(task_id)[:,None]
        x = self.decoder.decoder(queries, memory, memory_key_padding_mask=~valid)
        return self.decoder.output(self.decoder.output_norm(x))

    def shape_trace(self, rgb, proprio, task_id):
        f = self.features(rgb)
        return {'rgb': list(rgb.shape), 'visual_tokens': list(f.final_tokens.shape),
                'grid': list(f.token_grid), 'proprio': list(proprio.shape),
                'task_id': list(task_id.shape),
                'actions': list(self(rgb,proprio,task_id).shape),
                'parameters': sum(p.numel() for p in self.parameters()),
                'trainable': sum(p.numel() for p in self.parameters() if p.requires_grad)}
