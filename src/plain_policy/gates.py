"""Synthetic head and actual ResNet + real-window memorization gates."""
import argparse
import json
import torch
from plain_policy.action_heads.act import ACTActionDecoder
from plain_policy.config import ACTDecoderConfig
from plain_policy.contracts import BackboneOutput
from plain_policy.model import PlainPolicy,PolicyConfig
from plain_policy.data.libero import LiberoHDF5Dataset,collate_libero
from plain_policy.data.normalization import AffineNormalizer


def main():
    p=argparse.ArgumentParser(); p.add_argument('--hdf5',required=True); p.add_argument('--device',default='cuda:0')
    p.add_argument('--steps',type=int,default=500); p.add_argument('--pretrained',action='store_true')
    p.add_argument('--image-size',type=int,default=128);p.add_argument('--observation-frames',type=int,default=2)
    p.add_argument('--separate-camera-encoders',action='store_true');args=p.parse_args()
    torch.set_num_threads(2); torch.manual_seed(0)
    device=torch.device(args.device)
    head=ACTActionDecoder(ACTDecoderConfig(visual_dim=24,model_dim=48,layers=2,heads=4,ff_dim=128,horizon=5)).to(device)
    f=BackboneOutput(final_tokens=torch.randn(8,8,24,device=device)); target=torch.randn(8,5,7,device=device)
    opt=torch.optim.AdamW(head.parameters(),lr=.002)
    for _ in range(500):
        loss=(head(f)-target).square().mean(); opt.zero_grad(); loss.backward(); opt.step()
    g0=float((head(f)-target).square().mean().sqrt())
    if g0>.05: raise RuntimeError(f'G0 failed {g0}')
    del head,opt
    ds=LiberoHDF5Dataset(args.hdf5,observation_frames=args.observation_frames,horizon=16,demo_ids=[0,1])
    indices=torch.linspace(0,len(ds)-1,8).long().tolist(); batch=collate_libero([ds[i] for i in indices])
    an=AffineNormalizer.fit(batch.actions); pn=AffineNormalizer.fit(batch.observation.proprio)
    rgb=batch.observation.rgb.to(device); prop=pn.normalize(batch.observation.proprio.to(device))
    target=an.normalize(batch.actions.to(device)); ids=torch.zeros(8,device=device,dtype=torch.long)
    model=PlainPolicy(PolicyConfig(width=128,layers=2,heads=4,ff_dim=384,pretrained=args.pretrained,
        frames=args.observation_frames,image_size=args.image_size,separate_camera_encoders=args.separate_camera_encoders)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.0003)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=args.steps,eta_min=1e-6)
    with torch.no_grad(): initial=float((model(rgb,prop,ids)-target).square().mean().sqrt())
    for step in range(args.steps):
        loss=(model(rgb,prop,ids)-target).square().mean(); opt.zero_grad(); loss.backward(); opt.step(); scheduler.step()
        if step%50==0: print(f'G1 step={step} rmse={float(loss.sqrt()):.5f}',flush=True)
    with torch.no_grad():
        final=float((model(rgb,prop,ids)-target).square().mean().sqrt())
        trace=model.shape_trace(rgb,prop,ids)
    relative=final/float((target-target.mean(0)).square().mean().sqrt())
    print(json.dumps({'g0_rmse':g0,'g1_initial':initial,'g1_final':final,'relative':relative,'shapes':trace}),flush=True)
    if relative>=.1: raise RuntimeError('G1 failed')


if __name__=='__main__': main()
