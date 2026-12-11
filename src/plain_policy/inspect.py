"""Print the actual visual/action tensor contract without loading a dataset."""
import argparse
import json
import torch
from plain_policy.model import PlainPolicy,PolicyConfig


def main():
    p=argparse.ArgumentParser(); p.add_argument('--device',default='cpu'); args=p.parse_args()
    torch.set_num_threads(2)
    model=PlainPolicy(PolicyConfig(),load_pretrained=False).to(args.device).eval()
    with torch.inference_mode():
        print(json.dumps(model.shape_trace(torch.zeros(1,2,2,3,128,128,device=args.device,dtype=torch.uint8),
                                          torch.zeros(1,8,device=args.device),torch.zeros(1,device=args.device,dtype=torch.long)),indent=2))


if __name__=='__main__': main()
