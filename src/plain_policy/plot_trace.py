import argparse
from pathlib import Path
import numpy as np


def main():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=argparse.ArgumentParser(); p.add_argument('trace'); p.add_argument('--body'); p.add_argument('--output',required=True)
    args=p.parse_args(); d=np.load(args.trace); eef=d['eef']; names=d['body_names'].tolist()
    fig,axes=plt.subplots(1,3,figsize=(15,4)); pairs=[(0,1),(0,2),(1,2)]
    target=None
    if args.body:
        target=d['bodies'][:,names.index(args.body)]
    for ax,(a,b) in zip(axes,pairs):
        ax.plot(eef[:,a],eef[:,b],label='EEF'); ax.scatter(eef[0,a],eef[0,b],label='start')
        if target is not None: ax.plot(target[:,a],target[:,b],label=args.body)
        ax.set(xlabel='xyz'[a]+' (m)',ylabel='xyz'[b]+' (m)'); ax.legend(); ax.axis('equal')
    Path(args.output).parent.mkdir(parents=True,exist_ok=True); fig.tight_layout(); fig.savefig(args.output)
    if target is not None:
        distance=np.linalg.norm(eef-target,axis=-1)
        print({'min_eef_body_origin_distance_m':float(distance.min()),
               'near_body_candidate':bool(distance.min()<.08),
               'object_lift_m':float(target[:,2].max()-target[0,2]),
               'warning':'Body origin proximity is a heuristic, not grasp ground truth.'})


if __name__=='__main__': main()
