"""Sample-weighted physical action metrics; no kinematic claims."""
import torch


class ActionMetrics:
    def __init__(self):
        self.rows = []

    def add(self, predicted, target, task):
        self.rows.append((predicted.detach().float().cpu(), target.detach().float().cpu(),
                          task.detach().cpu()))

    def compute(self):
        p,t,ids = [torch.cat([r[i] for r in self.rows]) for i in range(3)]
        result = {}
        for key, mask in [('all', torch.ones(len(ids),dtype=torch.bool))] + [
            (str(i), ids==i) for i in ids.unique().tolist()]:
            result[key] = {}
            for label, h in [('first',1),('prefix',min(5,p.shape[1])),('chunk',p.shape[1])]:
                a,b = p[mask,:h],t[mask,:h]
                delta=a-b
                pred,truth = a[...,6]>0,b[...,6]>0
                tp=(pred&truth).sum().item(); tn=(~pred&~truth).sum().item()
                fp=(pred&~truth).sum().item(); fn=(~pred&truth).sum().item()
                moving=b[...,:3].norm(dim=-1)>1e-3
                cosine=torch.nn.functional.cosine_similarity(a[...,:3],b[...,:3],dim=-1)
                result[key][label] = {
                    'samples':int(mask.sum()), 'xyz_rmse':float(delta[...,:3].square().mean().sqrt()),
                    'rotation_rmse':float(delta[...,3:6].square().mean().sqrt()),
                    'xyz_direction_cosine':float(cosine[moving].mean()) if moving.any() else None,
                    'xyz_magnitude_mae':float((a[...,:3].norm(dim=-1)-b[...,:3].norm(dim=-1)).abs().mean()),
                    'control_sum_endpoint_error':float(delta[...,:3].sum(1).norm(dim=-1).mean()),
                    'gripper_accuracy':(tp+tn)/max(tp+tn+fp+fn,1),
                    'gripper_balanced_accuracy':((tp/max(tp+fn,1))+(tn/max(tn+fp,1)))/2,
                    'close_precision':tp/max(tp+fp,1), 'close_recall':tp/max(tp+fn,1),
                    'open_precision':tn/max(tn+fn,1), 'open_recall':tn/max(tn+fp,1),
                    'confusion':{'tp':tp,'tn':tn,'fp':fp,'fn':fn}}
            # Transition metrics within prediction windows; full-trajectory audit is separate.
            gt=t[mask,:,6]>0; pr=p[mask,:,6]>0
            switching=gt[:,1:]!=gt[:,:-1]
            result[key]['switch_step_accuracy'] = float((gt[:,1:]==pr[:,1:])[switching].float().mean()) if switching.any() else None
        return result
