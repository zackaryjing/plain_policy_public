"""Compare actual training continuation against an uninterrupted optimizer run."""
import sys
import json
import h5py
import numpy as np
import torch
from plain_policy.train import main


def test_epoch_resume_preserves_optimizer_rng_and_predictions(tmp_path,monkeypatch):
    data=tmp_path/'data'; data.mkdir()
    rng=np.random.default_rng(3)
    for task in range(10):
        with h5py.File(data/f'task_{task}_demo.hdf5','w') as f:
            for demo in range(50):
                g=f.create_group(f'data/demo_{demo}')
                g['actions']=rng.normal(size=(17,7)).astype('float32')
                g['obs/ee_states']=rng.normal(size=(17,6)).astype('float32')
                g['obs/gripper_states']=rng.normal(size=(17,2)).astype('float32')
                for camera in ('agentview_rgb','eye_in_hand_rgb'):
                    g[f'obs/{camera}']=rng.integers(0,256,(17,8,8,3),dtype='uint8')
    def run(out,extra=()):
        monkeypatch.setattr(sys,'argv',['train','--data-dir',str(data),'--output',str(out),
            '--epochs','2','--small','--no-pretrained','--device','cpu','--workers','0',
            '--max-batches','2','--batch-size','2','--effective-batch','4','--rollout-every','0',*extra])
        main()
    uninterrupted=tmp_path/'full'; split=tmp_path/'split'
    run(uninterrupted)
    run(split,('--stop-after-epoch','1'))
    run(split,('--resume',str(split/'last.pt')))
    a=torch.load(uninterrupted/'last.pt',weights_only=False,map_location='cpu')
    b=torch.load(split/'last.pt',weights_only=False,map_location='cpu')
    assert a['epoch']==b['epoch']==2
    assert a['scheduler']==b['scheduler']
    for key in a['model']: torch.testing.assert_close(a['model'][key],b['model'][key],rtol=0,atol=0)

    # Exercise the actual training->evaluation control flow, using a fake external
    # evaluator to keep the test independent of MuJoCo. Eval must use an immutable
    # epoch checkpoint and leave training RNG/scheduler behavior unchanged.
    from plain_policy import train
    calls=[]
    def fake_evaluate(command,check):
        checkpoint=command[command.index('--checkpoint')+1]
        state=torch.load(checkpoint,map_location='cpu',weights_only=False)
        assert checkpoint.endswith(f'epoch_{state["epoch"]:03d}.pt')
        output=command[command.index('--output')+1]
        from pathlib import Path
        Path(output).mkdir(parents=True,exist_ok=True)
        (Path(output)/'results.json').write_text(json.dumps({'success_rate':.5,
            'episodes':{f'{t}/{i}':{'success':t*5+i<25} for t in range(10) for i in range(5)}}))
        calls.append(state['epoch'])
    monkeypatch.setattr(train.subprocess,'run',fake_evaluate)
    with_eval=tmp_path/'with_eval'
    run(with_eval,('--rollout-every','1'))
    c=torch.load(with_eval/'last.pt',weights_only=False,map_location='cpu')
    assert calls==[1,2]
    assert c['scheduler']==a['scheduler']
    for key in a['model']: torch.testing.assert_close(a['model'][key],c['model'][key],rtol=0,atol=0)

    inference_snapshots=tmp_path/'inference_snapshots'
    run(inference_snapshots,('--rollout-every','1','--evaluation-only-snapshots'))
    latest=torch.load(inference_snapshots/'last.pt',weights_only=False,map_location='cpu')
    best_state=torch.load(inference_snapshots/'best_rollout.pt',weights_only=False,map_location='cpu')
    epoch=torch.load(inference_snapshots/'epoch_002.pt',weights_only=False,map_location='cpu')
    assert 'optimizer' in latest and 'optimizer' in best_state
    assert epoch['checkpoint_role']=='evaluation_only' and 'optimizer' not in epoch
    for key in a['model']:
        torch.testing.assert_close(a['model'][key],latest['model'][key],rtol=0,atol=0)
        torch.testing.assert_close(latest['model'][key],epoch['model'][key],rtol=0,atol=0)
    import pytest
    with pytest.raises(ValueError,match='evaluation-only'):
        run(tmp_path/'bad_resume',('--resume',str(inference_snapshots/'epoch_002.pt')))

    baseline=tmp_path/'baseline.json'
    baseline.write_text(json.dumps({'protocol':{'epoch':2,'max_steps':280,'warmup':10,
        'inference':'serial_exact','render_mode':'visual-only'},'episodes':{f'{t}/{i}':{'success':t*5+i<35}
            for t in range(10) for i in range(5)}}))
    seeded=tmp_path/'seeded_best'
    run(seeded,('--resume',str(split/'last.pt'),'--baseline-rollout',str(baseline)))
    best=json.loads((seeded/'best_rollout.json').read_text())
    assert best['epoch']==2 and best['score']==.7
    assert best['checkpoint']==str((split/'last.pt').resolve())
