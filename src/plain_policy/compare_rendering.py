"""Paired immutable-checkpoint render comparison, plus the continued checkpoint."""
import argparse
import json
from pathlib import Path
from plain_policy.report_eval import OBJECTS


def compare(legacy,fixed40,fixed60):
    records=(legacy,fixed40,fixed60)
    expected={f'{t}/{i}' for t in range(10) for i in range(50)}
    for record in records:
        if not record['complete'] or set(record['episodes'])!=expected:
            raise ValueError('all three evaluations must contain exactly 500 matching episodes')
    for field in ('checkpoint','checkpoint_mtime_ns','epoch'):
        if legacy['protocol'][field]!=fixed40['protocol'][field]:
            raise ValueError(f'epoch40 checkpoint identity differs: {field}')
    for field in ('warmup','max_steps','inference','render_backend','egl_vendor','device'):
        if len({r['protocol'].get(field) for r in records})!=1:
            raise ValueError(f'rollout protocol differs: {field}')
    if legacy['protocol'].get('render_mode','legacy')!='legacy':
        raise ValueError('reference is not a legacy-render evaluation')
    if fixed40['protocol']['epoch']!=40 or fixed60['protocol']['epoch']!=60:
        raise ValueError('unexpected checkpoint epochs')
    for record in (fixed40,fixed60):
        if record['protocol'].get('render_mode')!='visual-only':
            raise ValueError('corrected evaluation must declare visual-only rendering')
    if fixed40['protocol']['render_fix_version']!=fixed60['protocol']['render_fix_version']:
        raise ValueError('render fixes differ')
    gained=[];lost=[]
    for key in sorted(expected):
        before=bool(legacy['episodes'][key]['success'])
        after=bool(fixed40['episodes'][key]['success'])
        if after and not before: gained.append(key)
        if before and not after: lost.append(key)
    rows=[]
    for task,name in enumerate(OBJECTS):
        counts=[sum(bool(r['episodes'][f'{task}/{i}']['success']) for i in range(50)) for r in records]
        rows.append({'task':task,'object':name,'legacy40':counts[0],'fixed40':counts[1],
                     'fixed60':counts[2],'render_delta_pp':2*(counts[1]-counts[0]),
                     'continuation_delta_pp':2*(counts[2]-counts[1])})
    totals={field:sum(row[field] for row in rows) for field in ('legacy40','fixed40','fixed60')}
    return {'episodes_per_checkpoint':500,'successes':totals,'per_task':rows,
            'paired_epoch40':{'gained':gained,'lost':lost,
                              'unchanged':500-len(gained)-len(lost),
                              'net_delta_pp':(len(gained)-len(lost))/5}}


def main():
    p=argparse.ArgumentParser()
    for name in ('legacy','fixed40','fixed60','output'): p.add_argument('--'+name,required=True)
    args=p.parse_args()
    records=[json.loads(Path(getattr(args,n)).read_text()) for n in ('legacy','fixed40','fixed60')]
    result=compare(*records);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    result['sources']={n:str(Path(getattr(args,n)).resolve()) for n in ('legacy','fixed40','fixed60')}
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    lines=['# Rendering correction and epoch continuation','',
           'Each column uses ten Object tasks and the same init indices 0–49.',
           'The epoch40 pair isolates the renderer correction. Epoch60 vs corrected epoch40 measures continuation.',
           '', '| Object | Legacy e40 | Corrected e40 | Corrected e60 | Render change (pp) | Continuation (pp) |',
           '|---|---:|---:|---:|---:|---:|']
    for row in result['per_task']:
        lines.append(f'| {row["object"]} | {row["legacy40"]}/50 | {row["fixed40"]}/50 | {row["fixed60"]}/50 | {row["render_delta_pp"]:+d} | {row["continuation_delta_pp"]:+d} |')
    lines+=['','| Evaluation | Successes | Rate |','|---|---:|---:|']
    for name,count in result['successes'].items(): lines.append(f'| {name} | {count}/500 | {count/500:.1%} |')
    paired=result['paired_epoch40']
    lines+=['',f'Epoch40 paired outcomes: {len(paired["gained"])} gained successes, {len(paired["lost"])} lost successes, {paired["unchanged"]} unchanged.',
            'A change in success does not by itself identify the precise failure mechanism in an individual trajectory.']
    (out/'README.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'successes':result['successes'],'render_delta_pp':paired['net_delta_pp']}),flush=True)


if __name__=='__main__': main()
