"""Compare complete five-init screens by counts, avoiding float tie drift."""


def screen_counts(result):
    episodes=result['episodes']
    expected={f'{task}/{init}' for task in range(10) for init in range(5)}
    if set(episodes)!=expected:raise ValueError('checkpoint selection requires a complete ten-task five-init screen')
    return sum(bool(e['success']) for e in episodes.values()),len(episodes)


def screen_improves(result,previous):
    successes,total=screen_counts(result)
    if previous is None:return True
    old_total=previous.get('episodes',50)
    if old_total!=total:raise ValueError('checkpoint selection protocols have different episode counts')
    old_successes=previous.get('successes',round(previous['score']*old_total))
    return successes>old_successes
