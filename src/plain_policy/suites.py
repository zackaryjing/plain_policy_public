"""LIBERO rollout budgets and backward-compatible checkpoint suite identity."""

MAX_STEPS={'libero_object':280,'libero_spatial':220,'libero_goal':300,'libero_10':520}


def checkpoint_suite(checkpoint):
    return checkpoint.get('suite',checkpoint.get('args',{}).get('suite','libero_object'))


def episode_splits(ids,min_validation=1):
    ids=sorted(ids)
    if len(set(ids))!=len(ids) or len(ids)<=min_validation or min_validation<1:
        raise ValueError('need unique episodes and nonempty train/validation splits')
    cut=min(40,len(ids)-min_validation)
    return {'train':ids[:cut],'validation':ids[cut:]}
