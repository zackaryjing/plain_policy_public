import pytest
from plain_policy.selection import screen_counts,screen_improves


def screen(successes):
    return {'episodes':{f'{task}/{init}':{'success':task*5+init<successes}
                        for task in range(10) for init in range(5)}}


def test_equal_success_counts_never_replace_best_due_to_float_rounding():
    for old_score in (.8,.7999999999999999,.8000000000000002):
        previous={'score':old_score}
        assert not screen_improves(screen(40),previous)
        assert screen_improves(screen(41),previous)
        assert not screen_improves(screen(39),previous)
    assert screen_counts(screen(40))==(40,50)
    assert screen_improves(screen(0),None)
    incomplete=screen(40);incomplete['episodes'].pop('9/4')
    with pytest.raises(ValueError,match='complete'):screen_improves(incomplete,None)
