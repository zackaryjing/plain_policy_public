from plain_policy.evaluate import ordered_rollout_jobs,five_init_summary


def test_cross_task_screen_precedes_expansion_without_changing_coverage():
    tasks=tuple(range(10))
    jobs=ordered_rollout_jobs(tasks,0,50)
    assert jobs[:10]==[(task,0) for task in tasks]
    assert set(jobs[:50])=={(task,i) for task in tasks for i in range(5)}
    assert all(i>=5 for _,i in jobs[50:])
    assert len(jobs)==len(set(jobs))==500
    assert set(jobs)=={(task,i) for task in tasks for i in range(50)}
    assert ordered_rollout_jobs((2,7),5,45)==[(task,i) for task in (2,7) for i in range(5,50)]
    done=set(jobs[:19])
    resumed=[job for job in ordered_rollout_jobs(tasks,0,50) if job not in done]
    assert set(resumed[:31])==set(jobs[:50])-done


def test_screen_does_not_report_an_incomplete_subset_as_suite_rate():
    rows={f'{task}/{i}':{'success':True} for task in range(10) for i in range(5)}
    rows['6/4']['success']=False
    incomplete=five_init_summary({k:v for k,v in rows.items() if k!='9/4'},range(10))
    assert not incomplete['complete'] and incomplete['success_rate'] is None
    complete=five_init_summary(rows,range(10))
    assert complete['complete'] and complete['episodes']==50 and complete['success_rate']==.98
    assert complete['per_task']['6']['rate']==.8
    rows['6/5']={'success':False}
    assert five_init_summary(rows,range(10))==complete
