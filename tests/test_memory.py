from memory.buffer import ReplayBuffer
from memory.sampler import ReplayBatchSampler


def test_capacity_and_no_old_reopening():
    b=ReplayBuffer(10,42)
    old=[(f"old_{i}.ppm",0) for i in range(30)]
    b.update(old,[0])
    assert len(b)==10
    remembered={p for p,_ in b.samples()}
    new=[(f"new_{i}.ppm",1) for i in range(40)]
    b.update(new,[0,1])
    assert len(b)==10 and b.counts()=={0:5,1:5}
    assert {p for p,c in b.samples() if c==0}.issubset(remembered)


def test_replay_sampler_mixes_and_repeats():
    sm=ReplayBatchSampler(10,3,batch_size=8,replay_fraction=.5,seed=1)
    batch=list(sm)
    assert len(batch)==3
    assert all(sum(i>=10 for i in b)==4 for b in batch)
    assert sm.last_draw_stats["replay_draws"]==12
