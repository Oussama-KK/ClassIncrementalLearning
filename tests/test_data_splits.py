from data.splits import create_group_split, track_key


def test_grouped_split_keeps_tracks_together():
    samples=[(f"/fake/{c:05d}_{track:05d}_{frame:05d}.ppm",c)
             for c in range(3) for track in range(5) for frame in range(4)]
    tr,val=create_group_split(samples,0.20,2026)
    assert set(tr).isdisjoint(set(val))
    assert sorted(tr+val)==list(range(len(samples)))
    train_tracks={track_key(samples[i][0],samples[i][1]) for i in tr}
    val_tracks={track_key(samples[i][0],samples[i][1]) for i in val}
    assert train_tracks.isdisjoint(val_tracks)
    assert {samples[i][1] for i in tr}=={0,1,2}
    assert {samples[i][1] for i in val}=={0,1,2}
