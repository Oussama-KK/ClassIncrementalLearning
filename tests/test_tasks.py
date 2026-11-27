from data.tasks import TaskStream


def test_seven_tasks_cover_43_classes_once():
    tasks=TaskStream()
    assert len(tasks)==7
    assert [len(t.new_classes) for t in tasks]==[13,5,5,5,5,5,5]
    assert [len(t.seen_classes) for t in tasks]==[13,18,23,28,33,38,43]
    assert set(sum((list(t.new_classes) for t in tasks),[]))==set(range(43))


def test_permuted_labels_remain_contiguous():
    s=TaskStream(class_order_seed=123)
    assert s.class_order!=tuple(range(43))
    assert set(s.label_to_index.values())==set(range(43))
