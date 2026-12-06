import threading

from remember import Memory


def run_threads(fns):
    errors = []

    def wrap(fn):
        def inner():
            try:
                fn()
            except Exception as e:  # noqa: BLE001
                errors.append(e)
        return inner

    ts = [threading.Thread(target=wrap(f)) for f in fns]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not errors, errors


def test_many_threads_share_one_instance(tmp_path):
    with Memory(str(tmp_path / "t.db")) as m:
        def writer(n):
            return lambda: [m.add(f"writer {n} unique fact number {i} zebra{n}x{i}") for i in range(40)]

        def reader():
            for _ in range(60):
                m.search("unique fact number")
                m.recall("writer zebra")

        run_threads([writer(n) for n in range(6)] + [reader, reader])
        assert m.store.count() == 240
        assert m.check() == []


def test_two_instances_same_file_like_two_apps(tmp_path):
    p = str(tmp_path / "shared.db")
    a, b = Memory(p), Memory(p)
    try:
        run_threads([lambda: [a.add(f"from app a item {i} alpha{i}") for i in range(50)],
                     lambda: [b.add(f"from app b item {i} beta{i}") for i in range(50)]])
        assert a.store.count() == 100 and b.search("beta7")        # each sees the other's writes
        assert a.search("alpha3") and b.check() == []
    finally:
        a.close(); b.close()
