"""Performance benchmark: python benchmarks/bench.py [N] [--vectors]

Measures insert rate, keyword search latency, recall() latency, database size and (with --vectors)
brute-force cosine search over random 768-dim vectors, using a throwaway database.
"""
import os
import random
import statistics
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from remember import Memory, vectors  # noqa: E402

n = next((int(a) for a in sys.argv[1:] if a.isdigit()), 20000)
random.seed(1)
vocab = [f"w{i}" for i in range(5000)]

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, "bench.db")
    m = Memory(path)
    t = time.perf_counter()
    with m.store._db:      # one transaction: measures storage, not fsync-per-row
        for i in range(n):
            m.store._db.execute("INSERT INTO memories(id, content, created_at, updated_at) VALUES (?,?,?,?)",
                                (str(i), "The user " + " ".join(random.choices(vocab, k=12)), 0, 0))
    ins = time.perf_counter() - t
    print(f"insert {n:,} rows (bulk):  {ins:.2f}s  ({n / ins:,.0f}/s)")

    t = time.perf_counter()
    for i in range(200):
        m.add(f"single add number {i} {random.choice(vocab)}")
    print(f"add() with dedupe:       {(time.perf_counter() - t) / 200 * 1000:.2f} ms each")

    for label, fn in (("search", lambda q: m.search(q, touch=False)), ("recall", m.recall)):
        lat = []
        for _ in range(200):
            q = " ".join(random.choices(vocab, k=4))
            t = time.perf_counter()
            fn(q)
            lat.append((time.perf_counter() - t) * 1000)
        lat.sort()
        print(f"{label:<7} p50 {statistics.median(lat):.2f} ms   p95 {lat[int(len(lat) * .95)]:.2f} ms   ({n:,} memories)")

    m.close()
    print(f"database size:           {os.path.getsize(path) / 1e6:.1f} MB")

if "--vectors" in sys.argv:
    try:
        import numpy  # noqa: F401
        accel = "numpy"
    except ImportError:
        accel = "pure python"
    for count in (1000, 5000, 20000):
        rows = [(str(i), vectors.pack([random.random() for _ in range(768)])) for i in range(count)]
        t = time.perf_counter()
        vectors.top_k(rows[0][1], rows, 50)
        print(f"cosine top-50 over {count:>6,} x 768 ({accel}): {(time.perf_counter() - t) * 1000:.1f} ms")
