"""A pytest plugin for check.sh's pool (`-p pytest_shard`, tools/ on PYTHONPATH): with MARBLE_SHARD=i/k it keeps
the i-th of k shards of the collected tests, so that k processes run one suite in parallel, each its own interpreter
with its own nanobind leak report at exit. Without MARBLE_SHARD it keeps every test.

The shards are balanced by each test's time in the last run (MARBLE_DURATIONS, a JSON file of test id to seconds that
the shards write and check.sh merges): the longest test first, each to the shard with the least time so far (the LPT
rule, within 4/3 of the best). A test the file does not know counts the median of those it does; with no file at all
the shards are every k-th test. A shard writes its tests' times to MARBLE_DURATIONS_OUT.

The tests that run until a guard stops them (`@pytest.mark.runs_to_its_limit`: a time alarm, the memory net, a budget)
are kept together in one shard, placed as one test of their summed time (the first shard with no file), so that they
run one after another and never side by side: each may hold what the machine allows one process, and the memory net
watches one process at a time.

Without MARBLE_SHARD and with MARBLE_FAST_FIRST, a fault's run (tools/fault_check.sh: one injected fault, named by
MARBLE_MATH_FAULT or MARBLE_COMPILER_FAULT, stopped at the first failure), every test is kept: first the tests that
declare they catch that fault (`@pytest.mark.catches('<fault>')`), then the rest, the fastest first by the times (the
file's order where there are none). A fault that only a slow test catches is so found at once in every tree, whatever
an earlier check left in it; a fault no test declares, by a quick test before the slow ones."""
import json
import os
import statistics


def _durations() -> dict[str, float]:
    path = os.environ.get('MARBLE_DURATIONS')
    try:
        with open(path, encoding='utf-8') as f:
            return {str(k): float(v) for k, v in json.load(f).items()}
    except (TypeError, OSError, ValueError):
        return {}


def _catches(item, fault: str | None) -> bool:
    """Whether the test declares that it fails under `fault`."""
    return bool(fault) and any(fault in mark.args for mark in item.iter_markers('catches'))


def pytest_collection_modifyitems(config, items):
    shard = os.environ.get('MARBLE_SHARD')
    known = _durations()
    if not shard:
        if os.environ.get('MARBLE_FAST_FIRST'):
            fault = os.environ.get('MARBLE_MATH_FAULT') or os.environ.get('MARBLE_COMPILER_FAULT')
            default = statistics.median(known.values()) if known else 0.0
            # stable: the file's order among equals
            items.sort(key=lambda item: (not _catches(item, fault), known.get(item.nodeid, default)))
        return
    index, count = (int(part) for part in shard.split('/'))
    limited = [item.get_closest_marker('runs_to_its_limit') is not None for item in items]
    together = [k for k in range(len(items)) if limited[k]]
    alone = [k for k in range(len(items)) if not limited[k]]
    if known:
        default = statistics.median(known.values())
        time = {k: known.get(items[k].nodeid, default) for k in range(len(items))}
        # the tests that run to their limit as one unit (the first of them names it), the others one by one
        units = [[k] for k in alone] + ([together] if together else [])
        units.sort(key=lambda unit: (-sum(time[k] for k in unit), unit[0]))
        loads, owner = [0.0] * count, {}
        for unit in units:
            target = min(range(count), key=lambda s: (loads[s], s))
            loads[target] += sum(time[k] for k in unit)
            owner.update((k, target) for k in unit)
    else:
        owner = {k: 0 for k in together} | {k: position % count for position, k in enumerate(alone)}
    kept = [item for k, item in enumerate(items) if owner[k] == index]
    mine = {id(item) for item in kept}
    config.hook.pytest_deselected(items=[item for item in items if id(item) not in mine])
    items[:] = kept


_times: dict[str, float] = {}


def pytest_runtest_logreport(report):
    _times[report.nodeid] = _times.get(report.nodeid, 0.0) + report.duration  # setup, call and teardown


def pytest_sessionfinish(session):
    out = os.environ.get('MARBLE_DURATIONS_OUT')
    if out and _times:
        with open(out, 'w', encoding='utf-8') as f:
            json.dump({k: round(v, 3) for k, v in sorted(_times.items())}, f, indent=0)
