"""Source locations, per-target fields and obligations' path conditions in two-build recordings."""
from __future__ import annotations

import re
from pathlib import PurePosixPath

from exact_prices import order
from compare_builds_rules import COUNTS, PER_SIZE, PER_SIZE_LISTS, legacy_count_claim, number


def sizes(values: dict) -> dict[str, int]:
    return {name: int(value) for name, value in values.items()}


def record_target(record: dict) -> tuple[int | None, dict[str, int]]:
    """Find the report target for the request, including sizes fixed in the source."""
    requested = sizes(record["size"])
    targets = (record.get("report") or {}).get("targets") or []
    if not targets:
        return 0, requested
    matches = [(index, at) for index, target in enumerate(targets)
               if requested.items() <= (at := sizes(target)).items()]
    return matches[0] if len(matches) == 1 else (None, requested)


def targets_correspond(old: dict, new: dict) -> bool:
    """The targets may list different fixed parameters, but any common binding must agree."""
    return all(old[name] == new[name] for name in old.keys() & new.keys())


def same_family(old: dict, new: dict) -> bool:
    if "leastRequestedSizes" not in old or "leastRequestedSizes" not in new:
        return False
    return sizes(old["leastRequestedSizes"]) == sizes(new["leastRequestedSizes"])


def shared_targets(old: dict, new: dict, primary: tuple) -> list[tuple[dict, int, int]]:
    """Find identical compiled targets, regardless of the order in which they were requested."""
    indexed = []
    for report in (old, new):
        indices = {}
        for index, target in enumerate(report.get("targets") or []):
            at = frozenset(sizes(target).items())
            indices[at] = None if at in indices else index
        indexed.append(indices)
    return [(dict(sorted(at)), a, b) for at, a in indexed[0].items()
            if a is not None and (b := indexed[1].get(at)) is not None and (a, b) != primary]


def exclusion_at(member: dict, index: int | None):
    return at_index(member.get("excludedAtSize") or [], index)


def at_index(values: list, index: int | None):
    return values[index] if index is not None and index < len(values) else None


def normal_member(member: dict, index: int | None) -> dict:
    """A frontier member at one target, with the numeric count claim in the current layout."""
    m = dict(member)
    for path in PER_SIZE + PER_SIZE_LISTS:
        *parents, leaf = path.split(".")
        node = m
        for parent in parents:
            child = node.get(parent)
            if not isinstance(child, dict):
                node = None
                break
            node[parent] = dict(child)
            node = node[parent]
        if node is None or not isinstance(node.get(leaf), list):
            continue
        values = node[leaf]
        if path not in PER_SIZE_LISTS or values and all(isinstance(v, list) for v in values):
            node[leaf] = at_index(values, index)
        elif path in PER_SIZE_LISTS:  # old layout with per-target decimals in a single list of bounds
            node[leaf] = [{**v, "decimal": at_index(v["decimal"], index)}
                          if isinstance(v, dict) and isinstance(v.get("decimal"), list) else v for v in values]
    if "exact" in m and "countsAre" not in m:
        m["countsAre"] = legacy_count_claim(m, m["exact"])
    return m


def value_at(member: dict, coordinate: str):
    value = (member.get(coordinate) or {}).get('at')
    return None if value in (None, '', 'unknown') else value


def point(m: dict) -> tuple:
    return (value_at(m, 'alpha'), *(number(value_at(m, key)) for key in COUNTS))


def same_point(left: dict, right: dict) -> bool:
    a, *counts_a = point(left)
    b, *counts_b = point(right)
    return counts_a == counts_b and (a is b is None or order(a, b) == 0)


def route_pairs(old: list, new: list) -> dict[int, int]:
    """Match stable realization text, or a unique rename with the same parts and primary point."""
    def unique(members, remaining, key):
        groups = {}
        for i in sorted(remaining):
            signature = key(members[i][0])
            if signature is not None:
                groups.setdefault(signature, []).append(i)
        return {signature: indices[0] for signature, indices in groups.items() if len(indices) == 1}

    def rename_evidence(member):
        coordinates = point(member)
        if member.get('parts') and any(v is not None for v in coordinates):
            return tuple(member['parts']), coordinates
        return None

    olds, news = set(range(len(old))), set(range(len(new)))
    matched = {}
    for key in (lambda m: m.get('realization'), rename_evidence):
        a, b = unique(old, olds, key), unique(new, news, key)
        matched.update((a[k], b[k]) for k in a if k in b)
        olds.difference_update(matched)
        news.difference_update(matched.values())
    return matched


def pairs(olds: list, news: list) -> list:
    """The members of the two frontiers that are the same point: the same realization and numbers, then the same
    numbers alone where one member of each side has them (a construction renamed)."""
    olds, news, out = list(olds), list(news), []
    for item in list(olds):
        match = next((q for q in news if q[0]['realization'] == item[0]['realization']
                      and same_point(q[0], item[0])), None)
        if match:
            out.append((item, match))
            olds.remove(item)
            news.remove(match)
    for item in list(olds):
        same = [q for q in news if same_point(q[0], item[0])]
        if len(same) == 1 and sum(same_point(o[0], item[0]) for o in olds) == 1:
            out.append((item, same[0]))
            olds.remove(item)
            news.remove(same[0])
    return out


def location_pattern(build: dict) -> re.Pattern | None:
    """The source checkout takes precedence over the build checkout for source locations."""
    roots = [str(PurePosixPath(root)) for key in ("sourceTree", "tree")
             if (root := build.get(key)) and PurePosixPath(root).is_absolute()]
    if not roots:
        return None
    prefixes = "|".join(re.escape(root.rstrip("/")) for root in roots)
    return re.compile(rf"""(?<![\w./-])(?:{prefixes})/(?P<file>[^"\n:]+)(?="?:\d+:\d+\b)""")


def relative_locations(text, pattern: re.Pattern | None):
    """Remove a checkout prefix from locations in quoted MLIR positions and plain diagnostics."""
    if not isinstance(text, str) or pattern is None:
        return text
    return pattern.sub(lambda m: m["file"] if ".." not in PurePosixPath(m["file"]).parts else m[0], text)


def with_path_condition(obligation: dict, guards: list | None) -> dict:
    """An obligation with its path condition in full, outermost guard first. The report lists each guard once in its
    guards table, with the index of the guard it sits within (an earlier entry), and an obligation names its innermost
    guard by index, or null; a recording made before the table lists each path in full already."""
    if guards is None or 'path' not in obligation:
        return obligation
    path, at = [], obligation['path']
    while at is not None:
        within = guards[at]['within']
        if within is not None and not 0 <= within < at:
            raise ValueError(f'guard {at} of an obligations report sits within {within}, not an earlier guard')
        path.append(guards[at]['guard'])
        at = within
    return {**obligation, 'path': path[::-1]}
