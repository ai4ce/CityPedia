"""Roles and exemplar orders. Both depend only on image ids, groups and image bytes.

R is the training role, V the validation role and E the test role. The official validation
part is E; the official training part is split into R and V by whole groups.
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from dataclasses import replace

from citypedia.data.datasets import Row

V_FRACTION = 0.1


def _rank(seed: int, key: str) -> str:
    return hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()


def merge_duplicate_groups(rows: list[Row]) -> list[Row]:
    """Rows whose group joins every group that shares a byte-identical image."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    by_hash = defaultdict(list)
    for row in rows:
        find(row.group)
        by_hash[row.sha256].append(row.group)
    for groups in by_hash.values():
        for group in groups[1:]:
            a, b = find(groups[0]), find(group)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return [replace(row, group=find(row.group)) for row in rows]


def image_order(rows: list[Row], seed: int = 0) -> list[Row]:
    """Rows sorted by the hash of their image id: the fixed row order of R and V."""
    return sorted(rows, key=lambda row: _rank(seed, row.image_id))


def assign_roles(
    train: list[Row], evaluation: list[Row], seed: int, fraction: float = V_FRACTION
) -> dict[str, list[Row]]:
    """R, V and E rows. A training image that is a byte copy of an E image is left out."""
    evaluation_hashes = {row.sha256 for row in evaluation}
    kept = merge_duplicate_groups([row for row in train if row.sha256 not in evaluation_hashes])
    members = defaultdict(list)
    for row in kept:
        members[row.group].append(row)
    target = round(fraction * len(kept))
    v_groups: set[str] = set()
    count = 0
    for group in sorted(members, key=lambda g: _rank(seed, g)):
        if count >= target:
            break
        v_groups.add(group)
        count += len(members[group])
    return {
        "R": image_order([row for row in kept if row.group not in v_groups]),
        "V": image_order([row for row in kept if row.group in v_groups]),
        "E": list(evaluation),
    }


def exemplar_order(rows: list[Row], seed: int) -> list[str]:
    """Image ids of R, one image from every group before a second from any group.

    A budget B uses the first B ids, so budgets are nested.
    """
    members = defaultdict(list)
    for row in rows:
        members[row.group].append(row.image_id)
    groups = sorted(members, key=lambda g: _rank(seed, g))
    queues = [sorted(members[g], key=lambda i: _rank(seed, i)) for g in groups]
    order: list[str] = []
    depth = 0
    while len(order) < len(rows):
        order += [queue[depth] for queue in queues if depth < len(queue)]
        depth += 1
    return order
