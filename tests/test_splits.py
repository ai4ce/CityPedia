from __future__ import annotations

from citypedia.data.datasets import Row
from citypedia.data.splits import assign_roles, exemplar_order, merge_duplicate_groups


def rows(n: int, per_group: int, prefix: str = "t") -> list[Row]:
    return [
        Row(f"{prefix}{i:03d}", f"{prefix}g{i // per_group:02d}", f"{prefix}{i}.jpg", f"{i}.png",
            sha256=f"{prefix}{i}")
        for i in range(n)
    ]  # fmt: skip


def test_roles_keep_groups_whole_and_hold_about_a_tenth_in_validation():
    roles = assign_roles(rows(200, 4), rows(20, 1, "e"), seed=40)
    r_groups, v_groups = ({row.group for row in roles[k]} for k in "RV")
    assert not r_groups & v_groups
    assert len(roles["R"]) + len(roles["V"]) == 200 and len(roles["V"]) == 20
    assert [row.image_id for row in roles["E"]] == [f"e{i:03d}" for i in range(20)]


def test_roles_are_a_function_of_the_seed_only():
    a = assign_roles(rows(200, 4), rows(20, 1, "e"), seed=40)
    b = assign_roles(rows(200, 4)[::-1], rows(20, 1, "e"), seed=40)
    c = assign_roles(rows(200, 4), rows(20, 1, "e"), seed=41)
    assert a["R"] == b["R"] and a["V"] == b["V"]
    assert {row.image_id for row in a["V"]} != {row.image_id for row in c["V"]}


def test_a_training_copy_of_a_test_image_is_left_out():
    train = rows(40, 2)
    test = [Row("e000", "e000", "e.jpg", "e.png", sha256=train[5].sha256)]
    roles = assign_roles(train, test, seed=40)
    kept = {row.image_id for row in roles["R"] + roles["V"]}
    assert train[5].image_id not in kept and len(kept) == 39


def test_groups_that_share_an_image_are_merged():
    a, b, c = (Row(i, g, f"{i}.jpg", f"{i}.png", sha256=s)
               for i, g, s in (("a", "g1", "x"), ("b", "g2", "x"), ("c", "g3", "y")))  # fmt: skip
    merged = merge_duplicate_groups([a, b, c])
    assert [row.group for row in merged] == ["g1", "g1", "g3"]


def test_exemplar_order_visits_every_group_before_a_second_image():
    data = rows(30, 3)
    order = exemplar_order(data, seed=41)
    group = {row.image_id: row.group for row in data}
    assert sorted(order) == sorted(group)
    assert len({group[i] for i in order[:10]}) == 10
    assert order != exemplar_order(data, seed=42)
