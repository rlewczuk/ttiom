# SPDX-License-Identifier: Apache-2.0
"""test/placement/strata_oracle.py's three-tier path: the Host Cache and MOE route emulation against the expected
values of the engine's own tests (test/placement/test_host_classes.cpp, test/hostcache/test_states.cpp,
test_tick.cpp, test_fill.cpp, test/moe/test_moe_waves.cpp, test_moe_miss.cpp), the 2.1 trace it writes, the
capped scenarios' coverage check, and TieredOracle's rules on hand-made cases."""

import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ttiom.ref.traces import read_trace

ROOT = Path(__file__).resolve().parents[2]
ORACLE = ROOT / "test" / "placement" / "strata_oracle.py"


def load_oracle():
    spec = importlib.util.spec_from_file_location("strata_oracle", ORACLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # its dataclasses look their module up
    spec.loader.exec_module(module)
    return module


o = load_oracle()


def shipped_counts() -> np.ndarray:
    b = (ROOT / "data" / "usage-profile" / "usage-profile.shipped").read_bytes()
    return np.frombuffer(b, "<u8", o.L * o.E, 128).reshape(o.L, o.E)


# --- host_classes and host_rank (test/placement/test_host_classes.cpp)

DEFAULT_HOST_CACHE = 166_449_840_128


def test_host_classes_mxfp4_default_cap_one_class():
    b = o.host_classes(DEFAULT_HOST_CACHE, [o.MXFP4_RECORD] * (o.L * o.E), 17, shipped_counts())
    assert b.classes == [[o.MXFP4_RECORD, 8_853, 17]]
    assert not b.record_class.any()


def test_host_classes_iq2xs_default_cap_seven_classes():
    slots = [b for b in o.IQ2XS_LAYER for _ in range(o.E)]
    b = o.host_classes(DEFAULT_HOST_CACHE, slots, 17, shipped_counts())
    sizes = sorted(set(o.IQ2XS_LAYER))
    assert b.classes == [[s, n, 17] for s, n in zip(sizes, [6_161, 2_321, 3_089, 1_553, 1_169, 401, 785], strict=True)]
    assert b.record_class.tolist() == [sizes.index(x) for x in slots]


def test_host_rank_ties_to_the_lower_index():
    heat = np.array([0, 7, 3, 7, 0, 3, 9], np.float32)
    assert o.host_rank(heat).tolist() == [6, 1, 3, 2, 5, 0, 4]


def test_host_classes_at_the_floors_and_below():
    slots = [b for b in o.IQ2XS_LAYER for _ in range(o.E)]
    floors = sum(17 * b for b in set(o.IQ2XS_LAYER))
    assert all(c[1] == 17 for c in o.host_classes(floors, slots, 17, shipped_counts()).classes)
    with pytest.raises(ValueError):
        o.host_classes(floors - 1, slots, 17, shipped_counts())


def test_host_loads_skip_and_per_class_room():
    b = o.HostBudget(0, [[4096, 3, 1], [8192, 2, 1]], np.array([0, 0, 1, 1, 0], np.uint8))
    heat = np.array([1, 5, 4, 3, 2], np.float32)  # rank 1, 2, 3, 4, 0
    assert o.host_loads(b, heat, None, experts=5, first_id=7) == [(7, 0, 1), (8, 0, 2), (9, 0, 4)]
    skip = np.array([0, 1, 0, 0, 0], np.uint8)
    assert o.host_loads(b, heat, skip, experts=5, first_id=7) == [(7, 0, 2), (8, 0, 4), (9, 0, 0)]


# --- the Host Cache (test/hostcache's Fixture: 3 layers x 8 experts, layer L's records in class min(L, last))


def fixture(slots=(6, 4, 4), floors=(1, 1, 1), layers=3, experts=8):
    rc = np.array([min(i // experts, len(slots) - 1) for i in range(layers * experts)], np.uint8)
    b = o.HostBudget(0, [[(c + 1) * 4096, s, f] for c, (s, f) in enumerate(zip(slots, floors, strict=True))], rc)
    return o.HostCacheEmu(b, layers, experts)


def leased(c, layer, e) -> int:
    s = c.lease(layer, e)
    assert s is not None
    c.demand(s)
    return s


def idx(c, s) -> int:
    return c.where(s)[1]


def release(c, admit=(), rel=()):
    c.apply(o.Decisions(admit=list(admit), release=list(rel)))


def heat_of_layer0(l0):
    h = [100.0] * 24
    h[: len(l0)] = l0
    return h


def test_reuse_order_unmapped_then_lingering_then_computed_coldest():  # test_states.cpp:163, without the pin
    c = fixture()
    assert [idx(c, leased(c, 0, e)) for e in range(4)] == [0, 1, 2, 3]
    release(c, [(0, 3)], [(0, 2), (0, 0), (0, 1)])
    c.apply(o.Decisions(host_evict=[(0, 3)], prefetch=[(9, 0, 7)]))
    assert idx(c, c.find(0, 7)) == 4

    def nxt(e):
        s = c.lease(0, e)
        assert s is not None
        return idx(c, s)

    assert [nxt(4), nxt(5), nxt(6)] == [5, 3, 2]
    assert c.find(0, 2) is None
    c.touch(c.find(0, 0))
    assert nxt(2) == 1
    assert c.lease(0, 1) is None
    c.end_waves([])
    c.set_heat(heat_of_layer0([0.25, 100, 2, 100, 1, 1, 3, 0.1]))
    assert c.transients() == [(0, 0), (0, 4), (0, 5), (0, 2), (0, 6)]
    assert nxt(1) == 0  # e0, the coldest (the engine's test pins it)
    assert nxt(3) == 5  # e4 before e5 at heat 1: the lower expert
    assert c.tier3_takes == 2


def test_stream_slots_reuse_order_without_map_entry_back_to_freed():  # test_states.cpp:206
    c = fixture()
    for e in range(4):
        leased(c, 0, e)
    release(c, [(0, 3)], [(0, 2), (0, 0), (0, 1)])
    s4, s5, s2 = c.stream_slot(0), c.stream_slot(0), c.stream_slot(0)
    assert [idx(c, s) for s in (s4, s5, s2)] == [4, 5, 2]
    assert c.find(0, 2) is None and c.state[s2] == o.TRANSIENT and c.transients() == []
    assert idx(c, c.lease(0, 6)) == 0
    with pytest.raises(RuntimeError):
        c.start_fill([])
    with pytest.raises(RuntimeError):
        c.end_stream([s4, c.find(0, 6)])
    with pytest.raises(RuntimeError):
        c.end_stream([s4, s4])
    c.end_waves([])
    c.end_stream([s5, s4, s2])
    assert all(c.state[s] == o.FREE for s in (s4, s5, s2))
    assert idx(c, c.stream_slot(0)) == 5
    assert idx(c, c.lease(0, 4)) == 4
    assert idx(c, c.stream_slot(0)) == 2
    assert idx(c, c.stream_slot(0)) == 1
    assert idx(c, c.stream_slot(0)) == 0  # tier 3: e6's slot, computed at end_waves
    assert c.find(0, 6) is None
    assert len(c.transients()) == 1
    assert c.stream_slot(0) is None


def test_stream_head_takes_a_touched_lingering_slot():  # test_states.cpp:259
    c = fixture()
    a, b = leased(c, 0, 0), leased(c, 0, 1)
    release(c, [], [(0, 0), (0, 1)])
    c.touch(a)
    with pytest.raises(RuntimeError):
        c.stream_head(b)
    lease = c.lease(0, 2)
    with pytest.raises(RuntimeError):
        c.stream_head(lease)
    c.stream_head(a)
    assert c.find(0, 0) is None and c.state[a] == o.TRANSIENT and (0, 0) not in c.transients()
    c.end_waves([])
    c.end_stream([a])
    assert c.state[a] == o.FREE and c.find(0, 1) == b


def test_lingering_hit_waits_for_end_waves():  # test_states.cpp:303
    c = fixture((2, 1, 1))
    a = leased(c, 0, 0)
    release(c, [], [(0, 0)])
    c.touch(a)
    assert c.state[a] == o.TRANSIENT and (0, 0) in c.transients()
    assert idx(c, c.lease(0, 1)) == 1
    assert c.lease(0, 2) is None
    c.end_waves([])
    assert idx(c, c.lease(0, 2)) == 0
    assert c.find(0, 0) is None


def test_end_waves_maps_each_slot_to_its_last_expert():  # test_states.cpp:324
    c = fixture((2, 1, 1))
    a, b = leased(c, 0, 0), leased(c, 0, 1)
    with pytest.raises(ValueError):
        c.end_waves([(a, (0, 6)), (b, (1, 0))])
    with pytest.raises(RuntimeError):
        c.end_waves([(a, (0, 6)), (a, (0, 7))])
    with pytest.raises(RuntimeError):
        c.end_waves([(a, (0, 6)), (b, (0, 6))])
    assert c.find(0, 0) == a
    c.end_waves([(a, (0, 5))])
    assert c.find(0, 0) is None and c.find(0, 5) == a and c.find(0, 1) == b
    assert c.lease(0, 0) == b
    assert c.lease(0, 1) == a


def test_unread_release_does_not_linger():  # test_states.cpp:107
    c = fixture((3, 1, 1))
    a = c.lease(0, 0)  # never demanded, no wave read
    w = c.lease(0, 1)  # read by a wave only
    c.wave_read(w, 0, 5)
    c.end_waves([(w, (0, 5))])
    release(c, [], [(0, 0), (0, 5)])
    assert c.find(0, 0) is None and c.state[a] == o.FREE
    with pytest.raises(RuntimeError):
        c.touch(a)
    assert c.find(0, 5) == w
    assert idx(c, c.lease(0, 2)) == 2
    assert idx(c, c.lease(0, 3)) == idx(c, a)


def test_prefetch_take_back_rejections_cancel():  # test_tick.cpp:102
    c = fixture((6, 4, 4), (1, 1, 3))
    c.apply(o.Decisions(prefetch=[(7, 0, 3)]))
    s = c.find(0, 3)
    assert c.state[s] == o.LOADING
    assert c.commit() == [(7, o.DONE, 4096, 0, 0, 0)] and c.state[s] == o.RESIDENT
    a = leased(c, 0, 1)
    release(c, [], [(0, 1)])
    c.apply(o.Decisions(prefetch=[(8, 0, 1)]))  # lingering: its own slot back, no read
    assert c.state[a] == o.LOADING
    assert c.commit() == [(8, o.DONE, 0, 0, 0, 0)] and c.state[a] == o.RESIDENT
    b = leased(c, 2, 0)
    c.apply(o.Decisions(admit=[(2, 0)], prefetch=[(9, 0, 1), (10, 2, 1)]))  # resident; class 2: 3 free, floor 3
    assert [(r[0], r[1]) for r in c.commit()] == [(9, o.CANCELLED), (10, o.CANCELLED)]
    assert c.state[b] == o.RESIDENT and c.find(2, 1) is None
    c.apply(o.Decisions(prefetch=[(12, 1, 3)]))
    t = c.find(1, 3)
    c.apply(o.Decisions(cancel=[12]))
    assert c.find(1, 3) is None and c.state[t] == o.LOADING
    assert [(r[0], r[1]) for r in c.commit()] == [(12, o.CANCELLED)] and c.state[t] == o.FREE


def test_cancelled_take_back_ends_cancelled_and_frees_its_slot():  # host_cache.cpp commit: kNoRead via finish
    c = fixture((6, 4, 4), (1, 1, 3))
    a = leased(c, 0, 1)
    release(c, [], [(0, 1)])
    k = c.classes[c.class_of_slot[a]]
    free_before = k.free
    c.apply(o.Decisions(prefetch=[(8, 0, 1)]))  # lingering: its own slot back, no read
    assert c.noread[a] and c.state[a] == o.LOADING
    c.apply(o.Decisions(cancel=[8]))
    assert c.commit() == [(8, o.CANCELLED, 0, 0, 0, 0)]
    assert c.state[a] == o.FREE and c.find(0, 1) is None and a in k.freed and k.free == free_before
    assert [idx(c, leased(c, 0, e)) for e in range(2, 7)] == [1, 2, 3, 4, 5]  # the never-used slots first
    assert leased(c, 0, 7) == a  # then the freed one: the class keeps all its slots


def test_fill_assignment_from_each_floor():  # test_fill.cpp:155
    c = fixture((5, 6), (2, 3))  # layer 0: class 0; layers 1 and 2: class 1
    c.apply(o.Decisions(prefetch=[(1, 0, 7)]))
    assert idx(c, c.find(0, 7)) == 0
    loads = [(10, 0, 0), (11, 1, 0), (12, 0, 1), (13, 1, 0), (14, 0, 7), (15, 1, 1), (16, 0, 2)]
    loads += [(17, 2, 0), (18, 0, 3), (19, 1, 2), (20, 0, 4)]
    c.start_fill(loads)
    for layer, e, cls, index in [(0, 0, 0, 2), (1, 0, 1, 3), (0, 1, 0, 3), (1, 1, 1, 4), (0, 2, 0, 4), (2, 0, 1, 5)]:
        s = c.find(layer, e)
        assert c.where(s) == (cls, index) and c.state[s] == o.LOADING
    assert all(c.find(*x) is None for x in [(0, 3), (0, 4), (1, 2)])
    rs = c.commit(0)
    assert sorted(r[0] for r in rs if r[1] == o.CANCELLED) == [13, 14, 18, 19, 20]
    assert idx(c, c.lease(0, 5)) == 1  # the reserve stays first in reuse order


def test_joined_fill_lands_done_or_raises_when_scheduled_to_fail():  # moe_step.cpp check_reads
    statuses = {0: o.DONE, 1: o.FAILED, 2: o.FAILED}
    c = fixture()
    c.timing = lambda kind, j: (5, statuses[j], 0.0, 0.0)
    c.start_fill([(10, 0, 0), (11, 0, 1), (12, 0, 2)])
    c.demand(c.find(0, 0))  # a join of a load scheduled done: done at the next commit, before its due tick
    assert [(r[0], r[1]) for r in c.commit(1)] == [(10, o.DONE)] and c.state[c.find(0, 0)] == o.RESIDENT
    assert [(r[0], r[1]) for r in c.commit(5)][:1] == [(11, o.FAILED)]  # not joined: fails at its due tick
    c = fixture()
    c.timing = lambda kind, j: (5, statuses[j], 0.0, 0.0)
    c.start_fill([(10, 0, 0), (11, 0, 1), (12, 0, 2)])
    c.demand(c.find(0, 1))
    with pytest.raises(RuntimeError, match="layer 0 expert 1: its Host Cache read failed"):
        c.commit(1)


def resident_fixture():  # (0, 3) and (0, 4) resident through admissions
    c = fixture()
    leased(c, 0, 3)
    leased(c, 0, 4)
    release(c, [(0, 3), (0, 4)])
    return c


def test_host_evict_of_a_tail_already_set_is_refused():  # host_cache.cpp:979-1002
    c = resident_fixture()
    c.apply(o.Decisions(tail_set=[(0, 3), (1, 5)]))  # (1, 5) has no slot: its bit waits for one
    assert c.tail[c.index(0, 3)] and c.tail[c.index(1, 5)]
    with pytest.raises(ValueError, match="tail"):
        c.check(o.Decisions(host_evict=[(0, 3)]))
    c.check(o.Decisions(host_evict=[(0, 4)]))


def test_host_evict_of_a_tail_set_in_the_same_decisions_is_refused():
    c = resident_fixture()
    with pytest.raises(ValueError, match="tail"):
        c.check(o.Decisions(host_evict=[(0, 4)], tail_set=[(0, 4)]))
    assert not c.tail[c.index(0, 4)]  # a refused Decisions changes nothing


def test_host_evict_of_a_tail_cleared_in_the_same_decisions_is_allowed():
    c = resident_fixture()
    c.apply(o.Decisions(tail_set=[(0, 3)]))
    c.apply(o.Decisions(host_evict=[(0, 3)], tail_clear=[(0, 3)]))
    assert c.find(0, 3) is None and not c.tail[c.index(0, 3)]


def test_tail_in_both_set_and_clear_still_refuses():
    c = resident_fixture()
    with pytest.raises(ValueError):
        c.check(o.Decisions(tail_set=[(0, 3)], tail_clear=[(0, 3)]))
    c.apply(o.Decisions(tail_set=[(0, 3)]))
    with pytest.raises(ValueError):
        c.check(o.Decisions(host_evict=[(0, 3)], tail_set=[(0, 3)], tail_clear=[(0, 3)]))


# --- the waves planner (test/moe/test_moe_waves.cpp): slots are (class, index) pairs here


def heat_of(pairs, rest=1.0):
    h = [rest] * 384
    for e, v in pairs:
        h[e] = float(np.float32(v))
    return h


def test_waves_full_waves_resorted_coldest_first():
    a, b = (0, 4), (0, 9)
    heat = heat_of({1: 0.5, 3: 0.2, 5: 0.9, 7: 0.1}.items())
    want = [(b, 3, 5), (a, 1, 7), (a, 7, 9), (b, 5, 11)]
    assert o.plan_waves([(a, 1), (b, 3)], [5, 7, 9, 11], heat) == want


def test_waves_partial_last_wave_on_the_coldest():
    a, b, c = (1, 0), (1, 1), (1, 2)
    heat = heat_of({2: 0.3, 4: 0.6, 6: 0.1, 10: 0.8, 11: 0.05, 12: 0.4}.items())
    want = [(c, 6, 10), (a, 2, 11), (b, 4, 12), (a, 11, 13)]
    assert o.plan_waves([(a, 2), (b, 4), (c, 6)], [10, 11, 12, 13], heat) == want
    assert o.plan_waves([(a, 2), (b, 4), (c, 6)], [10], heat) == [(c, 6, 10)]


def test_waves_ties_to_the_lower_id():
    a, b, c = (0, 0), (0, 1), (0, 2)
    assert o.plan_waves([(b, 3), (a, 1)], [5, 6, 8], heat_of([])) == [(a, 1, 5), (b, 3, 6), (a, 5, 8)]
    heat = heat_of({1: 0.5, 2: 0.1, 3: 0.1}.items())
    assert o.plan_waves([(a, 1), (b, 3), (c, 2)], [7, 8], heat) == [(c, 2, 7), (b, 3, 8)]


def test_waves_no_rest_and_no_first():
    assert o.plan_waves([((0, 0), 2)], [], heat_of([])) == []
    assert o.plan_waves([], [], heat_of([])) == []
    with pytest.raises(ValueError):
        o.plan_waves([], [3], heat_of([]))


def test_waves_two_classes_separately():
    a0, b0, a1 = (0, 0), (0, 1), (1, 0)
    heat = heat_of({2: 0.9, 4: 0.1, 3: 0.5}.items())
    out = o.plan_waves([(a0, 2), (b0, 4)], [6, 8, 10], heat) + o.plan_waves([(a1, 3)], [5, 7], heat)
    assert out == [(b0, 4, 6), (a0, 2, 8), (b0, 6, 10), (a1, 3, 5), (a1, 5, 7)]


# --- MOE's route (test/moe/test_moe_miss.cpp's HostRig({3, 1}, {12, 2}): class 0 the even experts, 3 slots, floor
# 1; class 1 the odd ones, 12 slots, floor 2; every layer but 39 all on the device; equal heat)


def rig():
    rc = np.array([e % 2 for _ in range(o.L) for e in range(o.E)], np.uint8)
    emu = o.HostCacheEmu(o.HostBudget(0, [[4096, 3, 1], [8192, 12, 2]], rc))
    return emu, o.MoeRoute(emu, stream_slots=4)


def late_step(emu, moe, picks, rows=1):
    tiers = moe.layer(39, picks, [False] * o.E, rows)
    emu.apply(o.Decisions(release=emu.transients()))  # every end releases (moe_step.cpp :1500)
    return tiers


def lingering_rig():
    emu, moe = rig()
    late_step(emu, moe, [60, 62, 64, 61, 63, 65])  # kFirst: 60, 62, 64 take class 0's 3 slots, then linger
    return emu, moe, emu.find(39, 60)


def test_route_leases_then_the_next_step_hits_lingering_slots():  # test_moe_miss.cpp:691
    emu, moe, _ = lingering_rig()
    assert all(emu.lingering(emu.find(39, e)) for e in (60, 62, 64, 61, 63, 65))
    assert late_step(emu, moe, [60, 62, 64, 61, 63, 65]) == [o.HOST] * 6
    assert moe.cov["lingering_hits"] == 6


def test_route_case_a_heads_below_the_offline_expert():  # test_moe_miss.cpp:921
    emu, moe, s60 = lingering_rig()
    tiers = moe.layer(39, [60, 62, 64, 66, 63, 65], [False] * o.E, 1)
    assert tiers.count(o.OFFLINE) == 1 and moe.cov["wave_reads"] == 1
    assert emu.find(39, 60) is None and emu.find(39, 66) == s60


def test_route_case_b_one_chain_from_the_lowest_head():  # test_moe_miss.cpp:956
    emu, moe, s60 = lingering_rig()
    tiers = moe.layer(39, [60, 62, 64, 58, 63, 65], [False] * o.E, 1)
    assert tiers.count(o.OFFLINE) == 1 and moe.cov["case_b"] == 1 and moe.cov["wave_reads"] == 1
    assert emu.find(39, 60) == s60 and emu.find(39, 58) is None


def test_route_case_b_32_rows_and_a_chunk_step():  # test_moe_miss.cpp:956, its 32-row and chunk subcases
    for rows in (32, 40):
        emu, moe, s60 = lingering_rig()
        late_step(emu, moe, [60, 62, 64, 56, 58, 66], rows)
        assert moe.cov["case_b"] == 1
        assert moe.cov["stream_reads" if rows > 32 else "wave_reads"] == 3  # 56 -> 58 -> 60 -> 66 in s60
        assert moe.cov["stream_heads"] == (rows > 32)
        if rows == 32:
            assert emu.find(39, 66) == s60 and emu.lingering(s60)
        else:
            assert emu.find(39, 66) is None and emu.state[s60] == o.FREE and s60 in emu.classes[0].freed


def test_route_no_lease_and_no_head_raises():  # test_moe_miss.cpp:1062, with take-backs instead of its pins
    rc = np.array([e % 2 for _ in range(o.L) for e in range(o.E)], np.uint8)
    emu = o.HostCacheEmu(o.HostBudget(0, [[4096, 3, 0], [8192, 12, 2]], rc))
    moe = o.MoeRoute(emu, stream_slots=4)
    late_step(emu, moe, [60, 62, 64, 61, 63, 65])
    emu.apply(o.Decisions(prefetch=[(o.FIRST_PREFETCH_ID + i, 39, e) for i, e in enumerate((60, 62, 64))]))
    assert all(emu.state[emu.find(39, e)] == o.LOADING for e in (60, 62, 64))  # class 0: nothing to lease
    with pytest.raises(RuntimeError, match="layer 39 expert 66: no reserve slot in its class to lease"):
        moe.layer(39, [66, 61, 63, 65, 1, 3], [False] * o.E, 1)


def test_route_chunk_step_streams_and_keeps_residents():  # test_moe_stream.cpp:128, test_moe_miss.cpp:734
    emu, moe = rig()
    emu.start_fill([(o.FIRST_PREFETCH_ID, 39, 20)])
    emu.commit(0)
    picks = [20 + 2 * j for j in range(8)] * 5
    tiers = late_step(emu, moe, picks, rows=40)
    assert tiers.count(o.HOST) == 5 and moe.cov["stream_slots"] == 2  # class 0's two never-used reserve slots
    assert moe.cov["stream_reads"] == 5  # the other five Offline Experts, two chains
    assert emu.state[emu.find(39, 20)] == o.RESIDENT
    assert all(emu.find(39, e) is None for e in range(22, 36, 2))  # streamed experts keep no map entry
    assert emu.transients() == []


# --- the 2.1 trace and the coverage check


def short_scenario(tmp_path):
    sc = next(s for s in o.scenarios() if s["name"] == "host-prompt-decode")
    sc = copy.deepcopy(sc)
    sc["script"]["segments"] = [["prompt", [40, 20], 5], ["sessions", [[0, 8, 4], [1, 6, 4]]]]
    return o.run(sc, tmp_path), sc


def test_trace_21_reads_back(tmp_path):
    r, sc = short_scenario(tmp_path)
    path = tmp_path / f"{sc['name']}.trace"
    data = path.read_bytes()
    assert len(data) <= 8 << 20
    assert data[8:12] == b"\x02\x00\x01\x00"  # 2.1
    recs = list(read_trace(path))
    steps = [x for x in recs if x[0] == "step"]
    ticks = [x for x in recs if x[0] == "tick"]
    assert len(steps) == r["totals"]["steps"] * o.L and len(ticks) == r["totals"]["ticks"]
    assert all(h["flags"] & 0b1011 == 0b1011 for _, h, *_ in steps)
    assert any(h["flags"] & 4 and rows is not None for _, h, _, _, _, rows in steps)  # a mixed step
    # A Host tick record (type 3) right after every tick record, and the records end the file exactly.
    off, types = 128, []
    while off < len(data):
        size, typ = int.from_bytes(data[off : off + 4], "little"), int.from_bytes(data[off + 4 : off + 6], "little")
        types.append(typ)
        off += size
    assert off == len(data)
    assert all(types[i + 1] == 3 for i, t in enumerate(types) if t == 2) and types.count(3) == len(ticks)
    assert (tmp_path / f"{sc['name']}.hostloads").stat().st_size == 8 * r["host_loads"]["count"]


def committed_capped():
    paths = sorted(o.GOLDEN.glob("host-*.json")) + sorted(o.GOLDEN.glob("tiered-*.json"))
    return [json.loads(p.read_text()) for p in paths]


def test_check_capped_passes_on_the_committed_scenarios():
    capped = committed_capped()
    assert len(capped) >= 5
    o.check_capped(capped)


ZEROED = {
    "lingering_hit": [("coverage", "lingering_hits")],
    "waves": [("coverage", "tier3_takes")],
    "failed_fill": [("host_results", "failed")],
    "join": [("coverage", "joins")],
    "stream": [("coverage", "stream_slots")],
    "prompt_release": [("coverage", "prompt_steps_released")],
    "prompt_ticks": [("coverage", "prompt_ticks")],
    "mixed_step": [("coverage", "mixed_steps")],
    "promotions": [("totals", "promotions")],
    "chunk_steps": [("coverage", "chunk_steps")],
    "victim_ties": [("coverage", "victim_ties")],
    "chunk_only_ticks": [("coverage", "chunk_only_ticks")],
} | {k: [("coverage", k)] for k in set(o.TIERED_COVERAGE) - {"chunk_only_ticks", "chunk_only_host_decisions"}}


@pytest.mark.parametrize("target", sorted(ZEROED))
def test_check_capped_fails_without_each_target(target):
    capped = committed_capped()
    for r in capped:
        if target in r["targets"]:
            for a, b in ZEROED[target]:
                r[a][b] = 0
    with pytest.raises(AssertionError):
        o.check_capped(capped)


def test_check_capped_refuses_host_decisions_at_chunk_only_ticks():
    capped = committed_capped()
    next(r for r in capped if "chunk_only_ticks" in r["targets"])["coverage"]["chunk_only_host_decisions"] = 1
    with pytest.raises(AssertionError):
        o.check_capped(capped)


def test_check_capped_needs_offline_and_host_picks():
    for tier in (o.HOST, o.OFFLINE):
        capped = committed_capped()
        capped[0]["coverage"]["tiers"][tier] = 0
        with pytest.raises(AssertionError):
            o.check_capped(capped)


# --- TieredOracle (docs/architecture.md § 10.2, "`tiered`, as built", rules 1-14), on hand-made cases: full
# dimensions, 4 Expert Cache slots a layer (3 Hot Experts and a spare), layers 0 and 1 with the profile P (Hot: 5, 6
# and 7; 7 the coldest, so the tail), the other layers all 0 (Hot: 0, 1 and 2). Host class 0 holds layers 0 and 1,
# class 1 the rest with no room (slots = floor = 1), so the gates are on.

P = {5: 100, 6: 90, 7: 80, 20: 50, 21: 40, 22: 30, 23: 20, 24: 10}  # heat = count * 512 / 420
F = o.FIRST_PREFETCH_ID
R = 20_000_000  # uniform()'s slot bytes: the Coded record, and the credit's R
B = o.TIERED["swap_io_budget"]


def tiered_rig(slots0=772, floor0=4, rest=(1, 1), tiered=None, strata=None, cfp=False, tail_keep=None):
    counts = np.zeros((o.L, o.E), np.uint64)
    for layer in (0, 1):
        for e, n in P.items():
            counts[layer, e] = n
    t = o.TieredOracle(dict(o.STRATA, **(strata or {})), dict(o.TIERED, **(tiered or {})))
    b = o.uniform(4)
    t.initial(b["cache_bytes"], b["slot_bytes"], counts)
    rc = np.array([0 if i < 2 * o.E else 1 for i in range(o.L * o.E)], np.uint8)
    fill = t.host_initial(o.HostBudget(0, [[4096, slots0, floor0], [8192, *rest]], rc, cfp))
    return t, fill


def settle(t, fill, failed=(), tokens=1):
    """Tick 1: the initial loads land done, the fill done except the (layer, expert)s in failed."""
    results = [(pid, o.DONE, 0, 0, 0, 0) for pid, _, _ in t.placed]
    results += [(pid, o.FAILED if (layer, e) in failed else o.DONE, 0, 0, 0, 0) for pid, layer, e in fill]
    return t.decide(tokens, results, [])


def step(t, picks0=(), picks1=(), rows=1, phase=o.DECODE):
    """One step of `rows` rows: layers 0 and 1 pick picks0 and picks1 (padded to k), the others 0-5; all on CPU."""
    experts = np.tile(np.arange(o.K, dtype=np.int16), (o.L, rows))
    for layer, picks in ((0, picks0), (1, picks1)):
        row = list(picks) + [e for e in range(30, 40) if e not in picks][: o.K - len(picks)]
        experts[layer] = np.tile(np.array(row, np.int16), rows)
    t.observe_step([(1, i, phase) for i in range(rows)], experts, np.zeros_like(experts, np.uint8))


def refs(layer, es):
    return [(layer, e) for e in es]


def test_tiered_rule1_gates_on_iff_some_class_cannot_hold_its_records():
    assert tiered_rig()[0].gates
    assert not tiered_rig(rest=(38 * o.E + 1, 1))[0].gates  # every class holds its records: strata's swaps
    t, _ = tiered_rig(rest=(38 * o.E + 1, 1))
    t.host_initial(o.HostBudget(0, [], np.zeros(o.L * o.E, np.uint8)))
    assert not t.gates


def test_tiered_rule2_mirror_from_results_and_bad_ids():
    t, fill = tiered_rig()
    settle(t, fill, failed=[(0, 20)])
    assert t.mirror[20] == o.M_NONE and t.mirror[21] == o.M_RESIDENT
    with pytest.raises(ValueError, match="unknown or repeated"):
        t.decide(1, [(fill[0][0], o.DONE, 0, 0, 0, 0)], [])  # repeated
    with pytest.raises(ValueError, match="unknown or repeated"):
        t.decide(1, [(F + 10_000, o.DONE, 0, 0, 0, 0)], [])


def test_tiered_rule2_bad_transients_change_nothing():
    t, fill = tiered_rig()
    for bad in ([(0, 20), (0, 20)], [(40, 0)], [(0, 384)]):
        with pytest.raises(ValueError, match="Tick.transients"):
            t.decide(1, [(fill[0][0], o.DONE, 0, 0, 0, 0)], bad)
    assert t.counter == 0 and fill[0][0] in t.open  # its Result is still pending: nothing was applied
    settle(t, fill)
    assert not t.open and t.counter == 1


def test_tiered_rule3_fill_tails_first_then_the_other_initial_loads_coldest_first():
    _, fill = tiered_rig()  # class 0: 768 records, 768 slots above the floor
    assert [p[0] for p in fill] == list(range(F, F + 768))
    # rank over the records that are not initial loads plus each layer's tail (7), hottest first, lower index on ties
    assert fill[:12] == [
        (F + i, layer, e)
        for i, (layer, e) in enumerate(
            [(0, 7), (1, 7), (0, 20), (1, 20), (0, 21), (1, 21), (0, 22), (1, 22), (0, 23), (1, 23), (0, 24), (1, 24)]
        )
    ]
    assert fill[12][1:] == (0, 0)
    assert [p[1:] for p in fill[-4:]] == [(0, 6), (1, 6), (0, 5), (1, 5)]  # then the rest, coldest first
    _, fill = tiered_rig(slots0=768)  # 764 above the floor: the first pass's 764 records, no room for 5 and 6
    assert len(fill) == 764 and not {(0, 5), (0, 6), (1, 5), (1, 6)} & {p[1:] for p in fill}


def test_tiered_rule4_only_transients_of_short_steps_are_candidates():
    t, fill = tiered_rig()
    settle(t, fill, failed=[(0, 20), (0, 21)])
    step(t, [20])  # 1 row: its picks are marked
    step(t, [21], rows=33)  # a chunk step: not marked
    d = t.decide(1, [], [(0, 21), (0, 20)])
    assert d.admit == [(0, 20)] and d.release == [(0, 21)]
    step(t, [21], rows=33)
    d = t.decide(1, [], [(0, 21)])  # chunk-only
    assert d.admit == [] and d.release == [(0, 21)] and t.cov["chunk_only_ticks"] == 2  # tick 1 had no step


def test_tiered_rule5_6_free_count_ema_and_target():
    t, fill = tiered_rig(tiered={"reserve_max": 0.05})  # hi = floor(0.05 * 772) = 38
    settle(t, fill, failed=refs(0, range(20, 25)))
    assert t.free(0) == 772 - 763 and t.target == [4, 1]  # the fill's 768 less 5 failed; the floors
    seq = []
    for trans in ([], refs(0, range(20, 25)), refs(0, range(20, 25)), refs(0, range(20, 25)), []):
        t.decide(1, [], trans)  # unmarked transients: released, counted in the EMA
        seq.append((t.ema[0], t.target[0]))
    # ema <- 0.5 ema + 0.5 n: 0, 2.5, 3.75, 4.375, 2.1875; target ceil(1.5 * ema) within [4, 38]: 4, 4, 6, 7, 4
    assert seq == [(0.0, 4), (2.5, 4), (3.75, 6), (4.375, 7), (2.1875, 4)]
    t, fill = tiered_rig()  # hi = max(4, floor(0.02 * 772)) = 15
    settle(t, fill)
    t.decide(1, [], refs(0, range(300, 340)))
    assert t.target[0] == 15


def test_tiered_rule7_tails_follow_the_coldest_hot_expert():
    t, fill = tiered_rig()
    d = settle(t, fill)
    assert d.tail_set == [(0, 7), (1, 7)] + [(layer, 0) for layer in range(2, o.L)] and d.tail_clear == []
    step(t, [7], rows=13)  # 7: 97.5 + 13 > 6's 109.7
    d = t.decide(1, [], [])
    assert d.tail_set == [(0, 6)] and d.tail_clear == [(0, 7)]
    t, fill = tiered_rig(tiered={"tail_keep": 2})
    assert settle(t, fill).tail_set[:4] == [(0, 6), (0, 7), (1, 6), (1, 7)]
    t, fill = tiered_rig(rest=(38 * o.E + 1, 1))  # gates off: no tails
    d = settle(t, fill)
    assert d.tail_set == [] and d.tail_clear == []


def admission_rig(**tiered):
    """Class 0 without room: target ceil(4.0 * 2.5) = 10 above 9 free; transients 20-24 picked in one row."""
    t, fill = tiered_rig(tiered={"reserve_gain": 4.0, "reserve_max": 0.05, **tiered})
    settle(t, fill, failed=refs(0, range(20, 25)))
    step(t, [20, 21, 22, 23, 24])
    return t


def test_tiered_rules8_9_10_admission_cases_and_the_eviction_order():
    t = admission_rig()
    d = t.decide(1, [], refs(0, [24, 23, 22, 21, 20]))
    assert d.admit == refs(0, [20, 21, 22, 23, 24])  # hottest first
    # case 2: the non-tail duplicates of class 0 (both layers), hottest first, the lower (layer, expert) on ties (7
    # is the tail); case 3: the coldest unique (heat 0, the lowest index), colder than heat_t - 1; then the
    # reserve's: free 9 < 10, the next unique.
    assert d.host_evict == [(0, 5), (1, 5), (0, 6), (1, 6), (0, 0), (0, 1)]
    assert d.release == []
    assert [t.cov[k] for k in ("admit_room", "admit_duplicate", "admit_unique", "reserve_evictions")] == [0, 4, 1, 1]


def test_tiered_rule9_case3_refuses_below_the_margin_and_case1_needs_room():
    t = admission_rig(host_bonus=60.0)  # 20-23 take the 4 duplicates' places; 24: 12.19 + 1 is not above 0 + 60
    d = t.decide(1, [], refs(0, [24, 23, 22, 21, 20]))
    assert d.admit == refs(0, [20, 21, 22, 23]) and d.host_evict == [(0, 5), (1, 5), (0, 6), (1, 6), (0, 0)]
    assert d.release == [(0, 24)] and t.cov["admit_refused"] == 1
    t, fill = tiered_rig()  # target 4, free 9 - 5 transients: room for each
    settle(t, fill, failed=refs(0, range(20, 25)))
    step(t, [20, 21, 22, 23, 24])
    d = t.decide(1, [], refs(0, [24, 23, 22, 21, 20]))
    assert d.admit == refs(0, [20, 21, 22, 23, 24]) and d.host_evict == [] and t.cov["admit_room"] == 5


def test_tiered_rule10_no_reserve_evictions_at_a_chunk_only_tick():
    t, fill = tiered_rig(tiered={"reserve_gain": 4.0, "reserve_max": 0.05})
    settle(t, fill, failed=refs(0, range(20, 25)))
    step(t, [20], rows=40)
    d = t.decide(1, [], refs(0, range(20, 25)))  # target 10 > free 9, but only a chunk step since the last tick
    assert d.host_evict == [] and d.admit == [] and t.cov["chunk_only_host_decisions"] == 0


def test_tiered_rule11_credit():
    t, fill = tiered_rig()
    settle(t, fill)
    assert t.credit == B
    t.decide(3, [], [])
    assert t.credit == 4 * B
    t.decide(100, [], [])
    assert t.credit == 4 * R  # capped at 4 records
    t, fill = tiered_rig(rest=(38 * o.E + 1, 1))
    settle(t, fill)
    assert t.credit == 0  # gates off: no credit


def test_tiered_rule12_tail_prefetch_takes_a_duplicates_place_and_pays_its_record():
    t, fill = tiered_rig(slots0=768)  # 764 loaded, without 5 and 6: free 4 = the target, no room
    settle(t, fill)
    step(t, [7], rows=13)  # the tail moves to 6, which has no copy
    d = t.decide(1, [], [])
    assert d.tail_set == [(0, 6)] and d.host_evict == [(0, 7)]  # 7, a duplicate now
    assert d.prefetch == [(F + 764, 0, 6)] and t.credit == 2 * B - 4096


def test_tiered_rule12_no_prefetch_without_credit_or_at_a_chunk_only_tick():
    t, fill = tiered_rig(slots0=768, tiered={"swap_io_budget": 4000})  # below class 0's 4,096 slot bytes
    settle(t, fill)
    step(t, [7], rows=13)
    d = t.decide(0, [], [])
    assert d.prefetch == [] and d.host_evict == []
    t, fill = tiered_rig(slots0=768)
    settle(t, fill)
    step(t, [7], rows=40)  # chunk-only: no place without an eviction
    d = t.decide(1, [], [])
    assert d.tail_set == [(0, 6)] and d.prefetch == [] and d.host_evict == []


def swap_rig(failed=(), **kw):
    """Candidates: layer 0's 20 at 60.95 + 64, layer 1's 20 at 60.95 + 96, against the victim 7 (97.5 * 1.25 + 1)."""
    t, fill = tiered_rig(**kw)
    settle(t, fill, failed=failed)
    for _ in range(2):
        step(t, [20], [20], rows=32)
    step(t, [], [20], rows=32)
    return t


def test_tiered_rule13_swaps_by_gain_until_the_credit_stops_them():
    t = swap_rig()
    d = t.decide(4, [], [])  # credit 5 B: one record and a bit
    assert d.promote == [(121, 1, 20, 7)]  # layer 1 first: the larger gain
    assert t.credit == 5 * B - R and t.cov["credit_stops"] == 1 and t.cov["gain_order"] == 0
    t = swap_rig()
    d = t.decide(9, [], [])  # 10 B: both
    assert d.promote == [(121, 1, 20, 7), (122, 0, 20, 7)] and t.cov["gain_order"] == 1


def test_tiered_rule13_backlog_holds_every_swap():
    for queued, n in [(2 * R, 1), (2 * R + 1, 0)]:
        t = swap_rig()
        assert len(t.decide(4, [], [], (0, queued, 0)).promote) == n


def test_tiered_rule13_g3_waits_for_the_victims_copy_and_its_prefetch_goes_first():
    t, fill = tiered_rig()
    assert settle(t, fill, failed=[(1, 7)]).prefetch == [(F + 768, 1, 7)]  # the tail's copy, at once (room)
    for _ in range(2):
        step(t, [20], [20], rows=32)
    step(t, [], [20], rows=32)
    d = t.decide(4, [], [])
    assert d.promote == [(121, 0, 20, 7)] and t.cov["g3_waits"] == 1  # layer 1's victim 7 is still loading
    assert t.credit == 5 * B - 4096 - R


def test_tiered_rule13_cost_counts_the_new_tails_missing_record():
    budget = 10_001_000  # credit 2 * budget = 20,002,000: a record, not a record and a 4,096 B Host record
    for failed, want in [((), [(121, 1, 20, 7)]), ([(1, 6)], [])]:  # after the swap 6 is layer 1's tail
        t = swap_rig(failed=failed, tiered={"swap_io_budget": budget})
        assert t.decide(1, [], []).promote == want  # and layer 0 waits behind layer 1: strict gain order


def test_tiered_rule13_g1_refuses_a_hit_without_a_copy():
    t = swap_rig(failed=[(0, 20), (1, 20)], cfp=True)
    d = t.decide(0, [], [(0, 20)])  # (0, 20): admitted (room), then resident; layer 1's 20: no copy, no transient
    assert d.admit == [(0, 20)] and d.promote == [(121, 0, 20, 7)]  # cost 0 with the copies feeding
    assert t.cov["g1_refused"] == 1 + 38  # and layers 2-39's hit 3


def chunk_heated(failed=(), **kw):
    """copies_feed_promotions; layer 0's 20 at 60.95 + 80 from two chunk steps (no marks): a swap past 7's 122.9."""
    t, fill = tiered_rig(cfp=True, **kw)
    settle(t, fill, failed=failed)
    step(t, [20], rows=40)
    step(t, [20], rows=40)
    return t


def test_tiered_rule13_g1_takes_an_unadmitted_transient_and_rule5_pins_it():
    t = chunk_heated(failed=[(0, 20)])  # class 0: 767 resident, free 5
    d = t.decide(0, [], [(0, 20)])  # chunk-only: (0, 20) is no candidate and is released, but G1 takes it
    assert d.admit == [] and d.release == [(0, 20)] and d.promote == [(121, 0, 20, 7)]
    t.decide(0, [], [])
    assert t.free(0) == 772 - 767 - 1  # the swap in flight pins (0, 20)'s slot
    step(t, [20])
    d = t.decide(0, [], [(0, 20)])  # no room (free 4 - 1 < target 4): it takes the duplicate (0, 5)'s place
    assert d.admit == [(0, 20)] and d.host_evict == [(0, 5)]
    assert t.free(0) == 5  # pinned -> resident: the eviction's slot is the only change


def test_tiered_rule8_never_evicts_the_candidate_of_a_swap_in_flight():
    t = chunk_heated(failed=[(0, 300), (0, 301)], tiered={"reserve_gain": 1000.0, "reserve_max": 1.0})
    assert t.decide(0, [], []).promote == [(121, 0, 20, 7)]  # from the resident (0, 20)
    step(t, [])
    d = t.decide(0, [], [(0, 300), (0, 301)])  # not picked: released; ema 1, target 772: evict all evictable
    assert d.host_evict[:5] == [(0, 5), (1, 5), (0, 6), (1, 6), (0, 0)]  # duplicates first (rule 10)
    assert (0, 20) not in d.host_evict and len(d.host_evict) == 766 - 2 - 1  # less the tails (l, 7), (0, 20)


def test_tiered_rule13_g1_judges_the_copies_after_the_ticks_host_evictions():
    t = chunk_heated(failed=[(0, 300), (0, 301)], tiered={"reserve_gain": 1000.0, "reserve_max": 1.0})
    step(t, [])  # not chunk-only: the reserve evicts everything evictable, (0, 20) included
    d = t.decide(0, [], [(0, 300), (0, 301)])
    assert (0, 20) in d.host_evict and d.promote == []


def test_tiered_rule10_reserve_evicts_duplicates_then_uniques_up_to_the_target():
    t, fill = tiered_rig(tiered={"reserve_gain": 5.0, "reserve_max": 0.05})
    settle(t, fill, failed=refs(0, range(300, 306)))  # free 4 + 6
    step(t, [])
    d = t.decide(1, [], refs(0, range(300, 306)))  # not picked: ema 3, target 15: five evictions
    assert d.host_evict == [(0, 5), (1, 5), (0, 6), (1, 6), (0, 0)] and d.admit == []
    assert t.free(0) == t.target[0] == 15


def test_tiered_rule13_inflight_limit():
    t = swap_rig(strata={"max_inflight": 1})
    assert t.decide(9, [], []).promote == [(121, 1, 20, 7)]


def test_tiered_rule14_release_in_transient_order_and_gates_off_swaps_ascending():
    t = swap_rig(rest=(38 * o.E + 1, 1))  # gates off: strata's swaps, ascending layers, no credit
    d = t.decide(1, [], [(0, 300), (0, 299)])
    assert d.promote == [(121, 0, 20, 7), (122, 1, 20, 7)] and d.release == [(0, 300), (0, 299)]
