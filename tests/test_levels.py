"""Tests for ``geometor.levels``."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import sympy as sp
from geometor.divine.golden import (
    find_chains_in_sections,
    find_golden_sections_in_model,
    is_section_golden,
    unpack_chains,
)
from geometor.model.element import _compute_approx_coords

from geometor.levels import (
    D2Orbit,
    build_level,
    certify_golden_triples,
    extract_chains_from_triples,
    extract_progressive_ranges,
    extract_progressive_ranges_from_triples,
    intersect_line_structures,
    load_or_build_sigs,
    order_pairs_round_robin,
    order_pairs_symmetric,
    partition_d2_orbits,
    reconstruct_section_points,
    screen_golden_triples_1d,
)
from geometor.levels.app import build_parser
from geometor.levels.field_render import (
    _tonemap_rgb,
    accum_circles,
    accum_points,
    accum_segments,
)
from geometor.levels.l3_fast_scan import _save_tier_b_npz


def test_level_1_and_2_counts() -> None:
    """Level 1 and Level 2 produce exact canonical point/line/circle counts."""
    m1 = build_level(1)
    assert len(m1.points) == 6
    assert len(m1.lines) == 1
    assert len(m1.circles) == 2

    m2 = build_level(2)
    assert len(m2.points) == 203
    assert len(m2.lines) == 10
    assert len(m2.circles) == 16


def test_level_3_pair_orderings_complete_and_unique() -> None:
    """Both round-robin and symmetric orderings cover all 20,503 unique pairs."""
    m2 = build_level(2)
    pts = m2.points
    expected = len(pts) * (len(pts) - 1) // 2

    rr = order_pairs_round_robin(pts)
    assert len(rr) == expected
    assert len({frozenset(p) for p in rr}) == expected
    assert rr[0] == (pts[0], pts[1])
    assert rr[1] == (pts[1], pts[2])

    sym = order_pairs_symmetric(pts)
    assert len(sym) == expected
    assert len({frozenset(p) for p in sym}) == expected


def test_c_golden_kernel_matches_bruteforce() -> None:
    """Compiled C two-pointer kernel matches exact brute-force screening."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    pts = sorted(
        [
            0.0,
            1.0,
            1.0 + phi,
            1.0 + 2.0 * phi,
            2.0,
            2.0 + 1.0 / phi,
            2.0 + 1.0 / phi + 1e-13,
            3.5,
            3.5 + phi * 1.5,
            3.5 + phi * 1.5 + 1e-6,  # near-miss (should be rejected)
            7.0,
            10.0,
            10.0 + 1.0,
            10.0 + 1.0 + phi,
            10.0 + 1.0 + phi + phi**2,
        ]
    )
    arr = np.asarray(pts, dtype=np.float64)
    rel_tol = 1e-10
    abs_tol = 1e-12

    ci, cj, ck = screen_golden_triples_1d(arr, rel_tol=rel_tol, abs_tol=abs_tol, use_c=True)
    c_set = set(zip(ci.tolist(), cj.tolist(), ck.tolist()))

    ni, nj, nk = screen_golden_triples_1d(arr, rel_tol=rel_tol, abs_tol=abs_tol, use_c=False)
    np_set = set(zip(ni.tolist(), nj.tolist(), nk.tolist()))

    bf_set: set[tuple[int, int, int]] = set()
    n = len(arr)
    for i in range(n - 2):
        for j in range(i + 1, n - 1):
            d1 = arr[j] - arr[i]
            if d1 <= 1e-12:
                continue
            for k in range(j + 1, n):
                d2 = arr[k] - arr[j]
                for ratio in (1.0 / phi, phi):
                    gap = ratio * d1
                    tol = rel_tol * gap + abs_tol
                    if abs(d2 - gap) <= tol:
                        bf_set.add((i, j, k))

    assert c_set == bf_set
    assert np_set == bf_set
    assert len(c_set) > 0


def test_fast_scanner_matches_level_2_exact() -> None:
    """Fast 2-stage scanner matches exact Level 2 explicit golden sections and chains."""
    m2 = build_level(2)
    ref_sections, ref_by_line = find_golden_sections_in_model(m2, include_collinear=False)
    ref_chains = unpack_chains(find_chains_in_sections(ref_sections))
    ref_hist: dict[int, int] = {}
    for ch in ref_chains:
        clen = len(ch.sections)
        ref_hist[clen] = ref_hist.get(clen, 0) + 1

    lines_srepr = [sp.srepr(ln) for ln in m2.lines]
    circles_srepr = [sp.srepr(c) for c in m2.circles]
    lsigs = np.asarray([_compute_approx_coords(ln) for ln in m2.lines], dtype=np.float64)
    csigs = np.asarray([_compute_approx_coords(c) for c in m2.circles], dtype=np.float64)

    total_mp50 = 0
    total_exact = 0
    total_chains = 0
    merged_hist: dict[int, int] = {}

    for li, line_obj in enumerate(m2.lines):
        lpts = intersect_line_structures(
            li,
            lines_srepr[li],
            lines_srepr,
            circles_srepr,
            lsigs,
            csigs,
            verify_collisions=True,
        )
        cand = screen_golden_triples_1d(lpts.s)
        res_mp = certify_golden_triples(
            li, line_obj, lpts, cand, lines_srepr, circles_srepr, mode="mp50"
        )
        res_ex = certify_golden_triples(
            li, line_obj, lpts, cand, lines_srepr, circles_srepr, mode="exact"
        )
        assert res_ex.n_exact == len(ref_by_line[line_obj])
        assert res_mp.n_mp50 == res_ex.n_exact
        assert res_ex.n_sympy_false_pos == 0

        csum = extract_chains_from_triples(res_ex.triples)
        line_ref_chains = unpack_chains(find_chains_in_sections(ref_by_line[line_obj]))
        line_ref_hist: dict[int, int] = {}
        for ch in line_ref_chains:
            clen = len(ch.sections)
            line_ref_hist[clen] = line_ref_hist.get(clen, 0) + 1
        assert csum.n_chains == len(line_ref_chains)
        assert csum.chain_hist == dict(sorted(line_ref_hist.items()))

        total_mp50 += res_mp.n_mp50
        total_exact += res_ex.n_exact
        total_chains += csum.n_chains
        for clen, cnt in csum.chain_hist.items():
            merged_hist[clen] = merged_hist.get(clen, 0) + cnt

    assert total_exact == len(ref_sections)
    assert total_mp50 == len(ref_sections)
    assert total_chains == len(ref_chains)
    assert dict(sorted(merged_hist.items())) == dict(sorted(ref_hist.items()))


def _l3_structures_path() -> Path:
    return Path(__file__).resolve().parents[1] / "runs" / "l3_structures.json"


def test_d2_orbit_partition_bijective() -> None:
    """D2 orbit partition covers all 17,562 Level 3 lines bijectively into 4,449 orbits."""
    s_path = _l3_structures_path()
    if not s_path.exists():
        pytest.skip("runs/l3_structures.json not present")

    lines_srepr, _, lsigs, _ = load_or_build_sigs(s_path, workers=4)
    orbits = partition_d2_orbits(lsigs)

    assert len(lines_srepr) == 17_562
    assert len(orbits) == 4_449
    seen: list[int] = []
    for orbit in orbits:
        assert 1 <= orbit.multiplicity <= 4
        assert len(orbit.members) == orbit.multiplicity
        seen.extend(orbit.members)
    assert len(seen) == 17_562
    assert set(seen) == set(range(17_562))


def test_l3_line0_and_line1_exact_point_counts() -> None:
    """Level 3 line 0 and line 1 match prior pure-SymPy exact point counts."""
    s_path = _l3_structures_path()
    if not s_path.exists():
        pytest.skip("runs/l3_structures.json not present")

    lines_srepr, circles_srepr, lsigs, csigs = load_or_build_sigs(s_path, workers=4)

    p0 = intersect_line_structures(0, lines_srepr[0], lines_srepr, circles_srepr, lsigs, csigs)
    assert p0.n_pts == 31_627

    p1 = intersect_line_structures(1, lines_srepr[1], lines_srepr, circles_srepr, lsigs, csigs)
    assert p1.n_pts == 58_650


def test_tier_b_npz_roundtrip_exact(tmp_path: Path) -> None:
    """Tier B compressed .npz provenance reconstructs exact SymPy golden sections."""
    m2 = build_level(2)
    lines_srepr = [sp.srepr(ln) for ln in m2.lines]
    circles_srepr = [sp.srepr(c) for c in m2.circles]
    lsigs = np.asarray([_compute_approx_coords(ln) for ln in m2.lines], dtype=np.float64)
    csigs = np.asarray([_compute_approx_coords(c) for c in m2.circles], dtype=np.float64)

    checked = 0
    for li, line_obj in enumerate(m2.lines):
        lpts = intersect_line_structures(
            li, lines_srepr[li], lines_srepr, circles_srepr, lsigs, csigs
        )
        cand = screen_golden_triples_1d(lpts.s)
        res = certify_golden_triples(
            li, line_obj, lpts, cand, lines_srepr, circles_srepr, mode="exact"
        )
        if not res.triples:
            continue
        npz_path = tmp_path / f"orbit_{li:04d}.npz"
        _save_tier_b_npz(npz_path, D2Orbit(li, li, (li,), 1), lpts, res.triples)
        pts = reconstruct_section_points(npz_path, 0, lines_srepr, circles_srepr)
        assert is_section_golden(pts)
        checked += 1
    assert checked > 0


def test_extract_progressive_ranges_synthetic() -> None:
    """Synthetic expanding (k=5) and contracting (k=3) ladders extract cleanly."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    exp_gaps = [phi**m for m in range(5)]
    exp_s = [0.0]
    for g in exp_gaps:
        exp_s.append(exp_s[-1] + g)

    con_gaps = [phi**2, phi, 1.0]
    con_s = [100.0]
    for g in con_gaps:
        con_s.append(con_s[-1] + g)

    pt_s = np.asarray([*exp_s, *con_s], dtype=np.float64)
    triples_list: list[tuple[int, int, int]] = []
    # 5 expanding segments -> 4 consecutive expanding triples
    for i in range(len(exp_s) - 2):
        triples_list.append((i, i + 1, i + 2))
    # 3 contracting segments -> 2 consecutive contracting triples
    off = len(exp_s)
    for i in range(len(con_s) - 2):
        triples_list.append((off + i, off + i + 1, off + i + 2))
    triples = np.asarray(triples_list, dtype=np.int32)

    hist_exp, hist_con, longs, branches = extract_progressive_ranges_from_triples(
        triples,
        pt_s,
        min_segments=3,
        top_min_segments=3,
    )
    assert branches == 0
    assert hist_exp == {5: 1}
    assert hist_con == {3: 1}
    assert len(longs) == 2

    exp_rec = next(item for item in longs if item["direction"] == "expanding")
    assert exp_rec["k_segments"] == 5
    assert exp_rec["point_indices"] == [0, 1, 2, 3, 4, 5]
    assert math.isclose(float(exp_rec["span"]), sum(exp_gaps), rel_tol=1e-12)

    con_rec = next(item for item in longs if item["direction"] == "contracting")
    assert con_rec["k_segments"] == 3
    assert con_rec["point_indices"] == [6, 7, 8, 9]
    assert math.isclose(float(con_rec["span"]), sum(con_gaps), rel_tol=1e-12)


def test_extract_progressive_ranges_level2_npz(tmp_path: Path) -> None:
    """Level 2 Tier B .npz archives produce deterministic unbranched progressive ranges."""
    m2 = build_level(2)
    lines_srepr = [sp.srepr(ln) for ln in m2.lines]
    circles_srepr = [sp.srepr(c) for c in m2.circles]
    lsigs = np.asarray([_compute_approx_coords(ln) for ln in m2.lines], dtype=np.float64)
    csigs = np.asarray([_compute_approx_coords(c) for c in m2.circles], dtype=np.float64)

    for li, line_obj in enumerate(m2.lines):
        lpts = intersect_line_structures(
            li, lines_srepr[li], lines_srepr, circles_srepr, lsigs, csigs
        )
        cand = screen_golden_triples_1d(lpts.s)
        res = certify_golden_triples(
            li, line_obj, lpts, cand, lines_srepr, circles_srepr, mode="exact"
        )
        if not res.triples:
            continue
        _save_tier_b_npz(
            tmp_path / f"orbit_{li:04d}.npz",
            D2Orbit(li, li, (li,), 1),
            lpts,
            res.triples,
        )

    summary = extract_progressive_ranges(tmp_path, min_segments=3, top_min_segments=3)
    assert summary["total_branch_vertices"] == 0
    assert int(summary["total_ranges_expanded"]) > 0
    assert int(summary["max_k_segments"]) >= 3
    assert len(summary["top_ranges"]) > 0  # type: ignore[arg-type]


def test_cli_ranges_l3_parser() -> None:
    """CLI parser exposes ranges-l3 with expected positional and optional flags."""
    args = build_parser().parse_args(
        ["ranges-l3", "sections", "--min-segments", "3", "--top-k", "10"]
    )
    assert args.command == "ranges-l3"
    assert args.sections_dir == Path("sections")
    assert args.min_segments == 3
    assert args.top_k == 10
    assert args.top_min_segments == 10


def test_field_render_accumulators_and_tonemap() -> None:
    """Field raster accumulators and HDR tone-mapper produce valid RGB output."""
    buf = np.zeros((128, 128), dtype=np.float32)
    accum_segments(
        buf,
        np.asarray([0.1]),
        np.asarray([0.1]),
        np.asarray([0.8]),
        np.asarray([0.8]),
        xmin=-1.0,
        xmax=1.0,
        ymin=-1.0,
        ymax=1.0,
        reflect_d2=True,
    )
    accum_circles(
        buf,
        np.asarray([0.0]),
        np.asarray([0.0]),
        np.asarray([0.5]),
        xmin=-1.0,
        xmax=1.0,
        ymin=-1.0,
        ymax=1.0,
    )
    accum_points(
        buf,
        np.asarray([0.25]),
        np.asarray([0.25]),
        xmin=-1.0,
        xmax=1.0,
        ymin=-1.0,
        ymax=1.0,
        reflect_d2=True,
    )
    assert float(buf.sum()) > 0.0
    rgb = _tonemap_rgb(buf)
    assert rgb.shape == (128, 128, 3)
    assert rgb.dtype == np.uint8
    assert int(rgb.max()) > 200
