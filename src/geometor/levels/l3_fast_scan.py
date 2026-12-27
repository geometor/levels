"""Fast 2-stage exact Level 3 structure scanner with D2 symmetry reduction.

This module decouples Level 3 discovery into three exact stages:

1. **D2 symmetry orbit partitioning:** Group the 17,562 Level 3 lines into 4,449
   symmetry orbits under the Klein 4-group ``(x, +-y), (-x, +-y)``.
2. **Vectorized float64 screening + C two-pointer scan:** Compute all line-line
   and line-circle intersections in NumPy, resolve near-tangencies and sub-``1e-8``
   clusters using 60-digit ``mpmath`` (falling back to exact SymPy when close),
   and run a compiled C99 monotonic two-pointer ``O(n^2)`` golden-ratio screen.
3. **1D exact certification & DAG chain analysis:** Re-verify candidate triples
   with 60-digit ``mpmath`` (``mode="mp50"``) and optionally 100% exact symbolic
   SymPy 1D linear coordinate ratios (``mode="exact"``), then extract maximal
   golden chain histograms and top chains using reverse-topological DP.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import mpmath as mp
import numpy as np
import sympy as sp
import sympy.geometry as spg

try:
    from geometor.model import exact_sign, intersect_2d, zero_test
except ImportError:

    def zero_test(expr: object) -> bool:
        """Determine whether ``expr == 0`` using SymPy simplification fallback."""
        s = sp.simplify(sp.sympify(expr))
        return bool(s == 0)

    def exact_sign(expr: object) -> int:
        """Return exact sign (``+1``, ``-1``, or ``0``) using SymPy fallback."""
        if zero_test(expr):
            return 0
        val = complex(sp.N(sp.sympify(expr), 50))
        return 1 if val.real > 0 else -1

    def intersect_2d(s1: spg.GeometryEntity, s2: spg.GeometryEntity) -> list[spg.Point]:
        """Compute exact 2D intersections via SymPy fallback."""
        raw = spg.intersection(s1, s2)
        return [obj for obj in raw if isinstance(obj, spg.Point)]


try:
    from geometor.model.algebra import clean_expr, fast_line_coeffs
except ImportError:

    def clean_expr(expr: object) -> sp.Expr:
        """Canonicalize a SymPy expression using ``sp.simplify`` fallback."""
        return sp.simplify(sp.sympify(expr))

    def fast_line_coeffs(ln: object) -> tuple[sp.Expr, sp.Expr, sp.Expr]:
        """Extract exact ``(a, b, c)`` coefficients for a SymPy ``Line`` fallback."""
        a, b, c = ln.coefficients  # type: ignore[attr-defined]
        return (sp.sympify(a), sp.sympify(b), sp.sympify(c))


try:
    from geometor.model.element import _compute_approx_coords
except ImportError:

    def _compute_approx_coords(obj: object) -> tuple[float, ...] | None:
        """Compute canonical float signature for a SymPy geometric entity fallback."""
        if isinstance(obj, spg.Point):
            return (float(obj.x.evalf()), float(obj.y.evalf()))
        if isinstance(obj, spg.Circle):
            return (
                float(obj.center.x.evalf()),
                float(obj.center.y.evalf()),
                float(obj.radius.evalf()),
            )
        if isinstance(obj, spg.Line):
            p1x, p1y = float(obj.p1.x.evalf()), float(obj.p1.y.evalf())
            p2x, p2y = float(obj.p2.x.evalf()), float(obj.p2.y.evalf())
            a = p1y - p2y
            b = p2x - p1x
            c = p1x * p2y - p2x * p1y
            norm = math.hypot(a, b)
            if norm == 0.0:
                return None
            a, b, c = a / norm, b / norm, c / norm
            if a < -1e-12 or (abs(a) <= 1e-12 and b < 0.0):
                a, b, c = -a, -b, -c
            return (a, b, c)
        return None

__all__ = [
    "CertificationResult",
    "ChainSummary",
    "D2Orbit",
    "LinePoints",
    "ProgressiveRange",
    "ProgressiveRangeSummary",
    "certify_golden_triples",
    "detect_cgroup_cpus",
    "expand_d2_results",
    "extract_chains_from_triples",
    "extract_progressive_ranges",
    "extract_progressive_ranges_from_triples",
    "intersect_line_structures",
    "load_or_build_sigs",
    "partition_d2_orbits",
    "reconstruct_section_points",
    "run_fast_l3_scan",
    "screen_golden_triples_1d",
]

_PHI_FLOAT = (1.0 + math.sqrt(5.0)) / 2.0
_INV_PHI_FLOAT = 1.0 / _PHI_FLOAT
_PHI_SYM = sp.Rational(1, 2) + sp.sqrt(5) / 2
_MP_DPS = 60
_MP_ZERO_TOL = "1e-35"
_DISC_NEAR_TOL = 1e-7
_DISC_EXACT_TOL = "1e-30"
_CLUSTER_GAP = 1e-8
_MP_CLUSTER_TOL = "1e-35"
_SYMPY_CLUSTER_CHECK_TOL = "1e-12"

_C_KERNEL_SRC = r"""
#include <stdint.h>
#include <stddef.h>

static inline int64_t emit_window(
    const double *s,
    int64_t n,
    int64_t i,
    int64_t j,
    double d1,
    double sj,
    double ratio,
    double rel_tol,
    double abs_tol,
    int64_t *lo_ptr,
    int64_t *hi_ptr,
    int32_t *out_i,
    int32_t *out_j,
    int32_t *out_k,
    int64_t cap,
    int64_t count
) {
    double gap = ratio * d1;
    double tol = rel_tol * gap + abs_tol;
    double tgt_lo = sj + gap - tol;
    double tgt_hi = sj + gap + tol;
    int64_t lo = *lo_ptr;
    int64_t hi = *hi_ptr;
    if (lo <= j) {
        lo = j + 1;
    }
    while (lo < n && s[lo] < tgt_lo) {
        lo++;
    }
    if (hi < lo) {
        hi = lo;
    }
    while (hi < n && s[hi] <= tgt_hi) {
        hi++;
    }
    *lo_ptr = lo;
    *hi_ptr = hi;
    for (int64_t k = lo; k < hi; k++) {
        if (count < cap) {
            out_i[count] = (int32_t)i;
            out_j[count] = (int32_t)j;
            out_k[count] = (int32_t)k;
        }
        count++;
    }
    return count;
}

int64_t scan_golden_triples(
    const double *s,
    int64_t n,
    double phi,
    double inv_phi,
    double rel_tol,
    double abs_tol,
    int32_t *out_i,
    int32_t *out_j,
    int32_t *out_k,
    int64_t cap
) {
    int64_t count = 0;
    for (int64_t i = 0; i < n - 2; i++) {
        double si = s[i];
        int64_t lo_inv = i + 2;
        int64_t hi_inv = i + 2;
        int64_t lo_phi = i + 2;
        int64_t hi_phi = i + 2;
        for (int64_t j = i + 1; j < n - 1; j++) {
            double sj = s[j];
            double d1 = sj - si;
            if (d1 <= 1e-12) {
                continue;
            }
            if (lo_inv >= n) {
                break;
            }
            count = emit_window(
                s, n, i, j, d1, sj, inv_phi, rel_tol, abs_tol,
                &lo_inv, &hi_inv, out_i, out_j, out_k, cap, count
            );
            if (lo_phi < n) {
                count = emit_window(
                    s, n, i, j, d1, sj, phi, rel_tol, abs_tol,
                    &lo_phi, &hi_phi, out_i, out_j, out_k, cap, count
                );
            }
        }
    }
    return count;
}
"""

_KERNEL_LIB: ctypes.CDLL | None | bool = False


@dataclass(frozen=True)
class D2Orbit:
    """Symmetry orbit of Level 3 lines under the Klein 4-group ``D2``."""

    orbit_id: int
    rep_line_idx: int
    members: tuple[int, ...]
    multiplicity: int


@dataclass(frozen=True)
class LinePoints:
    """Deduplicated intersection points along a single line with parent provenance."""

    line_idx: int
    ua: float
    ub: float
    uc: float
    x0: float
    y0: float
    ux: float
    uy: float
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    kinds: np.ndarray
    struct_ids: np.ndarray
    branches: np.ndarray
    n_raw: int
    n_near_tangencies: int
    n_clusters: int

    @property
    def n_pts(self) -> int:
        """Number of unique real intersection points on the line."""
        return int(len(self.s))


@dataclass(frozen=True)
class CertificationResult:
    """Result of certifying candidate golden triples along one line."""

    triples: list[tuple[int, int, int]]
    n_candidates_f64: int
    n_mp50: int
    n_exact: int
    n_sympy_false_pos: int
    t_mp50_s: float
    t_sympy_s: float


@dataclass(frozen=True)
class ChainSummary:
    """DAG summary of maximal connected golden-section chains on one line."""

    n_chains: int
    max_chain: int
    chain_hist: dict[int, int]
    top_chains: list[list[int]]


@dataclass(frozen=True)
class ProgressiveRange:
    """Single maximal monotonic progressive golden range along one line."""

    orbit_id: int
    rep_line_idx: int
    multiplicity: int
    members: tuple[int, ...]
    direction: str
    k_segments: int
    n_points: int
    point_indices: tuple[int, ...]
    s_start: float
    s_end: float
    span: float
    s_coords: tuple[float, ...]
    xy_start: tuple[float, float]
    xy_end: tuple[float, float]
    npz_path: str


@dataclass(frozen=True)
class ProgressiveRangeSummary:
    """Aggregated D2-weighted summary of monotonic progressive golden ranges."""

    n_orbits_scanned: int
    elapsed_s: float
    total_branch_vertices: int
    max_k_segments: int
    max_n_points: int
    total_ranges_expanded: int
    total_ranges_orbits: int
    hist_total_expanded: dict[int, int]
    hist_expanding_expanded: dict[int, int]
    hist_contracting_expanded: dict[int, int]
    hist_total_orbits: dict[int, int]
    top_ranges: tuple[ProgressiveRange, ...]


def detect_cgroup_cpus() -> int:
    """Return usable CPU count respecting Linux cgroup quotas and CPU affinity."""
    affinity_cpus = max(1, os.cpu_count() or 1)
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity_cpus = max(1, len(os.sched_getaffinity(0)))
        except OSError:
            pass

    try:
        cgroup_v2 = Path("/sys/fs/cgroup/cpu.max")
        if cgroup_v2.exists():
            parts = cgroup_v2.read_text(encoding="utf-8").strip().split()
            if len(parts) == 2 and parts[0] != "max":
                quota = int(parts[0])
                period = int(parts[1])
                if quota > 0 and period > 0:
                    return max(1, min(quota // period, affinity_cpus))
        quota_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us")
        period_v1 = Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us")
        if quota_v1.exists() and period_v1.exists():
            quota = int(quota_v1.read_text(encoding="utf-8").strip())
            period = int(period_v1.read_text(encoding="utf-8").strip())
            if quota > 0 and period > 0:
                return max(1, min(quota // period, affinity_cpus))
    except (OSError, ValueError):
        pass
    return affinity_cpus


def _compile_golden_kernel() -> ctypes.CDLL | None:
    """Compile and load the C99 two-pointer golden screener if ``gcc`` is available."""
    global _KERNEL_LIB
    if _KERNEL_LIB is not False:
        return _KERNEL_LIB  # type: ignore[return-value]

    gcc = shutil.which("gcc")
    if gcc is None:
        _KERNEL_LIB = None
        return None

    digest = hashlib.sha256(_C_KERNEL_SRC.encode("utf-8")).hexdigest()[:16]
    build_dir = Path("/tmp/geometor_l3_kernels")
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"golden_kernel_{digest}.so"

    if not so_path.exists():
        pid = os.getpid()
        tmp_src = build_dir / f"golden_kernel_{digest}.{pid}.c"
        tmp_so = build_dir / f"golden_kernel_{digest}.{pid}.so"
        try:
            tmp_src.write_text(_C_KERNEL_SRC, encoding="utf-8")
            proc = subprocess.run(
                [gcc, "-O3", "-march=native", "-shared", "-fPIC", str(tmp_src), "-o", str(tmp_so)],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                _KERNEL_LIB = None
                return None
            tmp_so.replace(so_path)
        finally:
            tmp_src.unlink(missing_ok=True)
            tmp_so.unlink(missing_ok=True)

    lib = ctypes.CDLL(str(so_path))
    fn = lib.scan_golden_triples
    fn.argtypes = [
        ctypes.POINTER(ctypes.c_double),
        ctypes.c_int64,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.c_double,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
    ]
    fn.restype = ctypes.c_int64
    _KERNEL_LIB = lib
    return lib


def _screen_golden_triples_numpy(
    s: np.ndarray,
    rel_tol: float,
    abs_tol: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pure-NumPy fallback for golden triple screening."""
    n = len(s)
    out_i: list[np.ndarray] = []
    out_j: list[np.ndarray] = []
    out_k: list[np.ndarray] = []
    for i in range(n - 2):
        si = s[i]
        sj = s[i + 1 : n - 1]
        d1 = sj - si
        valid = d1 > 1e-12
        if not np.any(valid):
            continue
        for ratio in (_INV_PHI_FLOAT, _PHI_FLOAT):
            gap = ratio * d1
            tol = rel_tol * gap + abs_tol
            tgt = sj + gap
            lo = np.searchsorted(s, tgt - tol, side="left")
            hi = np.searchsorted(s, tgt + tol, side="right")
            j_abs = np.arange(i + 1, n - 1, dtype=np.int32)
            lo = np.maximum(lo, j_abs + 1)
            hit_mask = valid & (hi > lo)
            if not np.any(hit_mask):
                continue
            for j_val, lo_v, hi_v in zip(j_abs[hit_mask], lo[hit_mask], hi[hit_mask]):
                ks = np.arange(lo_v, hi_v, dtype=np.int32)
                out_i.append(np.full(len(ks), i, dtype=np.int32))
                out_j.append(np.full(len(ks), j_val, dtype=np.int32))
                out_k.append(ks)
    if not out_i:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_k)


def screen_golden_triples_1d(
    s: np.ndarray,
    *,
    rel_tol: float = 1e-10,
    abs_tol: float = 1e-12,
    use_c: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Screen sorted 1D coordinates for candidate golden-section triples ``(i, j, k)``.

    Args:
        s: Monotonically non-decreasing 1D ``float64`` projections along a line.
        rel_tol: Relative window tolerance around ``ratio * (s[j] - s[i])``.
        abs_tol: Additive floor tolerance for small gaps.
        use_c: Use the compiled C99 two-pointer kernel when ``gcc`` is available.

    Returns:
        Tuple ``(ii, jj, kk)`` of ``int32`` arrays holding candidate triple indices.
    """
    arr = np.ascontiguousarray(s, dtype=np.float64)
    n = len(arr)
    if n < 3:
        empty = np.empty(0, dtype=np.int32)
        return empty, empty, empty

    lib = _compile_golden_kernel() if use_c else None
    if lib is None:
        return _screen_golden_triples_numpy(arr, rel_tol, abs_tol)

    s_ptr = arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    cap = 262_144
    while True:
        out_i = np.empty(cap, dtype=np.int32)
        out_j = np.empty(cap, dtype=np.int32)
        out_k = np.empty(cap, dtype=np.int32)
        hits = int(
            lib.scan_golden_triples(
                s_ptr,
                n,
                _PHI_FLOAT,
                _INV_PHI_FLOAT,
                rel_tol,
                abs_tol,
                out_i.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_j.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                out_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
                cap,
            )
        )
        if hits <= cap:
            return out_i[:hits], out_j[:hits], out_k[:hits]
        cap = hits + 16


def _extract_sigs_chunk(srepr_chunk: list[str]) -> list[tuple[float, float, float]]:
    out: list[tuple[float, float, float]] = []
    for s in srepr_chunk:
        obj = sp.sympify(s)
        sig = _compute_approx_coords(obj)
        if sig is None or len(sig) < 3:
            out.append((0.0, 0.0, 0.0))
        else:
            out.append((float(sig[0]), float(sig[1]), float(sig[2])))
    sp.core.cache.clear_cache()
    return out


def _compute_sigs_parallel(srepr_list: list[str], workers: int) -> np.ndarray:
    if not srepr_list:
        return np.empty((0, 3), dtype=np.float64)
    if workers <= 1 or len(srepr_list) < 512:
        rows = _extract_sigs_chunk(srepr_list)
        return np.asarray(rows, dtype=np.float64)
    chunk_size = max(256, (len(srepr_list) + workers * 4 - 1) // (workers * 4))
    chunks = [srepr_list[i : i + chunk_size] for i in range(0, len(srepr_list), chunk_size)]
    rows: list[tuple[float, float, float]] = []
    with Pool(processes=workers) as pool:
        for chunk_rows in pool.map(_extract_sigs_chunk, chunks):
            rows.extend(chunk_rows)
    return np.asarray(rows, dtype=np.float64)


def load_or_build_sigs(
    structures_json: Path,
    sigs_npz: Path | None = None,
    workers: int | None = None,
) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Load cached Level 3 ``srepr`` lists and ``float64`` signatures.

    Args:
        structures_json: Path to ``runs/l3_structures.json``.
        sigs_npz: Optional path to the cached signature archive. Defaults to
            ``<structures_json stem>_sigs.npz`` in the same directory.
        workers: Number of worker processes when computing signatures from scratch.

    Returns:
        Tuple ``(lines_srepr, circles_srepr, lsigs, csigs)``.
    """
    cache_file = sigs_npz or structures_json.with_name(f"{structures_json.stem}_sigs.npz")
    payload = json.loads(structures_json.read_text(encoding="utf-8"))
    lines_srepr: list[str] = payload["lines"]
    circles_srepr: list[str] = payload["circles"]

    if cache_file.exists():
        with np.load(cache_file) as data:
            lsigs = np.asarray(data["lsigs"], dtype=np.float64)
            csigs = np.asarray(data["csigs"], dtype=np.float64)
        if lsigs.shape == (len(lines_srepr), 3) and csigs.shape == (len(circles_srepr), 3):
            return lines_srepr, circles_srepr, lsigs, csigs

    n_workers = workers if workers is not None else min(detect_cgroup_cpus(), 8)
    lsigs = _compute_sigs_parallel(lines_srepr, n_workers)
    csigs = _compute_sigs_parallel(circles_srepr, n_workers)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache_file, lsigs=lsigs, csigs=csigs)
    return lines_srepr, circles_srepr, lsigs, csigs


def partition_d2_orbits(lsigs: np.ndarray, tol: float = 1e-7) -> list[D2Orbit]:
    """Partition lines into exact ``D2`` symmetry orbits using canonical ``(|a|, |b|, |c|)``.

    Args:
        lsigs: Array of shape ``(N, 3)`` with unit-normal line signatures ``(ua, ub, uc)``.
        tol: Distance tolerance in canonical ``(|ua|, |ub|, |uc|)`` space.

    Returns:
        Ordered list of :class:`D2Orbit` objects covering every index in ``range(N)`` once.
    """
    n = len(lsigs)
    grid: dict[tuple[int, int, int], list[int]] = {}
    groups: list[list[int]] = []
    reps: list[tuple[float, float, float]] = []

    for idx in range(n):
        a = abs(float(lsigs[idx, 0]))
        b = abs(float(lsigs[idx, 1]))
        c = abs(float(lsigs[idx, 2]))
        ix = math.floor(a / tol)
        iy = math.floor(b / tol)
        iz = math.floor(c / tol)
        match_gid: int | None = None
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    for gid in grid.get((ix + dx, iy + dy, iz + dz), ()):
                        ra, rb, rc = reps[gid]
                        if abs(a - ra) <= tol and abs(b - rb) <= tol and abs(c - rc) <= tol:
                            match_gid = gid
                            break
                    if match_gid is not None:
                        break
                if match_gid is not None:
                    break
            if match_gid is not None:
                break
        if match_gid is None:
            gid = len(groups)
            groups.append([idx])
            reps.append((a, b, c))
            grid.setdefault((ix, iy, iz), []).append(gid)
        else:
            groups[match_gid].append(idx)

    orbits: list[D2Orbit] = []
    seen: set[int] = set()
    for orbit_id, members in enumerate(groups):
        if not (1 <= len(members) <= 4):
            msg = f"Unexpected D2 orbit size {len(members)} for members {members}"
            raise ValueError(msg)
        members_t = tuple(sorted(members))
        seen.update(members_t)
        orbits.append(
            D2Orbit(
                orbit_id=orbit_id,
                rep_line_idx=members_t[0],
                members=members_t,
                multiplicity=len(members_t),
            )
        )
    if len(seen) != n:
        msg = f"D2 orbit partition mismatch: covered {len(seen)}/{n} lines"
        raise ValueError(msg)
    return orbits


def _line_basis(ua: float, ub: float) -> tuple[float, float]:
    """Return deterministic unit direction vector ``(ux, uy)`` along line."""
    ux, uy = -ub, ua
    if ux < -1e-12 or (abs(ux) <= 1e-12 and uy < 0.0):
        ux, uy = -ux, -uy
    norm = math.hypot(ux, uy)
    return (ux / norm, uy / norm) if norm > 0.0 else (1.0, 0.0)


def _sym_to_mp(expr: sp.Expr) -> mp.mpf:
    """Evaluate a constant real SymPy expression to ``mpmath.mpf`` at current precision."""
    if isinstance(expr, sp.Rational):
        return mp.mpf(int(expr.p)) / mp.mpf(int(expr.q))
    if isinstance(expr, sp.Integer):
        return mp.mpf(int(expr))
    val = expr.evalf(mp.mp.dps + 15)
    return mp.mpf(str(sp.re(val)))


def _line_coeffs_mp(
    line_obj: spg.Line,
) -> tuple[mp.mpf, mp.mpf, mp.mpf, sp.Expr, sp.Expr, sp.Expr]:
    """Return exact and high-precision line coefficients ``(a, b, c)``."""
    a_sym, b_sym, c_sym = fast_line_coeffs(line_obj)
    return _sym_to_mp(a_sym), _sym_to_mp(b_sym), _sym_to_mp(c_sym), a_sym, b_sym, c_sym


def _mp_intersection_pair(
    a_mp: mp.mpf,
    b_mp: mp.mpf,
    c_mp: mp.mpf,
    params: tuple[mp.mpf, mp.mpf, mp.mpf],
    is_circle: int,
    target_x: float,
    target_y: float,
) -> tuple[mp.mpf, mp.mpf] | None:
    """Compute high-precision ``mpmath`` intersection using cached structure parameters."""
    if is_circle == 0:
        a2, b2, c2 = params
        det = a_mp * b2 - a2 * b_mp
        if det == 0:
            return None
        x = (b_mp * c2 - b2 * c_mp) / det
        y = (c_mp * a2 - c2 * a_mp) / det
        return (x, y)

    h, k, r_sq = params
    n2 = a_mp * a_mp + b_mp * b_mp
    s_val = a_mp * h + b_mp * k + c_mp
    disc = r_sq * n2 - s_val * s_val
    if disc < -mp.mpf(_DISC_EXACT_TOL):
        return None
    if disc <= mp.mpf(_DISC_EXACT_TOL):
        return (h - a_mp * s_val / n2, k - b_mp * s_val / n2)
    rt = mp.sqrt(disc)
    p1x = h - (a_mp * s_val - b_mp * rt) / n2
    p1y = k - (b_mp * s_val + a_mp * rt) / n2
    p2x = h - (a_mp * s_val + b_mp * rt) / n2
    p2y = k - (b_mp * s_val - a_mp * rt) / n2
    d1 = (float(p1x) - target_x) ** 2 + (float(p1y) - target_y) ** 2
    d2 = (float(p2x) - target_x) ** 2 + (float(p2y) - target_y) ** 2
    return (p1x, p1y) if d1 <= d2 else (p2x, p2y)


def _save_tier_b_npz(
    npz_path: Path,
    orbit: D2Orbit,
    line_pts: LinePoints,
    triples: Sequence[tuple[int, int, int]],
) -> None:
    """Save compact Tier B compressed golden triples and participating point provenance."""
    used_pts: list[int] = sorted({idx for t in triples for idx in t})
    remap = {orig: compact for compact, orig in enumerate(used_pts)}
    used_arr = np.asarray(used_pts, dtype=np.int32)
    tri_arr = np.asarray(
        [(remap[i], remap[j], remap[k]) for i, j, k in triples],
        dtype=np.int32,
    )
    npz_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        npz_path,
        orbit_id=np.int32(orbit.orbit_id),
        rep_line_idx=np.int32(orbit.rep_line_idx),
        multiplicity=np.int32(orbit.multiplicity),
        members=np.asarray(orbit.members, dtype=np.int32),
        triples=tri_arr,
        pt_s=line_pts.s[used_arr],
        pt_x=line_pts.x[used_arr],
        pt_y=line_pts.y[used_arr],
        pt_kind=line_pts.kinds[used_arr],
        pt_branch=line_pts.branches[used_arr],
        pt_struct_id=line_pts.struct_ids[used_arr],
    )


def reconstruct_section_points(
    npz_path: Path,
    section_idx: int,
    lines_srepr: Sequence[str],
    circles_srepr: Sequence[str],
) -> tuple[spg.Point2D, spg.Point2D, spg.Point2D]:
    """Reconstruct exact SymPy ``Point2D`` triple from a saved Tier B ``.npz`` archive.

    Args:
        npz_path: Path to ``sections/orbit_<id>.npz``.
        section_idx: Row index of the golden section inside ``triples``.
        lines_srepr: Full list of Level 3 line ``srepr`` strings.
        circles_srepr: Full list of Level 3 circle ``srepr`` strings.

    Returns:
        Exact symbolic tuple ``(P0, P1, P2)``.
    """
    with np.load(npz_path) as data:
        rep_li = int(data["rep_line_idx"])
        t_row = data["triples"][section_idx]
        pt_x = data["pt_x"]
        pt_y = data["pt_y"]
        pt_kind = data["pt_kind"]
        pt_sid = data["pt_struct_id"]

    line_obj: spg.Line = sp.sympify(lines_srepr[rep_li])
    out: list[spg.Point2D] = []
    for raw_idx in t_row.tolist():
        k = int(pt_kind[raw_idx])
        sid = int(pt_sid[raw_idx])
        sobj: spg.Line | spg.Circle = (
            sp.sympify(lines_srepr[sid]) if k == 0 else sp.sympify(circles_srepr[sid])
        )
        pt = _exact_point_for_record(
            line_obj, sobj, k, float(pt_x[raw_idx]), float(pt_y[raw_idx])
        )
        if pt is None:
            msg = f"Failed to reconstruct exact point {raw_idx} on line {rep_li} from {npz_path}"
            raise ValueError(msg)
        out.append(pt)
    return (out[0], out[1], out[2])


def _mp_intersection(
    a_mp: mp.mpf,
    b_mp: mp.mpf,
    c_mp: mp.mpf,
    kind: int,
    struct_obj: spg.Line | spg.Circle,
) -> tuple[mp.mpf, mp.mpf] | None:
    """Compute high-precision ``mpmath`` intersection coordinates for one provenance record."""
    if kind == 0:
        assert isinstance(struct_obj, spg.Line)
        a2, b2, c2, _, _, _ = _line_coeffs_mp(struct_obj)
        det = a_mp * b2 - a2 * b_mp
        if det == 0:
            return None
        x = (b_mp * c2 - b2 * c_mp) / det
        y = (c_mp * a2 - c2 * a_mp) / det
        return (x, y)

    assert isinstance(struct_obj, spg.Circle)
    h = _sym_to_mp(struct_obj.center.x)
    k = _sym_to_mp(struct_obj.center.y)
    r_sq = _sym_to_mp(struct_obj.radius**2)
    n2 = a_mp * a_mp + b_mp * b_mp
    s_val = a_mp * h + b_mp * k + c_mp
    disc = r_sq * n2 - s_val * s_val
    if disc < -mp.mpf(_DISC_EXACT_TOL):
        return None
    if disc <= mp.mpf(_DISC_EXACT_TOL):
        return (h - a_mp * s_val / n2, k - b_mp * s_val / n2)
    rt = mp.sqrt(disc)
    if kind == 1:
        return (h - (a_mp * s_val - b_mp * rt) / n2, k - (b_mp * s_val + a_mp * rt) / n2)
    return (h - (a_mp * s_val + b_mp * rt) / n2, k - (b_mp * s_val - a_mp * rt) / n2)


def _exact_point_for_record(
    line_obj: spg.Line,
    struct_obj: spg.Line | spg.Circle,
    kind: int,
    target_x: float,
    target_y: float,
) -> spg.Point2D | None:
    """Compute exact SymPy intersection matching the target branch coordinates."""
    pts = intersect_2d(line_obj, struct_obj)
    if not pts:
        return None
    if len(pts) == 1 or kind == 0:
        return pts[0]
    best_pt = pts[0]
    best_d2 = float("inf")
    for pt in pts:
        px = float(pt.x.evalf())
        py = float(pt.y.evalf())
        d2 = (px - target_x) ** 2 + (py - target_y) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_pt = pt
    return best_pt


def _point_match_mp(
    p1: tuple[mp.mpf, mp.mpf],
    p2: tuple[mp.mpf, mp.mpf],
) -> bool:
    tol = mp.mpf(_MP_CLUSTER_TOL)
    return abs(p1[0] - p2[0]) <= tol and abs(p1[1] - p2[1]) <= tol


def _parent_priority(
    kind: int,
    struct_idx: int,
    lines_srepr: Sequence[str],
    circles_srepr: Sequence[str],
) -> tuple[int, int, int]:
    is_circle = 0 if kind == 0 else 1
    srepr_len = len(lines_srepr[struct_idx]) if kind == 0 else len(circles_srepr[struct_idx])
    return (is_circle, srepr_len, struct_idx)


def intersect_line_structures(
    line_idx: int,
    line_srepr: str,
    lines_srepr: Sequence[str],
    circles_srepr: Sequence[str],
    lsigs: np.ndarray,
    csigs: np.ndarray,
    *,
    verify_collisions: bool = False,
) -> LinePoints:
    """Intersect one line with all structures, resolving near-tangencies and collisions.

    Args:
        line_idx: Index of the target line inside ``lines_srepr``.
        line_srepr: SymPy ``srepr`` of the target line.
        lines_srepr: Full list of all line ``srepr`` strings.
        circles_srepr: Full list of all circle ``srepr`` strings.
        lsigs: ``(N_L, 3)`` array of normalized line signatures ``(ua, ub, uc)``.
        csigs: ``(N_C, 3)`` array of circle signatures ``(cx, cy, r)``.
        verify_collisions: If ``True``, double-check ambiguous cluster merges with
            exact symbolic ``zero_test``.

    Returns:
        Deduplicated :class:`LinePoints` ordered along the line.
    """
    ua, ub, uc = float(lsigs[line_idx, 0]), float(lsigs[line_idx, 1]), float(lsigs[line_idx, 2])
    ux, uy = _line_basis(ua, ub)

    # 1. Line-line intersections (exclude self and parallel lines)
    det = ua * lsigs[:, 1] - ub * lsigs[:, 0]
    lmask = np.abs(det) > 1e-12
    lmask[line_idx] = False
    l_idx = np.nonzero(lmask)[0].astype(np.int32)
    x_ll = (ub * lsigs[lmask, 2] - lsigs[lmask, 1] * uc) / det[lmask]
    y_ll = (uc * lsigs[lmask, 0] - lsigs[lmask, 2] * ua) / det[lmask]
    k_ll = np.zeros(len(l_idx), dtype=np.int8)
    b_ll = np.zeros(len(l_idx), dtype=np.int8)

    # 2. Line-circle intersections: split clearly intersecting vs near-tangent circles
    s_dist = ua * csigs[:, 0] + ub * csigs[:, 1] + uc
    disc = csigs[:, 2] ** 2 - s_dist**2

    clear_mask = disc >= _DISC_NEAR_TOL
    c_clear = np.nonzero(clear_mask)[0].astype(np.int32)
    sd_c = s_dist[clear_mask]
    rt_c = np.sqrt(disc[clear_mask])
    cx_c = csigs[clear_mask, 0]
    cy_c = csigs[clear_mask, 1]
    x_lc1 = cx_c - ua * sd_c + ub * rt_c
    y_lc1 = cy_c - ub * sd_c - ua * rt_c
    x_lc2 = cx_c - ua * sd_c - ub * rt_c
    y_lc2 = cy_c - ub * sd_c + ua * rt_c

    near_mask = (disc > -_DISC_NEAR_TOL) & (disc < _DISC_NEAR_TOL)
    near_indices = np.nonzero(near_mask)[0]
    n_near = int(len(near_indices))

    extra_x: list[float] = []
    extra_y: list[float] = []
    extra_k: list[int] = []
    extra_id: list[int] = []
    extra_b: list[int] = []

    line_obj: spg.Line | None = None
    line_mp_cache: tuple[mp.mpf, mp.mpf, mp.mpf, sp.Expr, sp.Expr, sp.Expr] | None = None
    struct_cache: dict[tuple[int, int], spg.Line | spg.Circle] = {}

    def _get_line() -> tuple[spg.Line, tuple[mp.mpf, mp.mpf, mp.mpf, sp.Expr, sp.Expr, sp.Expr]]:
        nonlocal line_obj, line_mp_cache
        if line_obj is None:
            line_obj = sp.sympify(line_srepr)
        if line_mp_cache is None:
            with mp.workdps(_MP_DPS):
                line_mp_cache = _line_coeffs_mp(line_obj)
        return line_obj, line_mp_cache

    def _get_struct(is_circle: int, sidx: int) -> spg.Line | spg.Circle:
        key = (is_circle, sidx)
        cached = struct_cache.get(key)
        if cached is None:
            raw = lines_srepr[sidx] if is_circle == 0 else circles_srepr[sidx]
            cached = sp.sympify(raw)
            struct_cache[key] = cached
        return cached

    if n_near > 0:
        _, (a_mp, b_mp, c_mp, a_sym, b_sym, c_sym) = _get_line()
        with mp.workdps(_MP_DPS):
            n2_mp = a_mp * a_mp + b_mp * b_mp
            n2_sym = a_sym**2 + b_sym**2
            exact_tol = mp.mpf(_DISC_EXACT_TOL)
            for ci_raw in near_indices:
                ci = int(ci_raw)
                circ = _get_struct(1, ci)
                assert isinstance(circ, spg.Circle)
                h_mp = _sym_to_mp(circ.center.x)
                k_mp = _sym_to_mp(circ.center.y)
                r_sq_mp = _sym_to_mp(circ.radius**2)
                s_mp = a_mp * h_mp + b_mp * k_mp + c_mp
                disc_mp = r_sq_mp * n2_mp - s_mp * s_mp
                if disc_mp < -exact_tol:
                    continue
                if disc_mp <= exact_tol:
                    disc_sym = (
                        circ.radius**2 * n2_sym
                        - (a_sym * circ.center.x + b_sym * circ.center.y + c_sym) ** 2
                    )
                    sgn = exact_sign(disc_sym)
                    if sgn < 0:
                        continue
                    if sgn == 0:
                        px = float((h_mp - a_mp * s_mp / n2_mp))
                        py = float((k_mp - b_mp * s_mp / n2_mp))
                        extra_x.append(px)
                        extra_y.append(py)
                        extra_k.append(1)
                        extra_id.append(ci)
                        extra_b.append(0)
                        continue
                rt_mp = mp.sqrt(disc_mp)
                p1x = float(h_mp - (a_mp * s_mp - b_mp * rt_mp) / n2_mp)
                p1y = float(k_mp - (b_mp * s_mp + a_mp * rt_mp) / n2_mp)
                p2x = float(h_mp - (a_mp * s_mp + b_mp * rt_mp) / n2_mp)
                p2y = float(k_mp - (b_mp * s_mp - a_mp * rt_mp) / n2_mp)
                extra_x.extend((p1x, p2x))
                extra_y.extend((p1y, p2y))
                extra_k.extend((1, 2))
                extra_id.extend((ci, ci))
                extra_b.extend((1, 2))

    # Concatenate all raw intersection candidates
    x_parts = [x_ll, x_lc1, x_lc2]
    y_parts = [y_ll, y_lc1, y_lc2]
    k_parts = [
        k_ll,
        np.ones(len(c_clear), dtype=np.int8),
        np.full(len(c_clear), 2, dtype=np.int8),
    ]
    id_parts = [l_idx, c_clear, c_clear]
    b_parts = [
        b_ll,
        np.ones(len(c_clear), dtype=np.int8),
        np.full(len(c_clear), 2, dtype=np.int8),
    ]
    if extra_x:
        x_parts.append(np.asarray(extra_x, dtype=np.float64))
        y_parts.append(np.asarray(extra_y, dtype=np.float64))
        k_parts.append(np.asarray(extra_k, dtype=np.int8))
        id_parts.append(np.asarray(extra_id, dtype=np.int32))
        b_parts.append(np.asarray(extra_b, dtype=np.int8))

    x_all = np.concatenate(x_parts)
    y_all = np.concatenate(y_parts)
    k_all = np.concatenate(k_parts)
    id_all = np.concatenate(id_parts)
    b_all = np.concatenate(b_parts)
    n_raw = int(len(x_all))

    if n_raw == 0:
        empty_f = np.empty(0, dtype=np.float64)
        empty_i8 = np.empty(0, dtype=np.int8)
        empty_i32 = np.empty(0, dtype=np.int32)
        return LinePoints(
            line_idx=line_idx,
            ua=ua,
            ub=ub,
            uc=uc,
            x0=0.0,
            y0=0.0,
            ux=ux,
            uy=uy,
            s=empty_f,
            x=empty_f,
            y=empty_f,
            kinds=empty_i8,
            struct_ids=empty_i32,
            branches=empty_i8,
            n_raw=0,
            n_near_tangencies=n_near,
            n_clusters=0,
        )

    # Shift origin to first point for tighter float64 precision on projections
    s_raw = x_all * ux + y_all * uy
    order = np.argsort(s_raw, kind="mergesort")
    s_ord = s_raw[order]
    x_ord = x_all[order]
    y_ord = y_all[order]
    k_ord = k_all[order]
    id_ord = id_all[order]
    b_ord = b_all[order]

    # 3. Resolve clusters of consecutive points within _CLUSTER_GAP
    keep_indices: list[int] = []
    n_clusters = 0
    pos = 0
    while pos < n_raw:
        end = pos + 1
        while end < n_raw and (s_ord[end] - s_ord[end - 1]) <= _CLUSTER_GAP:
            end += 1
        if end - pos == 1:
            keep_indices.append(pos)
            pos = end
            continue

        n_clusters += 1
        ln_obj, (a_mp, b_mp, c_mp, _, _, _) = _get_line()
        # Sort cluster members by simplest parent priority so canonical rep comes first
        members = sorted(
            range(pos, end),
            key=lambda m: _parent_priority(
                int(k_ord[m]), int(id_ord[m]), lines_srepr, circles_srepr
            ),
        )
        sub_reps: list[tuple[int, tuple[mp.mpf, mp.mpf], spg.Point2D | None]] = []
        with mp.workdps(_MP_DPS):
            ambig_tol = mp.mpf(_SYMPY_CLUSTER_CHECK_TOL)
            for m in members:
                mk = int(k_ord[m])
                mid = int(id_ord[m])
                sobj = _get_struct(0 if mk == 0 else 1, mid)
                if mk == 0:
                    mp_pt = _mp_intersection(a_mp, b_mp, c_mp, 0, sobj)
                else:
                    # Try both branches if near tangent or pick closest to (x_ord[m], y_ord[m])
                    mp_pt = _mp_intersection(a_mp, b_mp, c_mp, mk, sobj)
                    if mp_pt is not None:
                        other_k = 2 if mk == 1 else 1
                        mp_other = _mp_intersection(a_mp, b_mp, c_mp, other_k, sobj)
                        if mp_other is not None:
                            d1 = (float(mp_pt[0]) - x_ord[m]) ** 2 + (
                                float(mp_pt[1]) - y_ord[m]
                            ) ** 2
                            d2 = (float(mp_other[0]) - x_ord[m]) ** 2 + (
                                float(mp_other[1]) - y_ord[m]
                            ) ** 2
                            if d2 < d1:
                                mp_pt = mp_other
                if mp_pt is None:
                    continue

                matched = False
                cand_exact: spg.Point2D | None = None
                for rep_idx, (rep_m, rep_mp, rep_exact) in enumerate(sub_reps):
                    dist = max(abs(mp_pt[0] - rep_mp[0]), abs(mp_pt[1] - rep_mp[1]))
                    if dist <= mp.mpf(_MP_CLUSTER_TOL):
                        if verify_collisions:
                            if rep_exact is None:
                                rep_sobj = _get_struct(
                                    0 if int(k_ord[rep_m]) == 0 else 1, int(id_ord[rep_m])
                                )
                                rep_exact = _exact_point_for_record(
                                    ln_obj,
                                    rep_sobj,
                                    int(k_ord[rep_m]),
                                    float(x_ord[rep_m]),
                                    float(y_ord[rep_m]),
                                )
                                sub_reps[rep_idx] = (rep_m, rep_mp, rep_exact)
                            if cand_exact is None:
                                cand_exact = _exact_point_for_record(
                                    ln_obj, sobj, mk, float(x_ord[m]), float(y_ord[m])
                                )
                            if (
                                rep_exact is not None
                                and cand_exact is not None
                                and zero_test(cand_exact.x - rep_exact.x)
                                and zero_test(cand_exact.y - rep_exact.y)
                            ):
                                matched = True
                                break
                        else:
                            matched = True
                            break
                    elif dist <= ambig_tol:
                        if rep_exact is None:
                            rep_sobj = _get_struct(
                                0 if int(k_ord[rep_m]) == 0 else 1, int(id_ord[rep_m])
                            )
                            rep_exact = _exact_point_for_record(
                                ln_obj,
                                rep_sobj,
                                int(k_ord[rep_m]),
                                float(x_ord[rep_m]),
                                float(y_ord[rep_m]),
                            )
                            sub_reps[rep_idx] = (rep_m, rep_mp, rep_exact)
                        if cand_exact is None:
                            cand_exact = _exact_point_for_record(
                                ln_obj, sobj, mk, float(x_ord[m]), float(y_ord[m])
                            )
                        if (
                            rep_exact is not None
                            and cand_exact is not None
                            and zero_test(cand_exact.x - rep_exact.x)
                            and zero_test(cand_exact.y - rep_exact.y)
                        ):
                            matched = True
                            break
                if not matched:
                    sub_reps.append((m, mp_pt, cand_exact))
                    keep_indices.append(m)
        pos = end

    k_arr = np.asarray(keep_indices, dtype=np.int32)
    s_u = s_ord[k_arr]
    x_u = x_ord[k_arr]
    y_u = y_ord[k_arr]
    kinds_u = k_ord[k_arr]
    ids_u = id_ord[k_arr]
    b_u = b_ord[k_arr]

    # Ensure strictly sorted by (s, x, y) after cluster deduplication
    reord = np.lexsort((y_u, x_u, s_u))
    s_u = s_u[reord]
    x_u = x_u[reord]
    y_u = y_u[reord]
    kinds_u = kinds_u[reord]
    ids_u = ids_u[reord]
    b_u = b_u[reord]

    # Shift s relative to s_u[0] so smallest coordinate starts at 0.0
    x0 = float(x_u[0])
    y0 = float(y_u[0])
    s_shifted = (x_u - x0) * ux + (y_u - y0) * uy
    s_shifted = np.maximum.accumulate(s_shifted)

    return LinePoints(
        line_idx=line_idx,
        ua=ua,
        ub=ub,
        uc=uc,
        x0=x0,
        y0=y0,
        ux=ux,
        uy=uy,
        s=np.ascontiguousarray(s_shifted, dtype=np.float64),
        x=np.ascontiguousarray(x_u, dtype=np.float64),
        y=np.ascontiguousarray(y_u, dtype=np.float64),
        kinds=np.ascontiguousarray(kinds_u, dtype=np.int8),
        struct_ids=np.ascontiguousarray(ids_u, dtype=np.int32),
        branches=np.ascontiguousarray(b_u, dtype=np.int8),
        n_raw=n_raw,
        n_near_tangencies=n_near,
        n_clusters=n_clusters,
    )


def certify_golden_triples(
    line_idx: int,
    line_obj: spg.Line,
    line_pts: LinePoints,
    triples: tuple[np.ndarray, np.ndarray, np.ndarray],
    lines_srepr: Sequence[str],
    circles_srepr: Sequence[str],
    *,
    mode: str = "exact",
) -> CertificationResult:
    """Certify candidate golden triples with 60-digit ``mpmath`` and exact 1D SymPy.

    Args:
        line_idx: Index of the carrier line.
        line_obj: Parsed SymPy :class:`sympy.geometry.Line`.
        line_pts: Deduplicated points and provenance along ``line_obj``.
        triples: Candidate index arrays ``(ii, jj, kk)`` from :func:`screen_golden_triples_1d`.
        lines_srepr: Full list of line ``srepr`` strings.
        circles_srepr: Full list of circle ``srepr`` strings.
        mode: ``"mp50"`` for 60-digit numeric verification, or ``"exact"`` for full
            symbolic ``zero_test`` proof on every passing triple.

    Returns:
        :class:`CertificationResult` with verified triples and timing breakdown.
    """
    _ = line_idx
    if mode not in ("mp50", "exact"):
        msg = f"Unsupported certification mode: {mode!r}"
        raise ValueError(msg)

    ii, jj, kk = triples
    n_cand = int(len(ii))
    if n_cand == 0:
        return CertificationResult(
            triples=[],
            n_candidates_f64=0,
            n_mp50=0,
            n_exact=0,
            n_sympy_false_pos=0,
            t_mp50_s=0.0,
            t_sympy_s=0.0,
        )

    use_x = abs(line_pts.ub) >= abs(line_pts.ua)
    struct_cache: dict[tuple[int, int], spg.Line | spg.Circle] = {}
    mp_param_cache: dict[tuple[int, int], tuple[mp.mpf, mp.mpf, mp.mpf]] = {}
    exact_pt_cache: dict[int, spg.Point2D | None] = {}
    mp_coord_cache: dict[int, mp.mpf | None] = {}
    sym_coord_cache: dict[int, sp.Expr | None] = {}

    def _get_struct(idx: int) -> spg.Line | spg.Circle:
        k = int(line_pts.kinds[idx])
        sid = int(line_pts.struct_ids[idx])
        is_c = 0 if k == 0 else 1
        key = (is_c, sid)
        obj = struct_cache.get(key)
        if obj is None:
            raw = lines_srepr[sid] if is_c == 0 else circles_srepr[sid]
            obj = sp.sympify(raw)
            struct_cache[key] = obj
        return obj

    t_mp0 = time.perf_counter()
    mp_passed: list[tuple[int, int, int, bool]] = []
    with mp.workdps(_MP_DPS):
        a_mp, b_mp, c_mp, _, _, _ = _line_coeffs_mp(line_obj)
        phi_mp = (mp.mpf(1) + mp.sqrt(5)) / 2
        tol_mp = mp.mpf(_MP_ZERO_TOL)

        def _get_mp_params(
            is_c: int, sid: int, sobj: spg.Line | spg.Circle
        ) -> tuple[mp.mpf, mp.mpf, mp.mpf]:
            key = (is_c, sid)
            cached = mp_param_cache.get(key)
            if cached is not None:
                return cached
            if is_c == 0:
                assert isinstance(sobj, spg.Line)
                a2, b2, c2, _, _, _ = _line_coeffs_mp(sobj)
                params = (a2, b2, c2)
            else:
                assert isinstance(sobj, spg.Circle)
                params = (
                    _sym_to_mp(sobj.center.x),
                    _sym_to_mp(sobj.center.y),
                    _sym_to_mp(sobj.radius**2),
                )
            mp_param_cache[key] = params
            return params

        def _get_mp_coord(idx: int) -> mp.mpf | None:
            if idx in mp_coord_cache:
                return mp_coord_cache[idx]
            k = int(line_pts.kinds[idx])
            is_c = 0 if k == 0 else 1
            sid = int(line_pts.struct_ids[idx])
            sobj = _get_struct(idx)
            params = _get_mp_params(is_c, sid, sobj)
            pt_mp = _mp_intersection_pair(
                a_mp,
                b_mp,
                c_mp,
                params,
                is_c,
                float(line_pts.x[idx]),
                float(line_pts.y[idx]),
            )
            coord = None if pt_mp is None else (pt_mp[0] if use_x else pt_mp[1])
            mp_coord_cache[idx] = coord
            return coord

        for i_val, j_val, k_val in zip(ii.tolist(), jj.tolist(), kk.tolist()):
            ci = _get_mp_coord(i_val)
            cj = _get_mp_coord(j_val)
            ck = _get_mp_coord(k_val)
            if ci is None or cj is None or ck is None:
                continue
            d1 = cj - ci
            d2 = ck - cj
            a1 = abs(d1)
            a2 = abs(d2)
            if a1 == 0 or a2 == 0:
                continue
            first_longer = a1 >= a2
            d_long, d_short = (d1, d2) if first_longer else (d2, d1)
            # Same orientation along line; check |d_long - phi * d_short| / |d_long|
            if abs(d_long - phi_mp * d_short) <= tol_mp * abs(d_long):
                mp_passed.append((i_val, j_val, k_val, first_longer))
    t_mp50_s = time.perf_counter() - t_mp0

    n_mp50 = len(mp_passed)
    if mode == "mp50":
        return CertificationResult(
            triples=[(a, b, c) for a, b, c, _ in mp_passed],
            n_candidates_f64=n_cand,
            n_mp50=n_mp50,
            n_exact=0,
            n_sympy_false_pos=0,
            t_mp50_s=t_mp50_s,
            t_sympy_s=0.0,
        )

    t_sp0 = time.perf_counter()

    def _get_sym_coord(idx: int) -> sp.Expr | None:
        if idx in sym_coord_cache:
            return sym_coord_cache[idx]
        if idx not in exact_pt_cache:
            sobj = _get_struct(idx)
            exact_pt_cache[idx] = _exact_point_for_record(
                line_obj,
                sobj,
                int(line_pts.kinds[idx]),
                float(line_pts.x[idx]),
                float(line_pts.y[idx]),
            )
        pt = exact_pt_cache[idx]
        if pt is None:
            sym_coord_cache[idx] = None
            return None
        raw_c = pt.x if use_x else pt.y
        cleaned = clean_expr(raw_c)
        sym_coord_cache[idx] = cleaned
        return cleaned

    verified: list[tuple[int, int, int]] = []
    false_pos = 0
    for i_val, j_val, k_val, first_longer in mp_passed:
        ci = _get_sym_coord(i_val)
        cj = _get_sym_coord(j_val)
        ck = _get_sym_coord(k_val)
        if ci is None or cj is None or ck is None:
            false_pos += 1
            continue
        d1 = cj - ci
        d2 = ck - cj
        d_long, d_short = (d1, d2) if first_longer else (d2, d1)
        if zero_test(d_long - _PHI_SYM * d_short):
            verified.append((i_val, j_val, k_val))
        else:
            false_pos += 1
    t_sympy_s = time.perf_counter() - t_sp0

    return CertificationResult(
        triples=verified,
        n_candidates_f64=n_cand,
        n_mp50=n_mp50,
        n_exact=len(verified),
        n_sympy_false_pos=false_pos,
        t_mp50_s=t_mp50_s,
        t_sympy_s=t_sympy_s,
    )


def extract_chains_from_triples(
    triples: Sequence[tuple[int, int, int]],
    *,
    top_k: int = 5,
) -> ChainSummary:
    """Compute exact maximal golden-chain counts and histograms via DAG DP.

    Matches :func:`geometor.divine.golden.chains.find_chains_in_sections` and
    :func:`geometor.divine.golden.chains.unpack_chains` exactly: two triples
    ``(i, j, k)`` and ``(j, k, m)`` connect, and chains require length ``>= 2``.

    Args:
        triples: Ordered unique triples ``(i, j, k)`` with ``i < j < k``.
        top_k: Maximum number of longest chain point-index sequences to return.

    Returns:
        :class:`ChainSummary` containing ``n_chains``, ``max_chain``,
        ``chain_hist``, and ``top_chains``.
    """
    unique = sorted(set(triples))
    if len(unique) < 2:
        return ChainSummary(n_chains=0, max_chain=0, chain_hist={}, top_chains=[])

    by_start: dict[tuple[int, int], list[int]] = {}
    for idx, (i_val, j_val, _) in enumerate(unique):
        by_start.setdefault((i_val, j_val), []).append(idx)

    children: list[list[int]] = [[] for _ in unique]
    has_pred = [False] * len(unique)
    for idx, (_, j_val, k_val) in enumerate(unique):
        succs = by_start.get((j_val, k_val))
        if succs:
            for nxt in succs:
                if nxt != idx:
                    children[idx].append(nxt)
                    has_pred[nxt] = True

    n = len(unique)
    hist_dp: list[dict[int, int]] = [{} for _ in range(n)]
    best_len = [1] * n
    best_next: list[int | None] = [None] * n

    # Strictly ordered triples (i < j < k) form a DAG; reverse order is topological
    for idx in range(n - 1, -1, -1):
        ch_list = children[idx]
        if not ch_list:
            hist_dp[idx] = {1: 1}
            continue
        merged: dict[int, int] = {}
        mlen = 1
        mnext: int | None = None
        for nxt in ch_list:
            for clen, cnt in hist_dp[nxt].items():
                new_len = clen + 1
                merged[new_len] = merged.get(new_len, 0) + cnt
            if best_len[nxt] + 1 > mlen:
                mlen = best_len[nxt] + 1
                mnext = nxt
        hist_dp[idx] = merged
        best_len[idx] = mlen
        best_next[idx] = mnext

    roots = [idx for idx in range(n) if not has_pred[idx] and children[idx]]
    if not roots:
        return ChainSummary(n_chains=0, max_chain=0, chain_hist={}, top_chains=[])

    total_hist: dict[int, int] = {}
    for r in roots:
        for clen, cnt in hist_dp[r].items():
            total_hist[clen] = total_hist.get(clen, 0) + cnt

    n_chains = sum(total_hist.values())
    max_chain = max(total_hist.keys())

    # Reconstruct top_k longest chains starting at distinct roots (or top roots)
    top_roots = sorted(roots, key=lambda r: best_len[r], reverse=True)[:top_k]
    top_chains: list[list[int]] = []
    for r in top_roots:
        cur: int | None = r
        seq: list[int] = list(unique[r])
        cur = best_next[r]
        while cur is not None:
            seq.append(unique[cur][2])
            cur = best_next[cur]
        top_chains.append(seq)

    return ChainSummary(
        n_chains=n_chains,
        max_chain=max_chain,
        chain_hist=dict(sorted(total_hist.items())),
        top_chains=top_chains,
    )


# --- Multiprocessing worker state ---
_W_LINES_SREPR: list[str] = []
_W_CIRCLES_SREPR: list[str] = []
_W_LSIGS: np.ndarray | None = None
_W_CSIGS: np.ndarray | None = None
_W_MODE: str = "exact"
_W_REL_TOL: float = 1e-10
_W_ABS_TOL: float = 1e-12
_W_SECTIONS_DIR: str | None = None


def _worker_init(
    lines_srepr: list[str],
    circles_srepr: list[str],
    lsigs: np.ndarray,
    csigs: np.ndarray,
    mode: str,
    rel_tol: float,
    abs_tol: float,
    sections_dir: str | None,
) -> None:
    global _W_LINES_SREPR, _W_CIRCLES_SREPR, _W_LSIGS, _W_CSIGS, _W_MODE
    global _W_REL_TOL, _W_ABS_TOL, _W_SECTIONS_DIR
    _W_LINES_SREPR = lines_srepr
    _W_CIRCLES_SREPR = circles_srepr
    _W_LSIGS = lsigs
    _W_CSIGS = csigs
    _W_MODE = mode
    _W_REL_TOL = rel_tol
    _W_ABS_TOL = abs_tol
    _W_SECTIONS_DIR = sections_dir
    _compile_golden_kernel()


def _scan_orbit_worker(orbit: D2Orbit) -> dict[str, object]:
    assert _W_LSIGS is not None and _W_CSIGS is not None
    t0 = time.perf_counter()
    li = orbit.rep_line_idx
    line_srepr = _W_LINES_SREPR[li]

    t_int0 = time.perf_counter()
    lpts = intersect_line_structures(
        li,
        line_srepr,
        _W_LINES_SREPR,
        _W_CIRCLES_SREPR,
        _W_LSIGS,
        _W_CSIGS,
    )
    t_intersect_s = time.perf_counter() - t_int0

    t_scr0 = time.perf_counter()
    cand_triples = screen_golden_triples_1d(
        lpts.s,
        rel_tol=_W_REL_TOL,
        abs_tol=_W_ABS_TOL,
    )
    t_screen_s = time.perf_counter() - t_scr0

    line_obj: spg.Line = sp.sympify(line_srepr)
    cert = certify_golden_triples(
        li,
        line_obj,
        lpts,
        cand_triples,
        _W_LINES_SREPR,
        _W_CIRCLES_SREPR,
        mode=_W_MODE,
    )

    chains = extract_chains_from_triples(cert.triples)
    if _W_SECTIONS_DIR is not None and cert.triples:
        npz_path = Path(_W_SECTIONS_DIR) / f"orbit_{orbit.orbit_id:04d}.npz"
        _save_tier_b_npz(npz_path, orbit, lpts, cert.triples)
    top_chain_provenance: list[list[list[int]]] = [
        [
            [int(lpts.kinds[p]), int(lpts.struct_ids[p]), int(lpts.branches[p])]
            for p in seq
        ]
        for seq in chains.top_chains[:2]
    ]

    sp.core.cache.clear_cache()
    elapsed_s = time.perf_counter() - t0
    return {
        "orbit_id": orbit.orbit_id,
        "rep_line_idx": li,
        "multiplicity": orbit.multiplicity,
        "members": list(orbit.members),
        "mode": _W_MODE,
        "n_raw": lpts.n_raw,
        "n_pts": lpts.n_pts,
        "n_near_tangencies": lpts.n_near_tangencies,
        "n_clusters": lpts.n_clusters,
        "n_candidates_f64": cert.n_candidates_f64,
        "n_mp50": cert.n_mp50,
        "n_exact": cert.n_exact,
        "n_sections": cert.n_exact if _W_MODE == "exact" else cert.n_mp50,
        "n_sympy_false_pos": cert.n_sympy_false_pos,
        "n_chains": chains.n_chains,
        "max_chain": chains.max_chain,
        "chain_hist": {str(k): v for k, v in chains.chain_hist.items()},
        "top_chain_provenance": top_chain_provenance,
        "t_intersect_s": round(t_intersect_s, 4),
        "t_screen_s": round(t_screen_s, 4),
        "t_mp50_s": round(cert.t_mp50_s, 4),
        "t_sympy_s": round(cert.t_sympy_s, 4),
        "elapsed_s": round(elapsed_s, 4),
    }


def run_fast_l3_scan(
    *,
    workers: int | None = None,
    mode: str = "exact",
    orbit_indices: Sequence[int] | None = None,
    orbit_range: tuple[int, int] | None = None,
    line_indices: Sequence[int] | None = None,
    stride: int | None = None,
    limit: int | None = None,
    rel_tol: float = 1e-10,
    abs_tol: float = 1e-12,
    save_sections: bool = False,
    output_dir: Path | None = None,
    resume: bool = True,
    structures_path: Path | None = None,
) -> Path:
    """Run the fast 2-stage Level 3 orbit scanner with resumable JSONL streaming.

    Args:
        workers: Worker process count (defaults to cgroup CPU quota).
        mode: ``"mp50"`` (60-digit numeric) or ``"exact"`` (full symbolic SymPy proof).
        orbit_indices: Optional explicit orbit IDs to scan.
        orbit_range: Optional half-open ``(start, end)`` slice of orbit IDs.
        line_indices: Optional explicit line indices (mapped to containing orbits).
        stride: Optional sampling stride over orbits (or within ``orbit_range``).
        limit: Optional cap on number of selected orbits.
        rel_tol: Relative screening tolerance for the C two-pointer kernel.
        abs_tol: Additive floor tolerance for the C two-pointer kernel.
        save_sections: Save compact Tier B compressed ``.npz`` triples + provenance per orbit.
        output_dir: Output directory for ``orbit_results.jsonl``.
        resume: Skip orbits already present in ``orbit_results.jsonl``.
        structures_path: Path to ``runs/l3_structures.json``.

    Returns:
        Path to the output ``orbit_results.jsonl`` file.
    """
    repo_root = Path(__file__).resolve().parents[3]
    s_path = structures_path or (repo_root / "runs" / "l3_structures.json")
    n_workers = workers if workers is not None else detect_cgroup_cpus()

    t0 = time.perf_counter()
    lines_srepr, circles_srepr, lsigs, csigs = load_or_build_sigs(s_path, workers=n_workers)
    orbits = partition_d2_orbits(lsigs)
    print(
        f"Loaded {len(lines_srepr)} lines, {len(circles_srepr)} circles "
        f"-> {len(orbits)} D2 orbits in {time.perf_counter() - t0:.2f}s",
        flush=True,
    )

    if line_indices is not None:
        line_to_orbit = {m: o for o in orbits for m in o.members}
        chosen_ids = list(
            dict.fromkeys(line_to_orbit[int(li)].orbit_id for li in line_indices)
        )
        selected = [orbits[oid] for oid in chosen_ids]
    elif orbit_indices is not None:
        selected = [orbits[int(oid)] for oid in orbit_indices]
    else:
        if orbit_range is not None:
            start, end = orbit_range
            selected = list(orbits[max(0, start) : min(len(orbits), end)])
        else:
            selected = list(orbits)
        if stride is not None and stride > 1:
            selected = selected[::stride]
    if limit is not None:
        selected = selected[:limit]

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    out_dir = output_dir or (repo_root / "runs" / f"l3_fast_{mode}_{stamp}")
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / "orbit_results.jsonl"
    sections_dir: str | None = str(out_dir / "sections") if save_sections else None
    if sections_dir is not None:
        Path(sections_dir).mkdir(parents=True, exist_ok=True)

    done_ids: set[int] = set()
    if resume and jsonl_path.exists():
        for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
            if not raw_line.strip():
                continue
            rec = json.loads(raw_line)
            done_ids.add(int(rec["orbit_id"]))

    pending = [o for o in selected if o.orbit_id not in done_ids]
    print(
        f"Scanning {len(pending)}/{len(selected)} orbits ({len(done_ids)} cached) "
        f"mode={mode}, workers={n_workers} -> {jsonl_path}",
        flush=True,
    )
    if not pending:
        return jsonl_path

    # Pre-compile the C screening kernel once in the parent before forking workers.
    _compile_golden_kernel()

    t1 = time.perf_counter()
    if n_workers <= 1 or len(pending) == 1:
        _worker_init(
            lines_srepr, circles_srepr, lsigs, csigs, mode, rel_tol, abs_tol, sections_dir
        )
        with jsonl_path.open("a", encoding="utf-8") as fh:
            for offset, orbit in enumerate(pending, 1):
                rec = _scan_orbit_worker(orbit)
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                print(
                    f"  [{offset}/{len(pending)}] orbit={rec['orbit_id']} "
                    f"line={rec['rep_line_idx']} (x{rec['multiplicity']}) | "
                    f"pts={rec['n_pts']}, f64={rec['n_candidates_f64']}, "
                    f"mp50={rec['n_mp50']}, exact={rec['n_exact']}, "
                    f"chains={rec['n_chains']} (max {rec['max_chain']}) | "
                    f"int={rec['t_intersect_s']}s scr={rec['t_screen_s']}s "
                    f"mp={rec['t_mp50_s']}s sp={rec['t_sympy_s']}s "
                    f"tot={rec['elapsed_s']}s",
                    flush=True,
                )
    else:
        with (
            Pool(
                processes=n_workers,
                initializer=_worker_init,
                initargs=(
                    lines_srepr,
                    circles_srepr,
                    lsigs,
                    csigs,
                    mode,
                    rel_tol,
                    abs_tol,
                    sections_dir,
                ),
            ) as pool,
            jsonl_path.open("a", encoding="utf-8") as fh,
        ):
            for offset, rec in enumerate(pool.imap_unordered(_scan_orbit_worker, pending), 1):
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                if offset <= 10 or offset % 25 == 0 or offset == len(pending):
                    print(
                        f"  [{offset}/{len(pending)}] orbit={rec['orbit_id']} "
                        f"line={rec['rep_line_idx']} (x{rec['multiplicity']}) | "
                        f"pts={rec['n_pts']}, f64={rec['n_candidates_f64']}, "
                        f"mp50={rec['n_mp50']}, exact={rec['n_exact']}, "
                        f"chains={rec['n_chains']} (max {rec['max_chain']}) | "
                        f"int={rec['t_intersect_s']}s scr={rec['t_screen_s']}s "
                        f"mp={rec['t_mp50_s']}s sp={rec['t_sympy_s']}s "
                        f"tot={rec['elapsed_s']}s",
                        flush=True,
                    )

    print(
        f"Done in {time.perf_counter() - t1:.2f}s -> {jsonl_path}",
        flush=True,
    )
    return jsonl_path


def expand_d2_results(jsonl_path: Path, output_path: Path | None = None) -> dict[str, object]:
    """Expand orbit JSONL metrics back to full ``D2``-weighted 17,562-line totals.

    Args:
        jsonl_path: Path to ``orbit_results.jsonl``.
        output_path: Optional path to write the aggregated summary JSON.

    Returns:
        Summary dictionary with expanded totals, chain histogram, and timing stats.
    """
    records = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    total_lines_covered = 0
    total_sections_expanded = 0
    total_chains_expanded = 0
    total_sympy_false_pos = 0
    global_max_chain = 0
    chain_hist_expanded: dict[int, int] = {}

    sum_t_int = 0.0
    sum_t_scr = 0.0
    sum_t_mp50 = 0.0
    sum_t_sympy = 0.0
    sum_elapsed = 0.0

    for rec in records:
        mult = int(rec["multiplicity"])
        total_lines_covered += mult
        total_sections_expanded += mult * int(rec["n_sections"])
        total_chains_expanded += mult * int(rec["n_chains"])
        total_sympy_false_pos += int(rec.get("n_sympy_false_pos", 0))
        global_max_chain = max(global_max_chain, int(rec["max_chain"]))
        for k_str, v in rec.get("chain_hist", {}).items():
            k_int = int(k_str)
            chain_hist_expanded[k_int] = chain_hist_expanded.get(k_int, 0) + mult * int(v)
        sum_t_int += float(rec.get("t_intersect_s", 0.0))
        sum_t_scr += float(rec.get("t_screen_s", 0.0))
        sum_t_mp50 += float(rec.get("t_mp50_s", 0.0))
        sum_t_sympy += float(rec.get("t_sympy_s", 0.0))
        sum_elapsed += float(rec.get("elapsed_s", 0.0))

    top_orbits = sorted(
        records,
        key=lambda r: (int(r["max_chain"]), int(r["n_sections"])),
        reverse=True,
    )[:10]

    n_orbits = len(records)
    summary: dict[str, object] = {
        "n_orbits": n_orbits,
        "total_lines_covered": total_lines_covered,
        "total_sections_expanded": total_sections_expanded,
        "total_chains_expanded": total_chains_expanded,
        "total_sympy_false_pos": total_sympy_false_pos,
        "global_max_chain": global_max_chain,
        "chain_hist_expanded": {
            str(k): chain_hist_expanded[k] for k in sorted(chain_hist_expanded)
        },
        "avg_t_intersect_s": round(sum_t_int / n_orbits, 4) if n_orbits else 0.0,
        "avg_t_screen_s": round(sum_t_scr / n_orbits, 4) if n_orbits else 0.0,
        "avg_t_mp50_s": round(sum_t_mp50 / n_orbits, 4) if n_orbits else 0.0,
        "avg_t_sympy_s": round(sum_t_sympy / n_orbits, 4) if n_orbits else 0.0,
        "avg_elapsed_s": round(sum_elapsed / n_orbits, 4) if n_orbits else 0.0,
        "total_cpu_s": round(sum_elapsed, 2),
        "top_orbits": [
            {
                "orbit_id": r["orbit_id"],
                "rep_line_idx": r["rep_line_idx"],
                "multiplicity": r["multiplicity"],
                "n_pts": r["n_pts"],
                "n_sections": r["n_sections"],
                "n_chains": r["n_chains"],
                "max_chain": r["max_chain"],
            }
            for r in top_orbits
        ],
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _trace_directed_ranges(
    triples: np.ndarray,
    pt_s: np.ndarray,
    direction: str,
    *,
    min_segments: int,
    top_min_segments: int,
) -> tuple[dict[int, int], list[dict[str, object]], int]:
    """Trace maximal monotonic ranges in a single direction along sorted ``pt_s``."""
    edges: dict[tuple[int, int], list[int]] = {}
    in_deg: dict[tuple[int, int], int] = defaultdict(int)
    for row in triples:
        i, j, k = int(row[0]), int(row[1]), int(row[2])
        d1 = float(pt_s[j] - pt_s[i])
        d2 = float(pt_s[k] - pt_s[j])
        if (direction == "expanding" and d2 > d1) or (
            direction == "contracting" and d2 < d1
        ):
            edges.setdefault((i, j), []).append(k)
            in_deg[(j, k)] += 1

    branch_count = sum(1 for vs in edges.values() if len(vs) > 1)
    seg_hist: dict[int, int] = defaultdict(int)
    long_ranges: list[dict[str, object]] = []

    def _emit(pts: list[int]) -> None:
        k_seg = len(pts) - 1
        if k_seg < min_segments:
            return
        seg_hist[k_seg] += 1
        if k_seg >= top_min_segments:
            s_start = float(pt_s[pts[0]])
            s_end = float(pt_s[pts[-1]])
            long_ranges.append(
                {
                    "direction": direction,
                    "k_segments": k_seg,
                    "n_points": len(pts),
                    "point_indices": pts,
                    "s_start": s_start,
                    "s_end": s_end,
                    "span": s_end - s_start,
                    "s_coords": [float(pt_s[idx]) for idx in pts],
                }
            )

    starts = [u for u in edges if in_deg[u] == 0]
    for u in starts:
        if branch_count == 0:
            pts = [u[0], u[1]]
            cur = u
            while cur in edges:
                nxt_k = edges[cur][0]
                pts.append(nxt_k)
                cur = (cur[1], nxt_k)
            _emit(pts)
        else:
            stack: list[tuple[tuple[int, int], list[int]]] = [(u, [u[0], u[1]])]
            while stack:
                cur, pts = stack.pop()
                if cur not in edges:
                    _emit(pts)
                else:
                    for nxt_k in edges[cur]:
                        stack.append(((cur[1], nxt_k), [*pts, nxt_k]))

    return dict(seg_hist), long_ranges, branch_count


def extract_progressive_ranges_from_triples(
    triples: np.ndarray,
    pt_s: np.ndarray,
    *,
    min_segments: int = 3,
    top_min_segments: int = 10,
) -> tuple[dict[int, int], dict[int, int], list[dict[str, object]], int]:
    r"""Extract monotonic progressive golden ranges from certified triples on one line.

    Separates strictly expanding triples (``d2 > d1``, ratio :math:`\varphi`) from
    strictly contracting triples (``d2 < d1``, ratio :math:`1/\varphi`) along sorted
    1D coordinates ``pt_s``, then traces maximal directed chains starting from edges
    with zero in-degree.

    Args:
        triples: Integer array of shape ``(m, 3)`` with sorted point indices ``(i, j, k)``.
        pt_s: 1D float64 array of sorted signed coordinates along the line.
        min_segments: Minimum number of consecutive segments to count (default ``3``).
        top_min_segments: Minimum segment count retained in ``long_ranges`` (default ``10``).

    Returns:
        Tuple ``(hist_expanding, hist_contracting, long_ranges, branch_count)``.
    """
    hist_exp, long_exp, br_exp = _trace_directed_ranges(
        triples,
        pt_s,
        "expanding",
        min_segments=min_segments,
        top_min_segments=top_min_segments,
    )
    hist_con, long_con, br_con = _trace_directed_ranges(
        triples,
        pt_s,
        "contracting",
        min_segments=min_segments,
        top_min_segments=top_min_segments,
    )
    return hist_exp, hist_con, [*long_exp, *long_con], br_exp + br_con


def extract_progressive_ranges(
    sections_dir: Path,
    *,
    output_path: Path | None = None,
    min_segments: int = 3,
    top_k: int = 40,
    top_min_segments: int = 10,
) -> dict[str, object]:
    """Aggregate D2-weighted monotonic progressive golden ranges across ``orbit_*.npz`` files.

    Args:
        sections_dir: Directory containing Tier B ``orbit_*.npz`` archives.
        output_path: Optional path to write the JSON summary.
        min_segments: Minimum consecutive segment count to include in histograms.
        top_k: Maximum number of longest range records retained in ``top_ranges``.
        top_min_segments: Minimum segment count required for candidate ``top_ranges``.

    Returns:
        Summary dictionary with expanded histograms, branch counts, and top ranges.
    """
    t0 = time.perf_counter()
    hist_total_expanded: dict[int, int] = defaultdict(int)
    hist_exp_expanded: dict[int, int] = defaultdict(int)
    hist_con_expanded: dict[int, int] = defaultdict(int)
    hist_total_orbits: dict[int, int] = defaultdict(int)
    total_branches = 0
    all_long: list[dict[str, object]] = []
    max_k_global = 0
    n_scanned = 0

    for npz_path in sorted(sections_dir.glob("orbit_*.npz")):
        n_scanned += 1
        with np.load(npz_path) as data:
            triples = data["triples"]
            if len(triples) == 0:
                continue
            pt_s = data["pt_s"]
            pt_x = data["pt_x"]
            pt_y = data["pt_y"]
            oid = int(data["orbit_id"])
            rep_li = int(data["rep_line_idx"])
            mult = int(data["multiplicity"])
            members = [int(x) for x in data["members"].tolist()]

        hist_exp, hist_con, longs, branches = extract_progressive_ranges_from_triples(
            triples,
            pt_s,
            min_segments=min_segments,
            top_min_segments=top_min_segments,
        )
        total_branches += branches
        for h_dir, dst_dir in (
            (hist_exp, hist_exp_expanded),
            (hist_con, hist_con_expanded),
        ):
            for k_seg, cnt in h_dir.items():
                hist_total_orbits[k_seg] += cnt
                hist_total_expanded[k_seg] += mult * cnt
                dst_dir[k_seg] += mult * cnt
                if k_seg > max_k_global:
                    max_k_global = k_seg

        for item in longs:
            pts = item["point_indices"]
            assert isinstance(pts, list)
            item["orbit_id"] = oid
            item["rep_line_idx"] = rep_li
            item["multiplicity"] = mult
            item["members"] = members
            item["xy_start"] = [float(pt_x[pts[0]]), float(pt_y[pts[0]])]
            item["xy_end"] = [float(pt_x[pts[-1]]), float(pt_y[pts[-1]])]
            item["npz_path"] = str(npz_path)
            all_long.append(item)

    all_long.sort(
        key=lambda r: (int(r["k_segments"]), -int(r["orbit_id"])),
        reverse=True,
    )
    elapsed = time.perf_counter() - t0
    summary: dict[str, object] = {
        "n_orbits_scanned": n_scanned,
        "elapsed_s": round(elapsed, 2),
        "total_branch_vertices": total_branches,
        "max_k_segments": max_k_global,
        "max_n_points": max_k_global + 1 if max_k_global else 0,
        "total_ranges_expanded": sum(hist_total_expanded.values()),
        "total_ranges_orbits": sum(hist_total_orbits.values()),
        "hist_total_expanded": {
            str(k): hist_total_expanded[k] for k in sorted(hist_total_expanded)
        },
        "hist_expanding_expanded": {
            str(k): hist_exp_expanded[k] for k in sorted(hist_exp_expanded)
        },
        "hist_contracting_expanded": {
            str(k): hist_con_expanded[k] for k in sorted(hist_con_expanded)
        },
        "hist_total_orbits": {
            str(k): hist_total_orbits[k] for k in sorted(hist_total_orbits)
        },
        "top_ranges": all_long[:top_k],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
