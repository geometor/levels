"""Build standalone offline interactive Three.js 3D Golden Cathedral viewer."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[3]
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from geometor.levels import build_level  # noqa: E402
from geometor.levels.field_render import (  # noqa: E402
    SCALE_FAMILY_SPECS,
    classify_scale_family,
)
from geometor.levels.l3_fast_scan import extract_progressive_ranges_from_triples  # noqa: E402

_PHI = (1.0 + math.sqrt(5.0)) / 2.0
_SIN_ALPHA = _PHI ** -3
_COS_ALPHA = math.sqrt(1.0 - _SIN_ALPHA * _SIN_ALPHA)
_TAN_ALPHA = _SIN_ALPHA / _COS_ALPHA


def _build_ladder_roof(
    xs: list[float],
    ys: list[float],
    k_seg: int,
    oid: int,
) -> dict[str, object]:
    """Compute exact vanishing apex P_inf and tangent kiss beads t_m (alpha=13.6546 deg)."""
    xs_o = list(xs)
    ys_o = list(ys)
    d_first = math.hypot(xs_o[1] - xs_o[0], ys_o[1] - ys_o[0])
    d_last = math.hypot(xs_o[-1] - xs_o[-2], ys_o[-1] - ys_o[-2])
    if d_last < d_first:
        xs_o.reverse()
        ys_o.reverse()
    g0 = math.hypot(xs_o[1] - xs_o[0], ys_o[1] - ys_o[0])
    span_tot = math.hypot(xs_o[-1] - xs_o[0], ys_o[-1] - ys_o[0])
    ux = (xs_o[-1] - xs_o[0]) / span_tot
    uy = (ys_o[-1] - ys_o[0]) / span_tot
    ax = xs_o[0] - g0 * _PHI * ux
    ay = ys_o[0] - g0 * _PHI * uy
    beads: list[list[float]] = []
    for m in range(len(xs_o) - 1):
        dm = math.hypot(xs_o[m + 1] - xs_o[m], ys_o[m + 1] - ys_o[m])
        rm = 0.5 * dm
        cx_m = 0.5 * (xs_o[m] + xs_o[m + 1])
        cy_m = 0.5 * (ys_o[m] + ys_o[m + 1])
        tx_m = cx_m - rm * _SIN_ALPHA * ux
        ty_m = cy_m - rm * _SIN_ALPHA * uy
        tz_m = rm * _COS_ALPHA
        beads.append([round(tx_m, 5), round(ty_m, 5), round(tz_m, 5)])
    if k_seg == 14:
        col_hex = "#fff4d1"
    else:
        fidx = classify_scale_family(g0)
        col_hex = str(SCALE_FAMILY_SPECS[fidx]["hex"]) if fidx >= 0 else "#4cc9f0"
    return {
        "k": k_seg,
        "oid": oid,
        "color": col_hex,
        "apex": [round(ax, 5), round(ay, 5)],
        "tip": beads[-1],
        "cone_r": round(span_tot + g0 * _PHI, 3),
        "beads": beads,
    }


def _collect_data() -> dict[str, object]:
    """Extract compact JSON geometry for the offline Three.js cathedral."""
    base = _REPO / "runs" / "runpod_l3_waves"
    sec_dir = base / "sections"
    pr = json.loads((base / "progressive_ranges_summary.json").read_text(encoding="utf-8"))

    with np.load(sec_dir / "orbit_3265.npz") as dat:
        tri = dat["triples"]
        pt_s = dat["pt_s"]
        pt_x = dat["pt_x"]
        pt_y = dat["pt_y"]

    _, _, longs, _ = extract_progressive_ranges_from_triples(
        tri, pt_s, min_segments=3, top_min_segments=14
    )
    exp_pts = next(it for it in longs if it["direction"] == "expanding")["point_indices"]
    con_pts = next(it for it in longs if it["direction"] == "contracting")["point_indices"]
    assert isinstance(exp_pts, list) and isinstance(con_pts, list)

    exp_x = [round(float(pt_x[i]), 5) for i in exp_pts]
    con_x = [round(float(pt_x[i]), 5) for i in con_pts]
    y0 = round(float(pt_y[exp_pts[0]]), 5)

    # Nested smaller sub-arches inside orbit 3265
    rng = np.random.default_rng(11)
    in_mask = (
        (pt_x[tri[:, 0]] >= 0.15)
        & (pt_x[tri[:, 2]] <= 29.3)
        & ((pt_x[tri[:, 2]] - pt_x[tri[:, 0]]) >= 0.03)
        & ((pt_x[tri[:, 2]] - pt_x[tri[:, 0]]) <= 9.5)
    )
    cand_idx = np.flatnonzero(in_mask)
    if len(cand_idx) > 220:
        cand_idx = rng.choice(cand_idx, size=220, replace=False)
    nested: list[list[float]] = []
    for ti in cand_idx:
        i0, i1, i2 = int(tri[ti, 0]), int(tri[ti, 1]), int(tri[ti, 2])
        for a, b in ((i0, i1), (i1, i2)):
            xa, xb = float(pt_x[a]), float(pt_x[b])
            if 0.025 <= abs(xb - xa) <= 5.2:
                nested.append([round(xa, 4), round(y0, 4), round(xb, 4), round(y0, 4)])

    # 32 D2-expanded k=13 arcades + exact tangent roofline metadata for all 36 ladders
    k13_segs: list[list[float]] = []
    ladders: list[dict[str, object]] = [
        _build_ladder_roof(exp_x, [y0] * len(exp_x), 14, 3265),
        _build_ladder_roof(list(reversed(con_x)), [y0] * len(con_x), 14, 3265),
    ]
    seen_k13: set[tuple[int, int, int, int]] = set()
    for item in pr.get("top_ranges", []):
        if int(item["k_segments"]) != 13:
            continue
        oid = int(item["orbit_id"])
        pts = list(item["point_indices"])
        with np.load(sec_dir / f"orbit_{oid:04d}.npz") as d_k:
            xs = [float(d_k["pt_x"][i]) for i in pts]
            ys = [float(d_k["pt_y"][i]) for i in pts]
        for fx, fy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            p_a = (round(fx * xs[0] * 100), round(fy * ys[0] * 100))
            p_b = (round(fx * xs[-1] * 100), round(fy * ys[-1] * 100))
            key = (p_a[0], p_a[1], p_b[0], p_b[1]) if p_a <= p_b else (
                p_b[0], p_b[1], p_a[0], p_a[1]
            )
            if key in seen_k13:
                continue
            seen_k13.add(key)
            fxs = [fx * xv for xv in xs]
            fys = [fy * yv for yv in ys]
            ladders.append(_build_ladder_roof(fxs, fys, 13, oid))
            for m in range(len(xs) - 1):
                k13_segs.append(
                    [
                        round(fxs[m], 4),
                        round(fys[m], 4),
                        round(fxs[m + 1], 4),
                        round(fys[m + 1], 4),
                    ]
                )

    # D-pencil rays on floor z=0
    m2 = build_level(2)
    l2_xy = {m2[p].ID: (float(p.x.evalf()), float(p.y.evalf())) for p in m2.points}
    dx_p, dy_p = l2_xy["D"]
    d_rays: list[list[float]] = []
    for p_ord in (5, 6, 7, 8):
        dx = exp_x[p_ord] - dx_p
        dy = y0 - dy_p
        d_rays.append(
            [
                round(dx_p - dx * 0.6, 4),
                round(dy_p - dy * 0.6, 4),
                round(dx_p + dx * 2.2, 4),
                round(dy_p + dy * 2.2, 4),
            ]
        )

    # 24,000 real golden floor points inside r <= 42
    fx_list: list[np.ndarray] = []
    fy_list: list[np.ndarray] = []
    for p in sorted(sec_dir.glob("orbit_*.npz"))[::18]:
        with np.load(p) as dat:
            if len(dat["triples"]) == 0:
                continue
            rx, ry = dat["pt_x"], dat["pt_y"]
        ok = np.flatnonzero(np.hypot(rx, ry) <= 42.0)
        if len(ok) > 36:
            ok = ok[:: max(1, len(ok) // 36)]
        for sxf, syf in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
            fx_list.append(sxf * rx[ok])
            fy_list.append(syf * ry[ok])
    all_x = np.concatenate(fx_list)
    all_y = np.concatenate(fy_list)
    if len(all_x) > 24000:
        sel = rng.choice(len(all_x), size=24000, replace=False)
        all_x, all_y = all_x[sel], all_y[sel]
    stars_flat: list[float] = []
    for xv, yv in zip(all_x.tolist(), all_y.tolist(), strict=True):
        stars_flat.extend([round(xv, 3), round(yv, 3)])

    # Exact 150-line 12-fold twisted polar star (75 gold +θ* mod 30°, 75 cyan -θ* mod 30°)
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    theta_star = math.degrees(math.atan(1.0 / (math.sqrt(3.0) * (phi**3))))
    targets = (
        theta_star, 30.0 - theta_star, 30.0 + theta_star,
        60.0 - theta_star, 60.0 + theta_star, 90.0 - theta_star,
    )
    chiral_a_targets = tuple(k * 30.0 + theta_star for k in range(6))
    star_gold: list[list[float]] = []
    star_cyan: list[list[float]] = []
    with np.load(_REPO / "runs" / "l3_structures_sigs.npz") as sdat:
        lsigs = sdat["lsigs"]
    half_len = 36.0
    for a_v, b_v, c_v in lsigs:
        a, b, c = float(a_v), float(b_v), float(c_v)
        ang = math.degrees(math.atan2(a, -b)) % 180.0
        deg_f = min(ang, 180.0 - ang)
        if not any(abs(deg_f - tg) < 0.01 for tg in targets):
            continue
        n2 = a * a + b * b
        if n2 < 1e-30:
            continue
        nm = math.sqrt(n2)
        p0x, p0y = -a * c / n2, -b * c / n2
        ux, uy = -b / nm, a / nm
        seg = [
            round(p0x - ux * half_len, 3), round(p0y - uy * half_len, 3),
            round(p0x + ux * half_len, 3), round(p0y + uy * half_len, 3),
        ]
        if any(abs(ang - tg) < 0.01 for tg in chiral_a_targets):
            star_gold.append(seg)
        else:
            star_cyan.append(seg)

    # Compact GPU-batched tangent rooflines for k=11..12 and k=9..10 (colored by k or scale)
    k_hex_map = {
        9: "#ff4dff",
        10: "#ff4dff",
        11: "#fb923c",
        12: "#fb923c",
        13: "#ffd166",
        14: "#fff8e0",
    }

    def _hex_rgb01(hx: str) -> tuple[float, float, float]:
        s = hx.lstrip("#")
        return (round(int(s[0:2], 16) / 255.0, 3),
                round(int(s[2:4], 16) / 255.0, 3),
                round(int(s[4:6], 16) / 255.0, 3))

    def _collect_ray_tier(k_lo: int, k_hi: int, r_max: float) -> dict[str, list[float]]:
        pos: list[float] = []
        col_k: list[float] = []
        col_s: list[float] = []
        rays_npz = base / "all_tangent_rays.npz"
        if not rays_npz.exists():
            return {"pos": pos, "col_k": col_k, "col_s": col_s}
        seen_r: set[tuple[int, int, int, int]] = set()
        with np.load(rays_npz) as rd:
            rax, ray_y = rd["ax"], rd["ay"]
            rtx, rty, rtz = rd["tx"], rd["ty"], rd["tz"]
            rk, rfam = rd["k"], rd["fam"]
        mask = (rk >= k_lo) & (rk <= k_hi)
        for i in np.flatnonzero(mask):
            ax_i, ay_i = float(rax[i]), float(ray_y[i])
            tx_i, ty_i, tz_i = float(rtx[i]), float(rty[i]), float(rtz[i])
            if math.hypot(ax_i, ay_i) > r_max:
                continue
            dx_i, dy_i = tx_i - ax_i, ty_i - ay_i
            sl = math.hypot(dx_i, dy_i)
            if sl > r_max * 1.25:
                sc_f = (r_max * 1.25) / max(sl, 1e-9)
                tx_i = ax_i + dx_i * sc_f
                ty_i = ay_i + dy_i * sc_f
                tz_i *= sc_f
            kv = int(rk[i])
            fi = int(rfam[i])
            rk_rgb = _hex_rgb01(k_hex_map.get(kv, "#ff4dff"))
            rs_rgb = _hex_rgb01(str(SCALE_FAMILY_SPECS[fi]["hex"]) if fi >= 0 else "#4cc9f0")
            for fx, fy in ((1.0, 1.0), (-1.0, 1.0), (1.0, -1.0), (-1.0, -1.0)):
                p0 = (round(fx * ax_i * 20), round(fy * ay_i * 20))
                p1 = (round(fx * tx_i * 20), round(fy * ty_i * 20))
                key = (p0[0], p0[1], p1[0], p1[1])
                if key in seen_r:
                    continue
                seen_r.add(key)
                pos.extend([
                    round(fx * ax_i, 3), round(fy * ay_i, 3), 0.0,
                    round(fx * tx_i, 3), round(fy * ty_i, 3), round(tz_i, 3),
                ])
                col_k.extend([*rk_rgb, *rk_rgb])
                col_s.extend([*rs_rgb, *rs_rgb])
        return {"pos": pos, "col_k": col_k, "col_s": col_s}

    roofs_1112 = _collect_ray_tier(11, 12, 60.0)
    roofs_910 = _collect_ray_tier(9, 10, 40.0)

    # Tag each k=13/14 ladder with its depth-k color too so Color Mode toggles cleanly
    for lad in ladders:
        lad["color_k"] = "#fff8e0" if int(lad["k"]) == 14 else "#ffd166"  # type: ignore[arg-type]
        lad["color_scale"] = lad["color"]

    return {
        "exp_x": exp_x,
        "con_x": con_x,
        "y0": y0,
        "nested": nested,
        "k13": k13_segs,
        "ladders": ladders,
        "roofs_1112": roofs_1112,
        "roofs_910": roofs_910,
        "tan_alpha": round(_TAN_ALPHA, 8),
        "d_rays": d_rays,
        "stars": stars_flat,
        "star_gold": star_gold,
        "star_cyan": star_cyan,
    }


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>GEOMETOR Level 3 — 3D Golden Cathedral</title>
<style>
  html, body {
    margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden;
    background: #05070c; color: #f1f5f9;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  canvas { display: block; width: 100%; height: 100%; }
  .panel {
    position: fixed; top: 16px; left: 16px; width: 270px;
    background: rgba(8, 12, 20, 0.78); backdrop-filter: blur(10px);
    border: 1px solid rgba(76, 201, 240, 0.28); border-radius: 10px;
    padding: 14px 16px; font-size: 12px; line-height: 1.5;
  }
  .panel h1 { margin: 0 0 4px 0; font-size: 14px; color: #ffd166; letter-spacing: 0.02em; }
  .panel .sub { color: #94a3b8; font-size: 11px; margin-bottom: 10px; }
  .grp {
    margin: 10px 0 6px; color: #4cc9f0; font-size: 10px;
    text-transform: uppercase; letter-spacing: 0.1em;
  }
  label { display: flex; align-items: center; gap: 8px; cursor: pointer; margin: 3px 0; }
  .btns { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin-top: 6px; }
  button {
    background: rgba(30, 41, 59, 0.85); color: #f8f9fa; border: 1px solid #334155;
    border-radius: 6px; padding: 6px 8px; font: inherit; font-size: 11px; cursor: pointer;
  }
  button:hover { border-color: #ffd166; color: #ffd166; }
  .hint {
    position: fixed; bottom: 14px; left: 16px; color: #94a3b8; font-size: 11px;
    background: rgba(5,7,12,0.65); padding: 6px 10px; border-radius: 6px;
  }
</style>
</head>
<body>
<div class="panel">
  <h1>3D Golden Cathedral</h1>
  <div class="sub">Level 3 · Perpendicular Semicircular Vaults</div>
  <div class="grp">Layers</div>
  <label><input type="checkbox" id="tgK14" checked /> Twin k=14 Lucas-29 Vaults</label>
  <label><input type="checkbox" id="tgNest" checked /> Nested Sub-Arches (orbit 3265)</label>
  <label><input type="checkbox" id="tgK13" checked /> 32 Cyan k=13 Arcades</label>
  <label><input type="checkbox" id="tgRoofs" checked /> Tangent Rooflines k=13–14 (34)</label>
  <label><input type="checkbox" id="tgRoof1112" /> Tangent Rooflines k=11–12</label>
  <label><input type="checkbox" id="tgRoof910" /> Tangent Rooflines k=9–10</label>
  <label><input type="checkbox" id="tgCones" /> Vanishing-Apex Cones</label>
  <div class="grp">Roofline Color Mode</div>
  <div style="display:flex;gap:10px;font-size:11px;margin-bottom:6px;">
    <label style="margin:0;"><input type="radio" name="colMode" value="k" checked /> Depth k</label>
    <label style="margin:0;">
      <input type="radio" name="colMode" value="scale" /> Scale Family
    </label>
  </div>
  <label><input type="checkbox" id="tgPen" checked /> D-Pencil &amp; L1 Vesica</label>
  <label><input type="checkbox" id="tgStar12" checked /> 12-Fold Twisted Star (±7.761°)</label>
  <label><input type="checkbox" id="tgRefl" checked /> Mirror Reflections (z &lt; 0)</label>
  <label><input type="checkbox" id="tgStars" checked /> Golden Floor Points</label>
  <div class="grp">Projection</div>
  <div style="display:flex;gap:10px;font-size:11px;margin-bottom:6px;">
    <label style="margin:0;">
      <input type="radio" name="projMode" value="persp" checked /> Perspective
    </label>
    <label style="margin:0;">
      <input type="radio" name="projMode" value="ortho" /> Orthographic
    </label>
  </div>
  <div class="grp">Camera Views</div>
  <div class="btns">
    <button data-preset="micro">Micro P₀–P₄</button>
    <button data-preset="tunnel">Colonnade Fly</button>
    <button data-preset="twin">Twin Lucas-29</button>
    <button data-preset="roofs">Roofline Gable</button>
    <button data-preset="south_elev">South Elev (x,z)</button>
    <button data-preset="east_elev">East Elev (y,z)</button>
    <button data-preset="city" style="grid-column:span 2;">Full 3D City</button>
  </div>
  <div style="margin-top:8px;">
    <button id="btnOrbit" style="width:100%;">▶ Auto-Orbit Tour</button>
  </div>
</div>
<div class="hint">Drag: Orbit · Shift/Right-Drag: Pan · Wheel: Zoom (0.05 – 120)</div>
<script src="./vendor/three.global.js"></script>
<script id="cathedral-data" type="application/json">__JSON_DATA__</script>
<script>
(() => {
  const DATA = JSON.parse(document.getElementById('cathedral-data').textContent);
  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x05070c);
  scene.fog = new THREE.FogExp2(0x05070c, 0.0085);

  const perspCam = new THREE.PerspectiveCamera(
    46, window.innerWidth / window.innerHeight, 0.005, 500
  );
  const orthoCam = new THREE.OrthographicCamera(-20, 20, 12, -12, 0.005, 500);
  let activeCam = perspCam;
  let projMode = 'persp';
  const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  document.body.appendChild(renderer.domElement);

  // World-up = Z so (x, y) is the Euclidean plane and arches rise perpendicular into +Z
  perspCam.up.set(0, 0, 1);
  orthoCam.up.set(0, 0, 1);

  const makeArch = (x0, y0, x1, y1, color, opacity, segs = 44, ribbon = true) => {
    const grp = new THREE.Group();
    const mx = 0.5 * (x0 + x1), my = 0.5 * (y0 + y1);
    const dx = 0.5 * (x1 - x0), dy = 0.5 * (y1 - y0);
    const r = Math.hypot(dx, dy);
    const pts = [];
    for (let k = 0; k <= segs; k++) {
      const a = Math.PI - (k / segs) * Math.PI;
      pts.push(new THREE.Vector3(mx + dx * Math.cos(a), my + dy * Math.cos(a), r * Math.sin(a)));
    }
    const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
    grp.add(new THREE.Line(
      lineGeo,
      new THREE.LineBasicMaterial({ color, transparent: true, opacity })
    ));
    if (ribbon) {
      const verts = [];
      for (let k = 0; k < segs; k++) {
        const p0 = pts[k], p1 = pts[k + 1];
        verts.push(p0.x, p0.y, 0, p1.x, p1.y, 0, p1.x, p1.y, p1.z);
        verts.push(p0.x, p0.y, 0, p1.x, p1.y, p1.z, p0.x, p0.y, p0.z);
      }
      const meshGeo = new THREE.BufferGeometry();
      meshGeo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
      grp.add(new THREE.Mesh(meshGeo, new THREE.MeshBasicMaterial({
        color, transparent: true, opacity: opacity * 0.14,
        side: THREE.DoubleSide, depthWrite: false,
      })));
    }
    return grp;
  };

  // Floor rings + carrier + x=0 axis
  const floorGrp = new THREE.Group();
  [5, 10, 20, 29.2254, 40].forEach((rr) => {
    const pts = [];
    for (let k = 0; k <= 96; k++) {
      const a = (k / 96) * Math.PI * 2;
      pts.push(new THREE.Vector3(rr * Math.cos(a), rr * Math.sin(a), 0));
    }
    floorGrp.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({
        color: rr > 28 && rr < 30 ? 0xffd166 : 0x1e293b,
        transparent: true, opacity: 0.45,
      })
    ));
  });
  floorGrp.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(-42, DATA.y0, 0), new THREE.Vector3(42, DATA.y0, 0)
    ]),
    new THREE.LineBasicMaterial({ color: 0x8be9fd, transparent: true, opacity: 0.65 })
  ));
  floorGrp.add(new THREE.Line(
    new THREE.BufferGeometry().setFromPoints([
      new THREE.Vector3(0, -42, 0), new THREE.Vector3(0, 42, 0)
    ]),
    new THREE.LineBasicMaterial({ color: 0x4cc9f0, transparent: true, opacity: 0.45 })
  ));
  scene.add(floorGrp);

  // Twin k=14 vaults
  const gK14 = new THREE.Group();
  for (let m = 0; m < DATA.exp_x.length - 1; m++) {
    const c = m % 2 === 0 ? 0xffd166 : 0xf77f00;
    gK14.add(makeArch(DATA.exp_x[m], DATA.y0, DATA.exp_x[m + 1], DATA.y0, c, 0.98, 48, true));
  }
  for (let m = 0; m < DATA.con_x.length - 1; m++) {
    const c = m % 2 === 0 ? 0xffd166 : 0xf77f00;
    gK14.add(makeArch(DATA.con_x[m], DATA.y0, DATA.con_x[m + 1], DATA.y0, c, 0.98, 48, true));
  }
  scene.add(gK14);

  // Nested sub-arches
  const gNest = new THREE.Group();
  DATA.nested.forEach(([x0, y0, x1, y1]) => {
    gNest.add(makeArch(x0, y0, x1, y1, 0xf77f00, 0.34, 20, true));
  });
  scene.add(gNest);

  // 32 cyan k=13 arcades
  const gK13 = new THREE.Group();
  DATA.k13.forEach(([x0, y0, x1, y1]) => {
    gK13.add(makeArch(x0, y0, x1, y1, 0x4cc9f0, 0.72, 22, true));
  });
  scene.add(gK13);

  // D-pencil & L1 Vesica
  const gPen = new THREE.Group();
  [-0.5, 0.5].forEach((gx) => {
    const pts = [];
    for (let k = 0; k <= 72; k++) {
      const a = (k / 72) * Math.PI * 2;
      pts.push(new THREE.Vector3(gx + Math.cos(a), Math.sin(a), 0));
    }
    gPen.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color: 0xff4dff, transparent: true, opacity: 0.85 })
    ));
  });
  DATA.d_rays.forEach(([x0, y0, x1, y1]) => {
    gPen.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(x0, y0, 0), new THREE.Vector3(x1, y1, 0)
      ]),
      new THREE.LineBasicMaterial({ color: 0x00f5d4, transparent: true, opacity: 0.90 })
    ));
  });
  scene.add(gPen);

  // Golden floor starfield
  const sArr = new Float32Array((DATA.stars.length / 2) * 3);
  for (let i = 0; i < DATA.stars.length / 2; i++) {
    sArr[i * 3] = DATA.stars[i * 2];
    sArr[i * 3 + 1] = DATA.stars[i * 2 + 1];
    sArr[i * 3 + 2] = 0;
  }
  const sGeo = new THREE.BufferGeometry();
  sGeo.setAttribute('position', new THREE.BufferAttribute(sArr, 3));
  const gStars = new THREE.Points(sGeo, new THREE.PointsMaterial({
    color: 0xffbe5c, size: 0.14, transparent: true, opacity: 0.65, sizeAttenuation: true,
  }));
  scene.add(gStars);

  // 12-Fold Twisted Polar Star Floor (150 real chiral lines)
  const gStar12 = new THREE.Group();
  const addStarFamily = (segs, color) => {
    const verts = [];
    segs.forEach(([x0, y0, x1, y1]) => verts.push(x0, y0, -0.002, x1, y1, -0.002));
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(verts, 3));
    const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.28 });
    gStar12.add(new THREE.LineSegments(geo, mat));
  };
  addStarFamily(DATA.star_gold, 0xffd166);
  addStarFamily(DATA.star_cyan, 0x4cc9f0);
  scene.add(gStar12);

  // Obsidian Mirror Reflections below z = 0
  const gRefl = new THREE.Group();
  const makeRefl = (x0, y0, x1, y1, color, opacity, segs = 28) => {
    const mx = 0.5 * (x0 + x1), my = 0.5 * (y0 + y1);
    const dx = 0.5 * (x1 - x0), dy = 0.5 * (y1 - y0);
    const r = Math.hypot(dx, dy);
    const pts = [];
    for (let k = 0; k <= segs; k++) {
      const a = Math.PI - (k / segs) * Math.PI;
      pts.push(new THREE.Vector3(
        mx + dx * Math.cos(a), my + dy * Math.cos(a), -0.80 * r * Math.sin(a)
      ));
    }
    gRefl.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity })
    ));
  };
  for (let m = 0; m < DATA.exp_x.length - 1; m++) {
    const c = m % 2 === 0 ? 0xffd166 : 0xf77f00;
    makeRefl(DATA.exp_x[m], DATA.y0, DATA.exp_x[m + 1], DATA.y0, c, 0.28, 36);
  }
  for (let m = 0; m < DATA.con_x.length - 1; m++) {
    const c = m % 2 === 0 ? 0xffd166 : 0xf77f00;
    makeRefl(DATA.con_x[m], DATA.y0, DATA.con_x[m + 1], DATA.y0, c, 0.28, 36);
  }
  DATA.k13.forEach(([x0, y0, x1, y1]) => makeRefl(x0, y0, x1, y1, 0x4cc9f0, 0.16, 18));
  scene.add(gRefl);

  // Golden Tangent Rooflines (alpha = arcsin(phi^-3) = 13.6546 deg) & Vanishing-Apex Cones
  const gRoofs = new THREE.Group();
  const gRoofsRefl = new THREE.Group();
  const gCones = new THREE.Group();
  const gConesRefl = new THREE.Group();
  const seenCones = new Set();

  const makeApexRing = (ax, ay, color, rad) => {
    const pts = [];
    for (let k = 0; k <= 32; k++) {
      const a = (k / 32) * Math.PI * 2;
      pts.push(new THREE.Vector3(ax + rad * Math.cos(a), ay + rad * Math.sin(a), 0.008));
    }
    return new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(pts),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.88 })
    );
  };

  const makeCone = (ax, ay, rad, color, zSign, opacity) => {
    const grp = new THREE.Group();
    const h = rad * DATA.tan_alpha;
    // Open inverted vertical cone anchored exactly at (ax, ay, 0)
    const geo = new THREE.ConeGeometry(rad, h, 48, 1, true);
    // Default ConeGeometry tip is +Y, base at -Y; rotate so tip is at z=0 and base at z=zSign*h
    geo.rotateX(zSign > 0 ? -Math.PI * 0.5 : Math.PI * 0.5);
    geo.translate(ax, ay, zSign * h * 0.5);
    grp.add(new THREE.Mesh(geo, new THREE.MeshBasicMaterial({
      color, transparent: true, opacity, side: THREE.DoubleSide, depthWrite: false,
    })));
    // Subtle meridian ribs + base ring
    const ribVerts = [];
    for (let k = 0; k < 12; k++) {
      const a = (k / 12) * Math.PI * 2;
      ribVerts.push(ax, ay, 0, ax + rad * Math.cos(a), ay + rad * Math.sin(a), zSign * h);
    }
    const rGeo = new THREE.BufferGeometry();
    rGeo.setAttribute('position', new THREE.Float32BufferAttribute(ribVerts, 3));
    grp.add(new THREE.LineSegments(rGeo, new THREE.LineBasicMaterial({
      color, transparent: true, opacity: Math.min(0.6, opacity * 3.4),
    })));
    const rimPts = [];
    for (let k = 0; k <= 64; k++) {
      const a = (k / 64) * Math.PI * 2;
      rimPts.push(new THREE.Vector3(
        ax + rad * Math.cos(a), ay + rad * Math.sin(a), zSign * h
      ));
    }
    grp.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints(rimPts),
      new THREE.LineBasicMaterial({ color, transparent: true, opacity: opacity * 4.2 })
    ));
    return grp;
  };

  const roofMatsK = [];
  const roofMatsS = [];
  DATA.ladders.forEach((lad) => {
    const colK = new THREE.Color(lad.color_k || lad.color);
    const colS = new THREE.Color(lad.color_scale || lad.color);
    const [ax, ay] = lad.apex;
    const [tx, ty, tz] = lad.tip;
    const is14 = lad.k === 14;
    // Exact common tangent ray P_inf -> t_{k-1}
    const rMat = new THREE.LineBasicMaterial({
      color: colK, transparent: true, opacity: is14 ? 0.98 : 0.80,
    });
    rMat.userData = { colK, colS };
    roofMatsK.push(rMat);
    gRoofs.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(ax, ay, 0),
        new THREE.Vector3(tx, ty, tz),
      ]),
      rMat
    ));
    // Mirror reflection of tangent ray under z = 0
    const rrMat = new THREE.LineBasicMaterial({
      color: colK, transparent: true, opacity: is14 ? 0.34 : 0.16,
    });
    rrMat.userData = { colK, colS };
    roofMatsS.push(rrMat);
    gRoofsRefl.add(new THREE.Line(
      new THREE.BufferGeometry().setFromPoints([
        new THREE.Vector3(ax, ay, 0),
        new THREE.Vector3(tx, ty, -0.80 * tz),
      ]),
      rrMat
    ));
    // Glowing tangency kiss beads t_m
    const bArr = new Float32Array(lad.beads.length * 3);
    lad.beads.forEach((b, i) => {
      bArr[i * 3] = b[0]; bArr[i * 3 + 1] = b[1]; bArr[i * 3 + 2] = b[2];
    });
    const bGeo = new THREE.BufferGeometry();
    bGeo.setAttribute('position', new THREE.BufferAttribute(bArr, 3));
    const bMat = new THREE.PointsMaterial({
      color: is14 ? 0xffffff : colK, size: is14 ? 0.34 : 0.20,
      transparent: true, opacity: 0.95, sizeAttenuation: true,
    });
    if (!is14) { bMat.userData = { colK, colS }; roofMatsK.push(bMat); }
    gRoofs.add(new THREE.Points(bGeo, bMat));
    // Glowing vanishing apex marker P_inf on z = 0
    gRoofs.add(makeApexRing(ax, ay, colK, is14 ? 0.28 : 0.16));

    // Shared vanishing-apex cones (twin k=14 radius 30; unique k=13 radius 14)
    const cKey = `${ax.toFixed(2)},${ay.toFixed(2)}`;
    if (!seenCones.has(cKey)) {
      seenCones.add(cKey);
      const coneR = is14 ? 30.0 : 14.0;
      const coneOp = is14 ? 0.085 : 0.032;
      gCones.add(makeCone(ax, ay, coneR, colK, 1, coneOp));
      gConesRefl.add(makeCone(ax, ay, coneR * 0.92, colK, -1, coneOp * 0.45));
    }
  });
  const makeBatchRoofs = (tierData, opacity) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute(tierData.pos, 3));
    geo.setAttribute('color', new THREE.Float32BufferAttribute(tierData.col_k, 3));
    const mat = new THREE.LineBasicMaterial({
      vertexColors: true, transparent: true, opacity, depthWrite: false,
    });
    const segs = new THREE.LineSegments(geo, mat);
    segs.userData = { colK: tierData.col_k, colS: tierData.col_s };
    return segs;
  };
  const gRoof1112 = makeBatchRoofs(DATA.roofs_1112, 0.56);
  const gRoof910 = makeBatchRoofs(DATA.roofs_910, 0.26);
  gRoof1112.visible = false;
  gRoof910.visible = false;
  gCones.visible = false;
  gConesRefl.visible = false;
  scene.add(gRoof910);
  scene.add(gRoof1112);
  scene.add(gRoofs);
  scene.add(gRoofsRefl);
  scene.add(gCones);
  scene.add(gConesRefl);

  const applyColorMode = (mode) => {
    roofMatsK.concat(roofMatsS).forEach((m) => {
      if (m.userData && m.userData.colK) {
        m.color.copy(mode === 'k' ? m.userData.colK : m.userData.colS);
      }
    });
    [gRoof1112, gRoof910].forEach((grp) => {
      const arr = mode === 'k' ? grp.userData.colK : grp.userData.colS;
      grp.geometry.setAttribute('color', new THREE.Float32BufferAttribute(arr, 3));
      grp.geometry.attributes.color.needsUpdate = true;
    });
  };
  document.querySelectorAll('input[name="colMode"]').forEach((el) => {
    el.addEventListener('change', (e) => applyColorMode(e.target.value));
  });

  // Layer toggles
  const syncDerived = () => {
    const reflOn = document.getElementById('tgRefl').checked;
    const roofsOn = document.getElementById('tgRoofs').checked;
    const conesOn = document.getElementById('tgCones').checked;
    gRoofs.visible = roofsOn;
    gRoofsRefl.visible = roofsOn && reflOn;
    gRoof1112.visible = document.getElementById('tgRoof1112').checked;
    gRoof910.visible = document.getElementById('tgRoof910').checked;
    gCones.visible = conesOn;
    gConesRefl.visible = conesOn && reflOn;
  };
  const bindToggle = (id, obj) => {
    document.getElementById(id).addEventListener('change', (e) => {
      obj.visible = e.target.checked;
      syncDerived();
    });
  };
  bindToggle('tgK14', gK14);
  bindToggle('tgNest', gNest);
  bindToggle('tgK13', gK13);
  bindToggle('tgPen', gPen);
  bindToggle('tgStar12', gStar12);
  bindToggle('tgRefl', gRefl);
  bindToggle('tgStars', gStars);
  document.getElementById('tgRoofs').addEventListener('change', syncDerived);
  document.getElementById('tgRoof1112').addEventListener('change', syncDerived);
  document.getElementById('tgRoof910').addEventListener('change', syncDerived);
  document.getElementById('tgCones').addEventListener('change', syncDerived);
  syncDerived();

  // Smooth orbit / pan / zoom controller (no external OrbitControls needed)
  const state = { target: new THREE.Vector3(0, 0.5, 1.8), radius: 38, az: 0.34, el: 0.42 };
  const presets = {
    micro: { target: new THREE.Vector3(0.55, DATA.y0, 0.04), radius: 0.72, az: -0.58, el: 0.22 },
    tunnel: { target: new THREE.Vector3(14.0, DATA.y0, 1.6), radius: 22.0, az: 0.48, el: 0.24 },
    twin: { target: new THREE.Vector3(0, DATA.y0, 1.6), radius: 44.0, az: 0.08, el: 0.36 },
    roofs: { target: new THREE.Vector3(0, DATA.y0, 2.8), radius: 34.0, az: 0.14, el: 0.22 },
    south_elev: {
      target: new THREE.Vector3(0, DATA.y0, 2.6), radius: 42.0, az: 0.0, el: 0.0, ortho: true,
    },
    east_elev: {
      target: new THREE.Vector3(0, 0, 2.6), radius: 42.0, az: Math.PI * 0.5, el: 0.0, ortho: true,
    },
    city: { target: new THREE.Vector3(0, 0.5, 1.8), radius: 39.0, az: 0.34, el: 0.42 },
  };
  const setProjMode = (mode) => {
    projMode = mode;
    activeCam = mode === 'ortho' ? orthoCam : perspCam;
    const radio = document.querySelector(`input[name="projMode"][value="${mode}"]`);
    if (radio) radio.checked = true;
    applyCam();
  };
  const applyCam = () => {
    const ce = Math.cos(state.el), se = Math.sin(state.el);
    const px = state.target.x + state.radius * ce * Math.sin(state.az);
    const py = state.target.y - state.radius * ce * Math.cos(state.az);
    const pz = state.target.z + state.radius * se;
    perspCam.position.set(px, py, pz);
    perspCam.lookAt(state.target);
    const halfH = Math.max(0.2, state.radius * Math.tan(THREE.MathUtils.degToRad(23)));
    const asp = window.innerWidth / window.innerHeight;
    orthoCam.left = -halfH * asp;
    orthoCam.right = halfH * asp;
    orthoCam.top = halfH;
    orthoCam.bottom = -halfH;
    orthoCam.position.set(px, py, pz);
    orthoCam.lookAt(state.target);
    orthoCam.updateProjectionMatrix();
  };
  document.querySelectorAll('input[name="projMode"]').forEach((el) => {
    el.addEventListener('change', (e) => setProjMode(e.target.value));
  });
  document.querySelectorAll('button[data-preset]').forEach((btn) => {
    btn.addEventListener('click', () => {
      const p = presets[btn.dataset.preset];
      state.target.copy(p.target);
      state.radius = p.radius; state.az = p.az; state.el = p.el;
      setProjMode(p.ortho ? 'ortho' : 'persp');
    });
  });

  let drag = null;
  renderer.domElement.addEventListener('contextmenu', (e) => e.preventDefault());
  renderer.domElement.addEventListener('pointerdown', (e) => {
    drag = { x: e.clientX, y: e.clientY, pan: e.button === 2 || e.shiftKey };
  });
  window.addEventListener('pointerup', () => { drag = null; });
  window.addEventListener('pointermove', (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
    drag.x = e.clientX; drag.y = e.clientY;
    if (drag.pan) {
      const sp = state.radius * 0.0018;
      const fwd = activeCam.getWorldDirection(new THREE.Vector3());
      const right = new THREE.Vector3().crossVectors(fwd, activeCam.up).normalize();
      state.target.addScaledVector(right, -dx * sp);
      state.target.addScaledVector(activeCam.up, dy * sp);
    } else {
      state.az -= dx * 0.006;
      state.el = Math.max(0.0, Math.min(1.52, state.el + dy * 0.006));
    }
    applyCam();
  });
  renderer.domElement.addEventListener('wheel', (e) => {
    e.preventDefault();
    state.radius = Math.max(0.05, Math.min(120, state.radius * Math.exp(e.deltaY * 0.0012)));
    applyCam();
  }, { passive: false });
  window.addEventListener('resize', () => {
    perspCam.aspect = window.innerWidth / window.innerHeight;
    perspCam.updateProjectionMatrix();
    applyCam();
    renderer.setSize(window.innerWidth, window.innerHeight);
  });

  // Deterministic Studio Mode 2 hook
  window.__studioStep = (t) => {
    state.az = 0.25 + t * 0.14;
    applyCam();
    renderer.render(scene, activeCam);
  };

  let autoOrbit = false;
  const btnOrbit = document.getElementById('btnOrbit');
  btnOrbit.addEventListener('click', () => {
    autoOrbit = !autoOrbit;
    btnOrbit.textContent = autoOrbit ? '⏸ Pause Auto-Orbit' : '▶ Auto-Orbit Tour';
  });

  applyCam();
  const loop = () => {
    requestAnimationFrame(loop);
    if (autoOrbit && !drag) {
      state.az += 0.0028;
      applyCam();
    }
    renderer.render(scene, activeCam);
  };
  loop();
})();
</script>
</body>
</html>
"""


def main() -> None:
    """Export standalone zero-CORS interactive Three.js cathedral HTML."""
    data = _collect_data()
    out_html = _REPO / "videos" / "level3_galaxy" / "cathedral_3d.html"
    payload = json.dumps(data, separators=(",", ":"))
    out_html.write_text(_HTML_TEMPLATE.replace("__JSON_DATA__", payload), encoding="utf-8")
    print(f"Exported {out_html} ({out_html.stat().st_size / 1024:.1f} KB)")
    print(
        f"  exp={len(data['exp_x'])} pts | con={len(data['con_x'])} pts | "  # type: ignore[arg-type]
        f"nested={len(data['nested'])} | k13_segs={len(data['k13'])} | "  # type: ignore[arg-type]
        f"ladders={len(data['ladders'])} | "  # type: ignore[arg-type]
        f"r1112={len(data['roofs_1112']['pos']) // 6} | "  # type: ignore[index]
        f"r910={len(data['roofs_910']['pos']) // 6} | "  # type: ignore[index]
        f"stars={len(data['stars']) // 2}"  # type: ignore[arg-type]
    )


if __name__ == "__main__":
    main()
