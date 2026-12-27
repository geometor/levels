# GEOMETOR • `levels`

Exhaustive compass-and-straightedge level constructions and emergent golden sections.

---

## 1. Repository Identity & Archetype

- **Organization**: `geometor` (`GEOMETOR`)
- **Package**: `geometor.levels` (`src/geometor/levels/`)
- **Archetype**: `code`

---

## 2. Architectural & Editorial Mandates

1. **Python 3.13 & Exact Symbolic Standards**:
   - Every Python module begins with a module docstring followed immediately by `from __future__ import annotations`, built-in generic types (`list`, `dict`, `tuple`, `X | Y`), Google-style docstrings, and an explicit `__all__`.
   - Zero `float` or `sympy.Float` approximations in symbolic geometry constructions.
2. **Clean Module & Documentation Separation (`code`)**:
   - Keep core implementation in `src/geometor/levels/`, automated tests in `tests/`, runnable examples in `demos/`, and Sphinx Foundation documentation in `docsrc/`.

---

## 3. Verification Commands (Offline Sandbox Safe)

```bash
uv run --no-sync pytest
ruff check src tests demos
publish build
```

---

## 4. Remote Level 3 Execution & Storage Protocol

- **100% Completed Exact Archive:** [`runs/runpod_l3_waves/`](runs/runpod_l3_waves/summary_expanded.json) holds **all `4,449 / 4,449` exact `D2` orbits** (`17,562 / 17,562` lines, **`46,534,968`** exact SymPy-certified golden sections, **`18,642,613,567,863,732`** chains, **`max_chain = 140`** on `orbit 1143`, **`0`** false positives, `148 MB` Tier B `.npz` archive in `sections/`).
- **Progressive Golden Range Atlas:** [`runs/runpod_l3_waves/progressive_ranges_summary.json`](runs/runpod_l3_waves/progressive_ranges_summary.json) records **`5,647,366`** `D2`-expanded monotonic ranges (`1,548,045` orbit-level, **`0`** branch vertices), peaking at **`k = 14` segments (`15` points, Lucas span `L₇ = 29`)** on `orbit 3265 / line 12288` (`y = ±√3 / (2φ)`). Regenerate anytime via `levels ranges-l3 runs/runpod_l3_waves/sections --output runs/runpod_l3_waves/progressive_ranges_summary.json`.
- **Runpod Off-Site Backup:** Global Volume `cmy2ywfnf000007l87sp02juc` (`geometor-l3-archive`, ~`110 MB` within free `100 GB` tier) retained intact; active spend verified at `\$0.00/hr` (`runpodctl pod list == []`).
- **Mandatory Persistent Storage Setup (Do Not Use Ephemeral Container Disk):**
  1. Reuse or create one **Runpod Global Volume** (`POST /v2/global-volumes`, first 100 GB free, DC-agnostic) and attach it on every CPU pod via:
     ```json
     "mounts": { "global": [{ "volumeId": "<global-volume-id>", "path": "/workspace-global" }] }
     ```
     *(Do not pass a pod persistent `volumeInGb` alongside `mounts.global` — Runpod rejects that with `400`.)*
  2. Write each shard to its **own directory prefix** (global volumes are object-backed with last-write-wins on shared files):
     - `--output-dir /workspace-global/levels_l3/shard_<k>`
     - Never let two pods append to the same `orbit_results.jsonl`.
  3. Pass explicit `--workers <rented_vcpus>` (or rely on fixed `detect_cgroup_cpus()`, which now respects `os.sched_getaffinity(0)`).
  4. Keep `stopAt` set as a billing cap AND have each shard call `DELETE /v2/pods/$RUNPOD_POD_ID` (or `runpodctl pod remove`) immediately after `SHARD_DONE` so finished pods never idle-bill while the local machine sleeps.
  5. After all shards finish, pull `/workspace-global/levels_l3/shard_*` locally, merge unique `orbit_id`s into `runs/runpod_l3_waves/`, run `levels expand-d2`, verify `4,449 / 4,449` orbits and `0` false positives, and confirm `runpodctl pod list` is `[]` and `currentSpendPerHr == 0`.
