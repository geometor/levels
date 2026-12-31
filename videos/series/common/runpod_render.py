"""Reusable Runpod REST v2 CPU render farm harness for GEOMETOR Levels series.

Follows Runpod REST v2 (``https://api.runpod.io/v2``), Direct-TCP SSH + ``rsync``,
Global Volume staging (``/workspace-global/levels_series/_shared/payload_v1.tar.zst``),
isolated per-episode outputs (``/workspace-global/levels_series/<ep_slug>/``),
hardware ``stopAt`` circuit breakers, and strict state-file attribution so ``down``
only ever deletes pods created by this harness.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
import types
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

SERIES_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = SERIES_DIR.parents[1]
ORG_ROOT = REPO_ROOT.parent
PROJECTS_ROOT = ORG_ROOT.parent
DEFAULT_STATE_FILE = Path(
    "/home/phi/.gemini/antigravity/brain/0b288e09-f7f7-42c6-b367-21ef2031b3d6"
    "/scratch/runpod_cpu_fleet.json"
)
DEFAULT_VOLUME_NAME = "geometor-l3-archive"
DEFAULT_IMAGE = "runpod/base:1.0.2-ubuntu2204"
REMOTE_GV_ROOT = "/workspace-global/levels_series"
REMOTE_PAYLOAD = f"{REMOTE_GV_ROOT}/_shared/core_v1.tar.zst"
REMOTE_WORK = "/root/work"
REMOTE_VENV = "/root/venv"
RUNPODCTL = "/home/phi/.local/bin/runpodctl"
API_BASE = "https://api.runpod.io"


def _api_key() -> str:
    key = os.environ.get("RUNPOD_API_KEY", "").strip()
    if not key:
        raise RuntimeError("RUNPOD_API_KEY is not set in the environment.")
    return key


def _api(
    method: str,
    path: str,
    body: dict[str, Any] | None = None,
    *,
    timeout: int = 30,
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {
        "Authorization": f"Bearer {_api_key()}",
        "User-Agent": "geometor-levels-render/1.0",
    }
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(f"{API_BASE}{path}", data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return json.loads(raw) if raw.strip() else {}
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Runpod {method} {path} -> HTTP {exc.code}: {err_body}") from exc


def _runpodctl_json(args: list[str]) -> dict[str, Any]:
    res = subprocess.run([RUNPODCTL, *args], text=True, capture_output=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(
            f"runpodctl {' '.join(args)} failed (rc={res.returncode}): "
            f"{res.stderr.strip() or res.stdout.strip()}"
        )
    return json.loads(res.stdout) if res.stdout.strip() else {}


def _discover_ssh_key() -> Path:
    for cand in (
        Path.home() / ".ssh" / "id_ed25519_runpod",
        Path.home() / ".runpod" / "ssh" / "RunPod-Key-Go",
        Path.home() / ".ssh" / "id_ed25519",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("No Runpod SSH private key found in ~/.ssh or ~/.runpod/ssh.")


def _load_state(path: Path) -> dict[str, Any]:
    if path.is_file():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"volume_id": "", "volume_name": "", "pods": {}}


def _save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def _ssh_cmd(host: str, port: int, key: Path, remote_cmd: str) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "StrictHostKeyChecking=accept-new",
        "-o",
        "UserKnownHostsFile=/dev/null",
        "-o",
        "LogLevel=ERROR",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "ServerAliveInterval=30",
        "-i",
        str(key),
        "-p",
        str(port),
        f"root@{host}",
        remote_cmd,
    ]


def _ssh_exec(host: str, port: int, key: Path, cmd: str, *, check: bool = True) -> str:
    res = subprocess.run(
        _ssh_cmd(host, port, key, cmd), text=True, capture_output=True, check=False
    )
    if check and res.returncode != 0:
        raise RuntimeError(
            f"SSH failed (rc={res.returncode}): {res.stderr[-800:]}\n{res.stdout[-800:]}"
        )
    return res.stdout


def _rsync_transport(port: int, key: Path) -> str:
    return (
        f"ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new "
        f"-o UserKnownHostsFile=/dev/null -o LogLevel=ERROR "
        f"-i {shlex.quote(str(key))} -p {port}"
    )


def _candidate_cpu_flavors(
    cpus: list[dict[str, Any]],
    target_vcpus: int,
    preferred_ids: tuple[str, ...] = ("cpu5c", "cpu3c", "cpu5g", "cpu3g", "cpu5m", "cpu3m"),
) -> list[tuple[str, int, float, list[str]]]:
    by_id = {str(c["id"]): c for c in cpus}
    vc_plan = [target_vcpus]
    if target_vcpus > 16:
        vc_plan.append(16)
    cands: list[tuple[str, int, float, list[str]]] = []
    for vc in vc_plan:
        for fid in preferred_ids:
            c = by_id.get(fid)
            if not c:
                continue
            vmin = int(c["vcpu"]["min"])
            vmax = int(c["vcpu"]["max"])
            if not (vmin <= vc <= vmax):
                continue
            dcs = [
                str(d["id"])
                for d in c.get("dataCenters", [])
                if str(d.get("availability", "")) in ("HIGH", "MEDIUM")
            ]
            if dcs:
                dc_prio = (
                    "US-WA-1",
                    "US-CA-2",
                    "US-KS-2",
                    "US-MO-1",
                    "US-NE-1",
                    "US-GA-2",
                    "US-MD-1",
                    "US-NC-2",
                )
                prio_idx = {name: i for i, name in enumerate(dc_prio)}
                dcs.sort(key=lambda d: (prio_idx.get(d, 99), d))
                rate = float(c["price"]["securePerVcpu"]) * vc
                cands.append((fid, vc, rate, dcs))
    if not cands:
        raise RuntimeError(
            f"No high/medium-availability CPU pod stock for {target_vcpus} or 16 vCPUs."
        )
    return cands


def _extract_ssh_direct(pod: dict[str, Any]) -> tuple[str, int] | None:
    ssh = pod.get("ssh") or {}
    direct = ssh.get("direct")
    if isinstance(direct, dict):
        host = direct.get("host") or direct.get("ip")
        port = direct.get("port")
        if host and port:
            return str(host), int(port)
    # Fallback via runpodctl ssh info
    try:
        info = _runpodctl_json(["ssh", "info", str(pod["id"])])
        host = info.get("ip")
        port = info.get("port")
        if host and port:
            return str(host), int(port)
    except RuntimeError:
        pass
    return None


def _ensure_volume(preferred_name: str, explicit_id: str, state_file: Path) -> tuple[str, str]:
    vols = _api("GET", "/v2/global-volumes").get("globalVolumes", [])
    chosen: dict[str, Any] | None = None
    if explicit_id:
        for v in vols:
            if v["id"] == explicit_id:
                chosen = v
                break
        if chosen is None:
            raise RuntimeError(f"Global volume {explicit_id!r} not found.")
    else:
        for v in vols:
            if v["name"] == preferred_name:
                chosen = v
                break
    if chosen is None:
        print(
            "Creating Global Volume (first 100 GB stored data free, "
            "$0.09/GB/mo above 100 GB + small per-request fees)..."
        )
        chosen = _api("POST", "/v2/global-volumes", {"name": preferred_name})
    vid = str(chosen["id"])
    vname = str(chosen["name"])
    # Read back to verify
    readback = _api("GET", f"/v2/global-volumes/{vid}")
    state = _load_state(state_file)
    state["volume_id"] = str(readback["id"])
    state["volume_name"] = str(readback["name"])
    _save_state(state_file, state)
    return vid, vname


def _build_shared_tar_zst(out_path: Path, *, include_heavy: bool = False) -> None:
    """Create lean compressed shared render payload (~10 MB) for Global Volume staging."""
    tar_path = out_path.with_suffix("")
    include_items: list[tuple[Path, str]] = [
        (ORG_ROOT / "model" / "src", "geometor/model/src"),
        (ORG_ROOT / "divine" / "src", "geometor/divine/src"),
        (REPO_ROOT / "src", "geometor/levels/src"),
        (
            REPO_ROOT / "demos" / "export_l3_discoveries_svgs.py",
            "geometor/levels/demos/export_l3_discoveries_svgs.py",
        ),
        (REPO_ROOT / "runs" / "l3_structures.json", "geometor/levels/runs/l3_structures.json"),
        (
            REPO_ROOT / "runs" / "l3_structures_sigs.npz",
            "geometor/levels/runs/l3_structures_sigs.npz",
        ),
        (
            SERIES_DIR / "common" / "cache_l3_oort_cloud.npz",
            "geometor/levels/videos/series/common/cache_l3_oort_cloud.npz",
        ),
        (
            SERIES_DIR / "common" / "cache_l3_strata_masks.npz",
            "geometor/levels/videos/series/common/cache_l3_strata_masks.npz",
        ),
        (
            SERIES_DIR / "common" / ".mathjax_cache",
            "geometor/levels/videos/series/common/.mathjax_cache",
        ),
    ]
    if include_heavy:
        include_items.extend(
            [
                (
                    REPO_ROOT / "docsrc" / "_static" / "l3_wonders",
                    "geometor/levels/docsrc/_static/l3_wonders",
                ),
                (
                    REPO_ROOT / "docsrc" / "_static" / "l3_fabric",
                    "geometor/levels/docsrc/_static/l3_fabric",
                ),
                (
                    SERIES_DIR / "common" / "raster_cache",
                    "geometor/levels/videos/series/common/raster_cache",
                ),
                (
                    PROJECTS_ROOT / "photon-platform" / "publish" / "tools" / "mathjax",
                    "geometor/levels/videos/series/common/_mathjax_tool",
                ),
            ]
        )

    def _filter(ti: tarfile.TarInfo) -> tarfile.TarInfo | None:
        if any(seg in ("__pycache__", ".c_cache", ".git") for seg in Path(ti.name).parts):
            return None
        if ti.name.endswith(".pyc"):
            return None
        return ti

    with tarfile.open(tar_path, "w") as tf:
        for src, arc in include_items:
            if not src.exists():
                raise FileNotFoundError(f"Missing staging item: {src}")
            tf.add(src, arcname=arc, filter=_filter)

    res = subprocess.run(
        ["zstd", "-T0", "-9", "-f", str(tar_path), "-o", str(out_path)],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"zstd compression failed: {res.stderr}")
    tar_path.unlink(missing_ok=True)


def _bootstrap_pod(
    host: str,
    port: int,
    key: Path,
    *,
    force_stage: bool = False,
) -> None:
    print(f"Bootstrapping {host}:{port} ...")
    setup_sh = f"""
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive
apt-get update -qq
apt-get install -y -qq --no-install-recommends \\
  ca-certificates curl gcc libc6-dev ffmpeg rsync zstd \\
  fonts-dejavu-core fonts-liberation nodejs inkscape >/dev/null
if [ ! -x "$HOME/.local/bin/uv" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh >/dev/null 2>&1
fi
export PATH="$HOME/.local/bin:$PATH"
if [ ! -x "{REMOTE_VENV}/bin/python" ]; then
  uv venv "{REMOTE_VENV}" --python 3.13 >/dev/null
  uv pip install --python "{REMOTE_VENV}/bin/python" numpy pillow sympy mpmath rich >/dev/null
fi
mkdir -p "{REMOTE_GV_ROOT}/_shared" "{REMOTE_WORK}"
echo "NPROC=$(nproc) PY=$({REMOTE_VENV}/bin/python --version)"
test -f "{REMOTE_PAYLOAD}" && echo "PAYLOAD=PRESENT" || echo "PAYLOAD=MISSING"
df -h / /workspace-global | tail -n 2
"""
    out = _ssh_exec(host, port, key, setup_sh)
    print(out.strip())

    if force_stage or "PAYLOAD=MISSING" in out:
        print("Building & staging lean core_v1.tar.zst onto Global Volume (one-time)...")
        with tempfile.TemporaryDirectory(prefix="levels_gv_") as td:
            local_zst = Path(td) / "core_v1.tar.zst"
            t0 = time.perf_counter()
            _build_shared_tar_zst(local_zst)
            mb = local_zst.stat().st_size / (1024 * 1024)
            print(f"  Packed core_v1.tar.zst ({mb:.2f} MB) in {time.perf_counter() - t0:.1f}s")
            # Upload to local container disk via scp, then cp to Global Volume
            t1 = time.perf_counter()
            res = subprocess.run(
                [
                    "scp",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "StrictHostKeyChecking=accept-new",
                    "-o",
                    "UserKnownHostsFile=/dev/null",
                    "-o",
                    "LogLevel=ERROR",
                    "-i",
                    str(key),
                    "-P",
                    str(port),
                    str(local_zst),
                    f"root@{host}:/tmp/core_v1.tar.zst",
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(f"Payload scp failed: {res.stderr[-800:]}")
            _ssh_exec(
                host,
                port,
                key,
                f"mkdir -p {REMOTE_GV_ROOT}/_shared && "
                f"cp /tmp/core_v1.tar.zst {REMOTE_PAYLOAD} && "
                f"rm -f /tmp/core_v1.tar.zst && "
                f"ls -lh {REMOTE_PAYLOAD}",
            )
            print(f"  Staged {REMOTE_PAYLOAD} in {time.perf_counter() - t1:.1f}s")

    hydrate_sh = f"""
set -euo pipefail
if [ ! -f "{REMOTE_WORK}/geometor/levels/runs/l3_structures_sigs.npz" ]; then
  mkdir -p "{REMOTE_WORK}"
  zstd -dc "{REMOTE_PAYLOAD}" | tar -xf - -C "{REMOTE_WORK}"
fi
mkdir -p "{REMOTE_WORK}/geometor/levels/runs/runpod_l3_waves/sections"
mkdir -p "{REMOTE_WORK}/geometor/levels/docsrc/_static/l3_fabric"
mkdir -p "{REMOTE_WORK}/geometor/levels/videos/series/common"
# Zero-upload Global Volume symlinks for L3 orbit sections, JSONs, and shared NPZ caches
for sdir in /workspace-global/geometor_l3_xmas/sections \\
            /workspace-global/geometor_l3_xmas/shard_*/sections; do
  if [ -d "$sdir" ]; then
    for f in "$sdir"/orbit_*.npz; do
      [ -e "$f" ] || continue
      ln -sfn "$f" "{REMOTE_WORK}/geometor/levels/runs/runpod_l3_waves/sections/$(basename "$f")"
    done
  fi
done
if [ -d "{REMOTE_GV_ROOT}/_shared/runpod_l3_waves_json" ]; then
  for f in "{REMOTE_GV_ROOT}/_shared/runpod_l3_waves_json"/*.json; do
    [ -e "$f" ] || continue
    ln -sfn "$f" "{REMOTE_WORK}/geometor/levels/runs/runpod_l3_waves/$(basename "$f")"
  done
fi
if [ -f "{REMOTE_GV_ROOT}/_shared/all_tangent_rays.npz" ]; then
  ln -sfn "{REMOTE_GV_ROOT}/_shared/all_tangent_rays.npz" \\
    "{REMOTE_WORK}/geometor/levels/runs/runpod_l3_waves/all_tangent_rays.npz"
fi
if [ -d "{REMOTE_GV_ROOT}/_shared/l3_fabric_json" ]; then
  for f in "{REMOTE_GV_ROOT}/_shared/l3_fabric_json"/*.json; do
    [ -e "$f" ] || continue
    ln -sfn "$f" "{REMOTE_WORK}/geometor/levels/docsrc/_static/l3_fabric/$(basename "$f")"
  done
fi
for cnpz in cache_golden_points.npz cache_polar_dual.npz \\
            cache_l3_strata_masks.npz cache_l3_oort_cloud.npz \\
            cache_point_cloud_2560x1440.npz cache_point_cloud_1280x720.npz; do
  if [ -f "{REMOTE_GV_ROOT}/_shared/$cnpz" ]; then
    ln -sfn "{REMOTE_GV_ROOT}/_shared/$cnpz" \\
      "{REMOTE_WORK}/geometor/levels/videos/series/common/$cnpz"
  fi
done
SITE="$({REMOTE_VENV}/bin/python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
cat > "$SITE/geometor_levels_remote.pth" << 'EOF'
{REMOTE_WORK}/geometor/model/src
{REMOTE_WORK}/geometor/divine/src
{REMOTE_WORK}/geometor/levels/src
EOF
{REMOTE_VENV}/bin/python - << 'EOF'
import os
from pathlib import Path
from geometor.model import intersect_2d
from geometor.levels.field_render import _compile_render_kernel
k = _compile_render_kernel()
assert k is not None, "C99 kernel failed to compile"
sec_dir = Path("{REMOTE_WORK}/geometor/levels/runs/runpod_l3_waves/sections")
n_sec = len(list(sec_dir.glob("orbit_*.npz")))
print("HYDRATE_OK", "aff=" + str(len(os.sched_getaffinity(0))), "orbits=" + str(n_sec))
EOF
"""
    print(_ssh_exec(host, port, key, hydrate_sh).strip())


def _pick_pod(state: dict[str, Any], pod_id: str) -> dict[str, Any]:
    pods = state.get("pods", {})
    if pod_id:
        if pod_id not in pods:
            raise RuntimeError(f"Pod {pod_id!r} not in state file.")
        return pods[pod_id]
    if not pods:
        raise RuntimeError("No active pods tracked in state file. Run `up` first.")
    # Prefer most recently created running pod
    for entry in reversed(list(pods.values())):
        return entry
    raise RuntimeError("No pods available.")


def cmd_status(args: argparse.Namespace) -> None:
    """Print Runpod balance, Global Volumes, pods, and CPU catalog stock."""
    user = _runpodctl_json(["user"])
    gvs = _api("GET", "/v2/global-volumes").get("globalVolumes", [])
    pods = _api("GET", "/v2/pods").get("pods", [])
    cpus = _api("GET", "/v2/catalog/cpus?include=AVAILABILITY&product=POD").get("cpus", [])
    print(
        f"Balance: ${float(user.get('clientBalance', 0)):.2f}  |  "
        f"Spend/hr: ${float(user.get('currentSpendPerHr', 0)):.2f}"
    )
    print(f"Global Volumes ({len(gvs)}):")
    for v in gvs:
        print(f"  - {v['id']}  {v['name']}")
    print(f"Pods ({len(pods)}):")
    for p in pods:
        print(
            f"  - {p['id']}  {p.get('name')}  status={p.get('status')}  "
            f"cpu={p.get('cpu')}  stopAt={p.get('stopAt')}"
        )
    print("CPU Flavors (HIGH/MEDIUM availability):")
    for c in cpus:
        dcs = [d["id"] for d in c.get("dataCenters", []) if d["availability"] in ("HIGH", "MEDIUM")]
        print(
            f"  - {c['id']:6s} {c['group']:4s} vcpu={c['vcpu']['min']}-{c['vcpu']['max']:2d} "
            f"ram/v={c['ramGbPerVcpu']}GB $/v=${c['price']['securePerVcpu']:.3f} "
            f"32v=${float(c['price']['securePerVcpu']) * 32:.2f}/hr  DCs={','.join(dcs[:6])}"
        )


def cmd_ensure_volume(args: argparse.Namespace) -> None:
    """Reuse or create the shared Runpod Global Volume."""
    vid, vname = _ensure_volume(args.name, args.volume_id, args.state_file)
    print(f"GLOBAL_VOLUME_READY id={vid} name={vname}")


def cmd_up(args: argparse.Namespace) -> None:
    """Provision one high-vCPU Runpod CPU pod with Global Volume + stopAt, and bootstrap it."""
    key = _discover_ssh_key()
    vid, vname = _ensure_volume(args.volume_name, args.volume_id, args.state_file)
    cpus = _api("GET", "/v2/catalog/cpus?include=AVAILABILITY&product=POD").get("cpus", [])
    cands = _candidate_cpu_flavors(cpus, args.vcpus)
    stop_at = (datetime.now(UTC) + timedelta(hours=args.ttl_hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    pod: dict[str, Any] | None = None
    flavor_id = ""
    vcpus = 0
    rate_hr = 0.0
    for fid, vc, r_hr, dcs in cands:
        suf = f"-{args.name_suffix}" if args.name_suffix else ""
        print(
            f"Trying CPU pod: flavor={fid} vcpus={vc} "
            f"rate=${r_hr:.2f}/hr DCs={dcs} vol={vid} ({vname}) stopAt={stop_at}"
        )
        body: dict[str, Any] = {
            "name": f"levels-render-{fid}-{vc}{suf}",
            "image": args.image,
            "cpu": {"id": fid, "vcpuCount": vc},
            "disk": args.disk,
            "ports": ["22/tcp"],
            "startSsh": True,
            "dataCenterIds": dcs,
            "mounts": {"global": [{"volumeId": vid, "path": "/workspace-global"}]},
            "stopAt": stop_at,
        }
        try:
            pod = _api("POST", "/v2/pods", body)
            flavor_id, vcpus, rate_hr = fid, vc, r_hr
            break
        except RuntimeError as exc:
            msg = str(exc)
            if "HTTP 400" in msg and "no longer any instances" in msg.lower():
                print(f"  Out of stock for {fid}-{vc}; trying next candidate ...")
                continue
            raise
    if pod is None:
        raise RuntimeError("All candidate 32/16-vCPU CPU pod flavors returned out of stock.")
    pod_id = str(pod["id"])
    print(f"Created pod {pod_id}; waiting for RUNNING + Direct-TCP SSH ...")

    host: str | None = None
    port: int | None = None
    live_pod = pod
    deadline = time.time() + 420
    while time.time() < deadline:
        live_pod = _api("GET", f"/v2/pods/{pod_id}")
        st = str(live_pod.get("status", ""))
        ssh_ep = _extract_ssh_direct(live_pod)
        if st == "RUNNING" and ssh_ep is not None:
            cand_h, cand_p = ssh_ep
            try:
                probe = _ssh_exec(cand_h, cand_p, key, "echo SSH_READY $(nproc)", check=False)
                if "SSH_READY" in probe:
                    host, port = cand_h, cand_p
                    print(f"  {probe.strip()} @ {host}:{port}")
                    break
            except (OSError, subprocess.SubprocessError):
                pass
        time.sleep(5)

    if host is None or port is None:
        raise RuntimeError(f"Pod {pod_id} did not expose reachable SSH within 420s.")

    state = _load_state(args.state_file)
    state.setdefault("pods", {})[pod_id] = {
        "id": pod_id,
        "name": live_pod.get("name"),
        "flavor": flavor_id,
        "vcpus": vcpus,
        "rate_hr": rate_hr,
        "image": args.image,
        "data_center": live_pod.get("dataCenterId"),
        "host": host,
        "port": port,
        "key": str(key),
        "volume_id": vid,
        "volume_name": vname,
        "stop_at": live_pod.get("stopAt") or stop_at,
        "created_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    _save_state(args.state_file, state)

    _bootstrap_pod(host, port, key, force_stage=args.force_stage)
    print(f"POD_READY id={pod_id} ssh='ssh -i {key} -p {port} root@{host}' rate=${rate_hr:.2f}/hr")


def cmd_bootstrap(args: argparse.Namespace) -> None:
    """Re-bootstrap and optionally re-stage the Global Volume payload on a tracked pod."""
    state = _load_state(args.state_file)
    entry = _pick_pod(state, args.pod_id)
    _bootstrap_pod(
        str(entry["host"]),
        int(entry["port"]),
        Path(str(entry["key"])),
        force_stage=args.force_stage,
    )


def cmd_render(args: argparse.Namespace) -> None:
    """Sync latest episode/common scripts, render remotely on all vCPUs, and pull outputs."""
    state = _load_state(args.state_file)
    entry = _pick_pod(state, args.pod_id)
    pod_id = str(entry["id"])
    host, port, key = str(entry["host"]), int(entry["port"]), Path(str(entry["key"]))
    rsh = _rsync_transport(port, key)
    ep_local = SERIES_DIR / args.ep
    ep_remote = f"{REMOTE_WORK}/geometor/levels/videos/series/{args.ep}"
    common_remote = f"{REMOTE_WORK}/geometor/levels/videos/series/common"

    if not ep_local.is_dir():
        raise FileNotFoundError(f"Episode folder not found: {ep_local}")

    # Fast incremental sync of common *.py + episode inputs (never upload raw *.wav)
    t0 = time.perf_counter()
    if args.sync_audio:
        wav_path = ep_local / f"{args.ep}.wav"
        m4a_path = ep_local / f"{args.ep}.m4a"
        if wav_path.is_file() and (
            not m4a_path.is_file() or m4a_path.stat().st_mtime < wav_path.stat().st_mtime
        ):
            enc_res = subprocess.run(
                [
                    "ffmpeg",
                    "-y",
                    "-loglevel",
                    "error",
                    "-i",
                    str(wav_path),
                    "-c:a",
                    "aac",
                    "-ar",
                    "48000",
                    "-ac",
                    "2",
                    "-b:a",
                    "192k",
                    "-movflags",
                    "+faststart",
                    str(m4a_path),
                ],
                text=True,
                capture_output=True,
                check=False,
            )
            if enc_res.returncode != 0:
                raise RuntimeError(f"Local .m4a encode failed: {enc_res.stderr[-600:]}")
            m4a_mb = m4a_path.stat().st_size / (1024 * 1024)
            print(f"Encoded {m4a_path.name} ({m4a_mb:.2f} MB) from {wav_path.name}")
    for src, dst, excludes in (
        (
            SERIES_DIR / "common",
            common_remote,
            [
                "--include=*.py",
                "--include=*.c",
                "--include=.mathjax_cache/",
                "--include=.mathjax_cache/*.png",
                "--exclude=*",
            ],
        ),
        (
            ep_local,
            ep_remote,
            [
                "--exclude=__pycache__",
                "--exclude=pilot_v2",
                "--exclude=*.mp4",
                "--exclude=*.tmp.mp4",
                "--exclude=*.png",
                "--exclude=*.jpg",
                "--exclude=*.wav",
                *([] if args.sync_audio else ["--exclude=*.m4a"]),
                "--exclude=segments/*.mp4",
                "--exclude=segments/*.png",
                "--exclude=storyboard/*.png",
            ],
        ),
    ):
        _ssh_exec(host, port, key, f"mkdir -p {shlex.quote(dst)}")
        cmd = [
            "rsync",
            "-rz",
            "-e",
            rsh,
            "--no-perms",
            "--no-owner",
            "--no-group",
            *excludes,
            f"{src}/",
            f"root@{host}:{dst}/",
        ]
        res = subprocess.run(cmd, text=True, capture_output=True, check=False)
        if res.returncode != 0:
            raise RuntimeError(f"rsync {src} failed: {res.stderr[-800:]}")
    print(f"Synced scripts & inputs in {time.perf_counter() - t0:.1f}s")

    # Optional pre-hydration from Global Volume (e.g. pulling shard segments before mux)
    gv_ep_dir = f"{REMOTE_GV_ROOT}/{args.ep}"
    for rel in args.pull_from_gv:
        src_gv = shlex.quote(f"{gv_ep_dir}/{rel}")
        dst_loc = shlex.quote(f"{ep_remote}/{rel}")
        _ssh_exec(
            host,
            port,
            key,
            f"mkdir -p {shlex.quote(str(Path(f'{ep_remote}/{rel}').parent))} && "
            f"cp -r {src_gv} {dst_loc}",
        )
        print(f"  Pre-pulled from Global Volume: {rel}")

    # Execute remote render command
    t1 = time.perf_counter()
    mj_cjs = shlex.quote(f"{common_remote}/_mathjax_tool/render_math_svg.cjs")
    run_sh = (
        f"set -euo pipefail; "
        f"cd {shlex.quote(ep_remote)}; "
        f"export MATHJAX_WORKER_SCRIPT={mj_cjs}; "
        f"{REMOTE_VENV}/bin/python {args.script}; "
        f"mkdir -p {shlex.quote(gv_ep_dir)}"
    )
    print(f"Running remotely on {pod_id}: {args.script}")
    res = subprocess.run(_ssh_cmd(host, port, key, run_sh), text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Remote render exited rc={res.returncode}")
    print(f"Remote render finished in {time.perf_counter() - t1:.1f}s")

    # Mirror extra relative paths onto Global Volume without downloading locally
    for rel in args.mirror:
        rem_item = f"{ep_remote}/{rel}"
        gv_dst = f"{gv_ep_dir}/{rel}"
        rem_q = shlex.quote(rem_item)
        gv_q = shlex.quote(gv_dst)
        _ssh_exec(
            host,
            port,
            key,
            f"mkdir -p {shlex.quote(str(Path(gv_dst).parent))} && "
            f"if [ -e {rem_q} ]; then cp -r {rem_q} {gv_q}; fi",
        )
        print(f"  Mirrored to GV: {rel}")

    # Pull requested relative paths back & mirror onto Global Volume prefix (parallel)
    t2 = time.perf_counter()

    def _mirror_and_pull(rel: str) -> str:
        rem_item = f"{ep_remote}/{rel}"
        loc_item = ep_local / rel
        loc_item.parent.mkdir(parents=True, exist_ok=True)
        gv_dst = f"{gv_ep_dir}/{rel}"
        rem_q = shlex.quote(rem_item)
        gv_q = shlex.quote(gv_dst)
        _ssh_exec(
            host,
            port,
            key,
            f"mkdir -p {shlex.quote(str(Path(gv_dst).parent))} && "
            f"if [ -e {rem_q} ]; then cp -r {rem_q} {gv_q}; fi",
        )
        probe_sh = f"test -d {rem_q} && echo DIR || test -f {rem_q} && echo FILE || echo MISS"
        is_dir_check = _ssh_exec(host, port, key, probe_sh).strip()
        if is_dir_check == "MISS":
            return f"  WARN missing remote pull path: {rel}"
        src_spec = (
            f"root@{host}:{rem_item}/" if is_dir_check == "DIR" else f"root@{host}:{rem_item}"
        )
        dst_spec = f"{loc_item}/" if is_dir_check == "DIR" else str(loc_item)
        if is_dir_check == "DIR":
            loc_item.mkdir(parents=True, exist_ok=True)
        p_res = subprocess.run(
            [
                "rsync",
                "-rz",
                "-e",
                rsh,
                "--no-perms",
                "--no-owner",
                "--no-group",
                src_spec,
                dst_spec,
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if p_res.returncode != 0:
            raise RuntimeError(f"Pull rsync failed for {rel}: {p_res.stderr[-800:]}")
        return f"  Pulled {rel}"

    if args.pull:
        with ThreadPoolExecutor(max_workers=min(6, len(args.pull))) as ex:
            futs = [ex.submit(_mirror_and_pull, rel) for rel in args.pull]
            for fut in as_completed(futs):
                print(fut.result())

    # Remote lightweight 720p review proxies (~10-15 MB full ep, ~1-2 MB single act)
    def _proxy_and_pull(rel: str) -> str:
        rem_item = f"{ep_remote}/{rel}"
        rel_p = Path(rel)
        base_stem = (
            rel_p.stem.removesuffix("_1440p") if rel_p.stem.endswith("_1440p") else rel_p.stem
        )
        rel_proxy = str(rel_p.with_name(f"{base_stem}_proxy_720p.mp4"))
        rem_proxy = f"{ep_remote}/{rel_proxy}"
        loc_proxy = ep_local / rel_proxy
        loc_proxy.parent.mkdir(parents=True, exist_ok=True)
        gv_dst = f"{gv_ep_dir}/{rel}"
        rem_q, prx_q, gv_q = shlex.quote(rem_item), shlex.quote(rem_proxy), shlex.quote(gv_dst)
        proxy_sh = (
            f"set -euo pipefail; "
            f"mkdir -p {shlex.quote(str(Path(gv_dst).parent))}; "
            f"test -f {rem_q} || {{ echo MISS; exit 0; }}; "
            f"cp -r {rem_q} {gv_q}; "
            f"ffmpeg -y -loglevel error -i {rem_q} -map 0:v:0 -map 0:a? "
            f"-vf scale=1280:720:flags=lanczos,setsar=1:1,format=yuv420p "
            f"-vsync cfr -r 30 -c:v libx264 -preset veryfast -crf 28 -g 60 "
            f"-c:a aac -ar 48000 -ac 2 -b:a 128k -movflags +faststart {prx_q}; "
            f"stat -c '%s' {prx_q}"
        )
        sz_out = _ssh_exec(host, port, key, proxy_sh).strip()
        if sz_out == "MISS":
            return f"  WARN missing remote proxy source: {rel}"
        p_res = subprocess.run(
            [
                "rsync",
                "-rz",
                "-e",
                rsh,
                "--no-perms",
                "--no-owner",
                "--no-group",
                f"root@{host}:{rem_proxy}",
                str(loc_proxy),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if p_res.returncode != 0:
            raise RuntimeError(f"Proxy pull failed for {rel_proxy}: {p_res.stderr[-800:]}")
        mb = loc_proxy.stat().st_size / (1024 * 1024)
        return f"  Pulled proxy {rel_proxy} ({mb:.2f} MB)"

    if args.pull_proxy:
        with ThreadPoolExecutor(max_workers=min(4, len(args.pull_proxy))) as ex:
            futs = [ex.submit(_proxy_and_pull, rel) for rel in args.pull_proxy]
            for fut in as_completed(futs):
                print(fut.result())

    # Remote compressed JPEG contact sheets (~0.5 MB vs ~8.75 MB PNG)
    def _sheet_and_pull(rel: str) -> str:
        rem_item = f"{ep_remote}/{rel}"
        rel_jpg = str(Path(rel).with_suffix(".jpg"))
        rem_jpg = f"{ep_remote}/{rel_jpg}"
        loc_jpg = ep_local / rel_jpg
        loc_jpg.parent.mkdir(parents=True, exist_ok=True)
        gv_dst = f"{gv_ep_dir}/{rel}"
        rem_q, jpg_q, gv_q = shlex.quote(rem_item), shlex.quote(rem_jpg), shlex.quote(gv_dst)
        py_snip = (
            f"from PIL import Image; "
            f"Image.open({rem_item!r}).convert('RGB').save({rem_jpg!r}, quality=90, optimize=True)"
        )
        sheet_sh = (
            f"set -euo pipefail; "
            f"mkdir -p {shlex.quote(str(Path(gv_dst).parent))}; "
            f"test -f {rem_q} || {{ echo MISS; exit 0; }}; "
            f"cp -r {rem_q} {gv_q}; "
            f"{REMOTE_VENV}/bin/python -c {shlex.quote(py_snip)}; "
            f"stat -c '%s' {jpg_q}"
        )
        sz_out = _ssh_exec(host, port, key, sheet_sh).strip()
        if sz_out == "MISS":
            return f"  WARN missing remote sheet source: {rel}"
        p_res = subprocess.run(
            [
                "rsync",
                "-rz",
                "-e",
                rsh,
                "--no-perms",
                "--no-owner",
                "--no-group",
                f"root@{host}:{rem_jpg}",
                str(loc_jpg),
            ],
            text=True,
            capture_output=True,
            check=False,
        )
        if p_res.returncode != 0:
            raise RuntimeError(f"Sheet pull failed for {rel_jpg}: {p_res.stderr[-800:]}")
        kb = loc_jpg.stat().st_size / 1024.0
        return f"  Pulled sheet {rel_jpg} ({kb:.1f} KB)"

    if args.pull_sheet:
        with ThreadPoolExecutor(max_workers=min(4, len(args.pull_sheet))) as ex:
            futs = [ex.submit(_sheet_and_pull, rel) for rel in args.pull_sheet]
            for fut in as_completed(futs):
                print(fut.result())
    print(f"Mirror + pull completed in {time.perf_counter() - t2:.1f}s")

    if args.teardown:
        _delete_pods([pod_id], args.state_file)


def _import_studio_uploader() -> types.ModuleType:
    studio_src = str(PROJECTS_ROOT / "photon-platform" / "studio" / "src")
    if studio_src not in sys.path:
        sys.path.insert(0, studio_src)
    from photon_platform.studio import uploader as yt_up  # type: ignore[import-not-found]

    return yt_up


def _probe_remote_master(host: str, port: int, key: Path, rem_mp4: str) -> dict[str, Any]:
    """Verify canonical YouTube 1440p30 closed-GOP spec directly on the Runpod pod."""
    rem_q = shlex.quote(rem_mp4)
    entries = ",".join(
        (
            "codec_type",
            "codec_name",
            "profile",
            "level",
            "width",
            "height",
            "pix_fmt",
            "sample_aspect_ratio",
            "color_space",
            "color_primaries",
            "color_transfer",
            "color_range",
            "r_frame_rate",
            "avg_frame_rate",
            "sample_rate",
            "channels",
        )
    )
    probe_sh = f"""
set -euo pipefail
test -f {rem_q}
SZ=$(stat -c '%s' {rem_q})
STREAMS=$(ffprobe -v error -show_entries stream={entries} -of json {rem_q})
KF=$(ffprobe -v error -select_streams v:0 \
  -show_entries packet=pts_time,flags -of csv=p=0 {rem_q} | awk -F, '$2 ~ /K/ {{print $1}}')
python3 - "$SZ" "$STREAMS" "$KF" << 'PY'
import json, sys
sz = int(sys.argv[1])
data = json.loads(sys.argv[2])
kfs = sorted(float(x) for x in sys.argv[3].splitlines() if x.strip() and x.strip() != "N/A")
max_gap = max((b - a for a, b in zip(kfs, kfs[1:])), default=0.0)
out = {{
    "size_bytes": sz,
    "streams": data.get("streams", []),
    "max_gop_sec": round(max_gap, 3),
    "keyframe_count": len(kfs),
}}
print(json.dumps(out))
PY
"""
    raw = _ssh_exec(host, port, key, probe_sh).strip()
    info: dict[str, Any] = json.loads(raw.splitlines()[-1])
    streams = info.get("streams", [])
    v = next((s for s in streams if s.get("codec_type") == "video"), None)
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    errs: list[str] = []
    if v is None:
        errs.append("missing video stream")
    else:
        if (v.get("width"), v.get("height")) != (2560, 1440):
            errs.append(f"bad resolution {v.get('width')}x{v.get('height')}")
        if v.get("codec_name") != "h264" or v.get("profile") != "High":
            errs.append(f"bad codec/profile {v.get('codec_name')}/{v.get('profile')}")
        if int(v.get("level", 0)) < 51:
            errs.append(f"bad H.264 level {v.get('level')}")
        if v.get("sample_aspect_ratio") != "1:1":
            errs.append(f"bad SAR {v.get('sample_aspect_ratio')}")
        if (
            v.get("color_space") != "bt709"
            or v.get("color_primaries") != "bt709"
            or v.get("color_transfer") != "bt709"
            or v.get("color_range") != "tv"
        ):
            errs.append("color tags not bt709/tv")
        if v.get("r_frame_rate") != "30/1":
            errs.append(f"bad r_frame_rate {v.get('r_frame_rate')}")
    if int(info.get("keyframe_count", 0)) < 2:
        errs.append(f"insufficient keyframes detected ({info.get('keyframe_count', 0)})")
    elif float(info.get("max_gop_sec", 99.0)) > 2.05:
        errs.append(f"max GOP interval {info.get('max_gop_sec')}s > 2.05s")
    if a is None:
        errs.append("missing audio stream")
    elif (
        a.get("codec_name") != "aac"
        or str(a.get("sample_rate")) != "48000"
        or int(a.get("channels", 0)) != 2
    ):
        errs.append(
            f"bad audio {a.get('codec_name')} {a.get('sample_rate')}Hz {a.get('channels')}ch"
        )
    info["errors"] = errs
    info["valid"] = len(errs) == 0
    return info


_POD_RESUMABLE_SCRIPT = r"""
import http.client
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

payload = json.loads(sys.stdin.read())
access_token = payload["access_token"]
rem_mp4 = payload["rem_mp4"]
file_size = int(payload["file_size"])
metadata = payload["metadata"]

init_url = (
    "https://www.googleapis.com/upload/youtube/v3/videos"
    "?uploadType=resumable&part=snippet,status"
)
init_req = urllib.request.Request(
    init_url,
    data=json.dumps(metadata).encode("utf-8"),
    headers={
        "Authorization": f"Bearer {access_token}",
        "Content-Type": "application/json; charset=UTF-8",
        "X-Upload-Content-Length": str(file_size),
        "X-Upload-Content-Type": "video/mp4",
    },
    method="POST",
)
try:
    with urllib.request.urlopen(init_req, timeout=30) as resp:
        upload_url = resp.headers.get("Location")
except urllib.error.HTTPError as exc:
    err_body = exc.read().decode("utf-8", errors="replace")
    sys.stderr.write(f"INIT_HTTP_{exc.code}: {err_body}\n")
    sys.exit(2)

if not upload_url:
    sys.stderr.write("INIT_ERROR: missing Location header\n")
    sys.exit(2)

parsed = urllib.parse.urlsplit(upload_url)
host_hdr = parsed.netloc
path_qs = parsed.path + (f"?{parsed.query}" if parsed.query else "")


def _open_conn() -> http.client.HTTPConnection:
    if parsed.scheme == "http":
        return http.client.HTTPConnection(host_hdr, timeout=180)
    return http.client.HTTPSConnection(host_hdr, timeout=180)


def _parse_range_next(range_hdr: str | None, fallback: int) -> int:
    if range_hdr and "-" in range_hdr:
        try:
            return int(range_hdr.split("-")[-1].strip()) + 1
        except ValueError:
            return fallback
    return fallback


chunk_size = 32 * 1024 * 1024
offset = 0
retries = 0
t0 = time.perf_counter()

with open(rem_mp4, "rb") as fh:
    while offset < file_size:
        fh.seek(offset)
        chunk = fh.read(chunk_size)
        if not chunk:
            break
        end = offset + len(chunk) - 1
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "video/mp4",
            "Content-Length": str(len(chunk)),
            "Content-Range": f"bytes {offset}-{end}/{file_size}",
        }
        try:
            conn = _open_conn()
            try:
                conn.request("PUT", path_qs, body=chunk, headers=headers)
                resp = conn.getresponse()
                status = resp.status
                range_hdr = resp.getheader("Range")
                body = resp.read().decode("utf-8", errors="replace")
            finally:
                conn.close()
        except (OSError, http.client.HTTPException) as exc:
            status = 0
            range_hdr = None
            body = repr(exc)

        if status in (200, 201):
            result = json.loads(body)
            if "id" not in result:
                sys.stderr.write(f"PUT_NO_ID: {body[-600:]}\n")
                sys.exit(3)
            elapsed = max(time.perf_counter() - t0, 1e-3)
            sys.stderr.write(
                f"  [chunk] 100% {file_size}/{file_size} bytes in {elapsed:.1f}s\n"
            )
            print(json.dumps({"id": str(result["id"]), "elapsed_sec": elapsed}))
            sys.exit(0)

        if status == 308:
            offset = _parse_range_next(range_hdr, end + 1)
            pct = offset * 100.0 / file_size
            sys.stderr.write(
                f"  [chunk] {pct:5.1f}% {offset}/{file_size} bytes\n"
            )
            retries = 0
            continue

        if status in (0, 500, 502, 503, 504) and retries < 5:
            retries += 1
            sys.stderr.write(
                f"  [retry {retries}/5] status={status} at {offset}/{file_size}: {body[:200]}\n"
            )
            time.sleep(min(2 * retries, 10))
            try:
                qconn = _open_conn()
                try:
                    qconn.request(
                        "PUT",
                        path_qs,
                        body=b"",
                        headers={
                            "Authorization": f"Bearer {access_token}",
                            "Content-Length": "0",
                            "Content-Range": f"bytes */{file_size}",
                        },
                    )
                    qresp = qconn.getresponse()
                    qstatus = qresp.status
                    qrange = qresp.getheader("Range")
                    qbody = qresp.read().decode("utf-8", errors="replace")
                finally:
                    qconn.close()
                if qstatus in (200, 201):
                    result = json.loads(qbody)
                    if "id" in result:
                        elapsed = max(time.perf_counter() - t0, 1e-3)
                        print(json.dumps({"id": str(result["id"]), "elapsed_sec": elapsed}))
                        sys.exit(0)
                if qstatus == 308 and qrange:
                    offset = _parse_range_next(qrange, offset)
            except (OSError, http.client.HTTPException):
                pass
            continue

        sys.stderr.write(f"PUT_HTTP_{status}: {body[-600:]}\n")
        sys.exit(4)

sys.stderr.write(f"PUT_INCOMPLETE: exited at {offset}/{file_size}\n")
sys.exit(5)
"""


def _upload_from_pod_resumable(
    yt_up: dict[str, Any] | object,
    *,
    access_token: str,
    host: str,
    port: int,
    key: Path,
    rem_mp4: str,
    file_size: int,
    title: str,
    description: str,
    tags: list[str],
    category_id: str,
    privacy_status: str,
) -> str:
    """Initiate resumable POST and upload chunked PUT bytes directly from the Runpod pod."""
    metadata = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": str(category_id),
            "defaultLanguage": "en",
            "defaultAudioLanguage": "en",
        },
        "status": {
            "privacyStatus": privacy_status,
            "selfDeclaredMadeForKids": False,
        },
    }
    stdin_payload = json.dumps(
        {
            "access_token": access_token,
            "rem_mp4": rem_mp4,
            "file_size": file_size,
            "metadata": metadata,
        }
    )
    remote_py = f"{REMOTE_VENV}/bin/python -c {shlex.quote(_POD_RESUMABLE_SCRIPT)}"
    t0 = time.perf_counter()
    res = subprocess.run(
        _ssh_cmd(host, port, key, remote_py),
        input=stdin_payload,
        text=True,
        capture_output=True,
        check=False,
    )
    wall_elapsed = max(time.perf_counter() - t0, 1e-3)
    if res.stderr.strip():
        for line in res.stderr.strip().splitlines():
            print(line)
    out = res.stdout.strip()
    if res.returncode != 0 or not out:
        raise RuntimeError(
            f"Pod-direct upload failed (rc={res.returncode}): {out[-600:]} {res.stderr[-600:]}"
        )
    result = json.loads(out.splitlines()[-1])
    if "id" not in result:
        raise RuntimeError(f"Unexpected YouTube upload response: {out[-600:]}")
    elapsed = max(float(result.get("elapsed_sec", wall_elapsed)), 1e-3)
    mb = file_size / (1024 * 1024)
    print(f"  Pod-direct uploaded {mb:.2f} MB in {elapsed:.1f}s ({mb / elapsed:.1f} MB/s)")
    yt_up._record_quota("videos.insert", ok=True, detail=f"{result['id']} ({title[:40]})")  # type: ignore[attr-defined]
    return str(result["id"])


def cmd_youtube_upload(args: argparse.Namespace) -> None:
    """Verify remote 1440p master on pod and upload directly to YouTube via gigabit uplink."""
    if not args.ep and args.pkg_dir is None:
        raise RuntimeError("Pass --ep <slug> or --pkg-dir <path>.")
    state = _load_state(args.state_file)
    entry = _pick_pod(state, args.pod_id)
    pod_id = str(entry["id"])
    host, port, key = str(entry["host"]), int(entry["port"]), Path(str(entry["key"]))
    rsh = _rsync_transport(port, key)
    ep_local = args.pkg_dir.resolve() if args.pkg_dir is not None else (SERIES_DIR / args.ep)
    ep_slug = args.ep or ep_local.name
    ep_remote = f"{REMOTE_WORK}/geometor/levels/videos/series/{ep_slug}"
    yt_json_path = ep_local / "youtube.json"

    # Pull fresh youtube.json + thumbnail (<2 MB) from pod only when missing locally
    if args.pkg_dir is None:
        for fname in ("youtube.json", f"{ep_slug}_thumb.png"):
            rem_f = f"{ep_remote}/{fname}"
            loc_f = ep_local / fname
            if loc_f.is_file():
                continue
            exists = _ssh_exec(
                host, port, key, f"test -f {shlex.quote(rem_f)} && echo YES || echo NO"
            ).strip()
            if exists == "YES":
                subprocess.run(
                    [
                        "rsync",
                        "-rz",
                        "-e",
                        rsh,
                        "--no-perms",
                        "--no-owner",
                        "--no-group",
                        f"root@{host}:{rem_f}",
                        str(loc_f),
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                )

    if not yt_json_path.is_file():
        raise FileNotFoundError(f"Missing youtube.json in {ep_local}")
    meta = json.loads(yt_json_path.read_text(encoding="utf-8"))
    video_name = str(
        meta.get("files", {}).get("wide_1080p_mp4")
        or meta.get("video_file")
        or f"{ep_slug}_1440p.mp4"
    )
    if args.remote_mp4:
        rem_mp4 = args.remote_mp4
    else:
        cand_work = f"{ep_remote}/{video_name}"
        cand_gv = f"{REMOTE_GV_ROOT}/{ep_slug}/{video_name}"
        on_work = _ssh_exec(
            host, port, key, f"test -f {shlex.quote(cand_work)} && echo YES || echo NO"
        ).strip()
        rem_mp4 = cand_work if on_work == "YES" else cand_gv
    probe = _probe_remote_master(host, port, key, rem_mp4)
    sz_mb = float(probe["size_bytes"]) / (1024 * 1024)
    print(
        f"Remote MP4 ({pod_id}): {rem_mp4} ({sz_mb:.2f} MB) | "
        f"max_gop={probe['max_gop_sec']}s | valid={probe['valid']}"
    )
    if not probe["valid"]:
        raise RuntimeError(f"Remote MP4 failed YouTube spec check: {probe['errors']}")

    yt_up = _import_studio_uploader()
    chan, tok_path = yt_up.resolve_package_channel_and_token(ep_local)
    access_token = yt_up.get_valid_access_token(token_path=tok_path)
    ch = yt_up.verify_authenticated_channel_handle(access_token, chan)
    snippet = ch.get("snippet") or {}
    ch_label = f"{snippet.get('title', 'Unknown')} ({snippet.get('customUrl', chan)})"

    uploads = meta.setdefault("uploads", {})
    history = meta.setdefault("history", {})
    key_name = "wide_1080p"
    existing = uploads.get(key_name, {})
    existing_vid = existing.get("video_id")
    old_version = int(existing.get("version", 1))
    meta_version = int(meta.get("version", 2 if existing_vid else 1))
    new_version = (
        max(meta_version, old_version + 1) if (existing_vid and args.replace) else meta_version
    )
    privacy = args.privacy or yt_up._effective_privacy(
        meta, key_name, None, None, default_channel=chan
    )
    playlist_id = args.playlist or existing.get("playlist_id") or meta.get("playlist_id") or ""
    thumb_name = str(
        meta.get("files", {}).get("thumbnail_16x9_png")
        or meta.get("thumbnail_file")
        or f"{ep_slug}_thumb.png"
    )
    thumb_path = ep_local / thumb_name
    title = str(meta.get("title_1080p") or meta.get("title") or ep_slug)
    description = str(meta.get("description", ""))
    tags = list(meta.get("tags", []))
    category_id = str(meta.get("categoryId", "27"))

    print(f"Channel   : {ch_label}")
    print(f"Target    : v{new_version} | privacy={privacy} | playlist={playlist_id or 'none'}")
    if existing_vid:
        print(f"Replacing : v{old_version} {existing_vid} ({existing.get('url', '')})")
    print(f"Thumbnail : {thumb_path.name} (exists={thumb_path.is_file()})")

    if args.dry_run:
        print("DRY-RUN OK: 0 credentials sent to pod, 0 videos uploaded, 0 quota spent.")
        return

    if existing_vid and not (args.replace or args.force):
        raise RuntimeError(
            f"Video already uploaded as {existing_vid}; pass --replace to upload v{new_version}."
        )

    vid = _upload_from_pod_resumable(
        yt_up,
        access_token=access_token,
        host=host,
        port=port,
        key=key,
        rem_mp4=rem_mp4,
        file_size=int(probe["size_bytes"]),
        title=title,
        description=description,
        tags=tags,
        category_id=category_id,
        privacy_status=privacy,
    )
    url = f"https://youtu.be/{vid}"
    now_iso = datetime.now(UTC).isoformat()
    prev_list = history.setdefault(key_name, [])
    if existing_vid and args.replace:
        archived = dict(existing)
        archived["version"] = old_version
        archived["privacyStatus"] = "unlisted"
        archived["superseded_by"] = vid
        archived["superseded_at"] = now_iso
        prev_list.append(archived)
    meta["version"] = new_version
    meta["privacyStatus"] = privacy
    uploads[key_name] = {
        "version": new_version,
        "video_id": vid,
        "url": url,
        "studio_url": f"https://studio.youtube.com/video/{vid}/edit",
        "caption_id": None,
        "playlist_id": playlist_id or None,
        "playlist_item_id": None,
        "privacyStatus": privacy,
        "uploaded_at": now_iso,
        "thumbnail_set": False,
    }
    yt_json_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    variant = {
        "key": key_name,
        "label": "16:9 1440p",
        "title": title,
        "mp4": ep_local / video_name,
        "thumb": thumb_path if thumb_path.is_file() else None,
        "playlist": playlist_id or None,
        "url_fmt": "https://youtu.be/{vid}",
    }
    yt_up._ensure_variant_complete(
        access_token=access_token,
        yt_json_path=yt_json_path,
        meta=meta,
        variant=variant,
        upload_entry=uploads[key_name],
        history_list=prev_list,
        description=description,
        tags=tags,
        category_id=category_id,
        privacy=privacy,
        publish_at=None,
        srt_path=None,
        skip_captions=True,
        update_metadata_first=False,
        force_thumb=True,
    )
    print(f"POD_YOUTUBE_DONE v{new_version}: {vid} -> {url}")


def _delete_pods(pod_ids: list[str], state_file: Path) -> None:
    state = _load_state(state_file)
    for pid in pod_ids:
        print(f"Deleting pod {pid} ...")
        try:
            _api("DELETE", f"/v2/pods/{pid}")
        except RuntimeError as exc:
            print(f"  WARN delete {pid}: {exc}")
        state.get("pods", {}).pop(pid, None)
    _save_state(state_file, state)
    # Read back to confirm gone
    remaining = {str(p["id"]) for p in _api("GET", "/v2/pods").get("pods", [])}
    still = [pid for pid in pod_ids if pid in remaining]
    if still:
        raise RuntimeError(f"Pods still present after delete: {still}")
    print(f"Verified deleted: {pod_ids} (active account pods remaining: {len(remaining)})")


def cmd_down(args: argparse.Namespace) -> None:
    """Delete ONLY pods created by this harness (tracked in state file)."""
    state = _load_state(args.state_file)
    tracked = list(state.get("pods", {}).keys())
    if args.all_created:
        targets = tracked
    elif args.pod_id:
        if args.pod_id not in tracked:
            raise RuntimeError(
                f"Refusing to delete {args.pod_id!r}: not tracked in {args.state_file}."
            )
        targets = [args.pod_id]
    else:
        targets = tracked
    if not targets:
        print("No tracked pods to delete.")
        return
    _delete_pods(targets, args.state_file)


def main() -> None:
    """CLI entrypoint for Runpod REST v2 CPU render fleet management."""
    ap = argparse.ArgumentParser(description="Runpod REST v2 CPU render harness")
    ap.add_argument("--state-file", type=Path, default=DEFAULT_STATE_FILE)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("status", help="Show Runpod balance, Global Volumes, pods, and CPU stock")

    p_ev = sub.add_parser("ensure-volume", help="Reuse or create Global Volume")
    p_ev.add_argument("--name", default=DEFAULT_VOLUME_NAME)
    p_ev.add_argument("--volume-id", default="")

    p_up = sub.add_parser("up", help="Create + bootstrap a hot high-vCPU CPU pod")
    p_up.add_argument("--vcpus", type=int, default=32)
    p_up.add_argument("--ttl-hours", type=float, default=6.0)
    p_up.add_argument("--disk", type=int, default=40)
    p_up.add_argument("--image", default=DEFAULT_IMAGE)
    p_up.add_argument("--volume-name", default=DEFAULT_VOLUME_NAME)
    p_up.add_argument("--volume-id", default="")
    p_up.add_argument("--name-suffix", default="")
    p_up.add_argument("--force-stage", action="store_true")

    p_bs = sub.add_parser("bootstrap", help="Re-bootstrap / re-stage payload on a tracked pod")
    p_bs.add_argument("--pod-id", default="")
    p_bs.add_argument("--force-stage", action="store_true")

    p_rn = sub.add_parser("render", help="Sync scripts, execute render remotely, pull outputs")
    p_rn.add_argument("--pod-id", default="")
    p_rn.add_argument("--ep", required=True)
    p_rn.add_argument("--script", required=True)
    p_rn.add_argument("--pull", action="append", default=[])
    p_rn.add_argument("--pull-proxy", action="append", default=[])
    p_rn.add_argument("--pull-sheet", action="append", default=[])
    p_rn.add_argument("--mirror", action="append", default=[])
    p_rn.add_argument("--pull-from-gv", action="append", default=[])
    p_rn.add_argument("--sync-audio", action="store_true")
    p_rn.add_argument("--teardown", action="store_true")

    p_yt = sub.add_parser(
        "youtube-upload",
        help="Verify remote 1440p master and upload directly from pod gigabit uplink",
    )
    p_yt.add_argument("--pod-id", default="")
    p_yt.add_argument("--ep", default="")
    p_yt.add_argument("--pkg-dir", type=Path, default=None)
    p_yt.add_argument("--remote-mp4", default="")
    p_yt.add_argument("--playlist", default="")
    p_yt.add_argument("--replace", action="store_true")
    p_yt.add_argument("--privacy", default="")
    p_yt.add_argument("--force", action="store_true")
    p_yt.add_argument("--dry-run", action="store_true")

    p_dn = sub.add_parser("down", help="Delete tracked pod(s) created by this harness")
    p_dn.add_argument("--pod-id", default="")
    p_dn.add_argument("--all-created", action="store_true")

    args = ap.parse_args()
    if args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "ensure-volume":
        cmd_ensure_volume(args)
    elif args.cmd == "up":
        cmd_up(args)
    elif args.cmd == "bootstrap":
        cmd_bootstrap(args)
    elif args.cmd == "render":
        cmd_render(args)
    elif args.cmd == "youtube-upload":
        cmd_youtube_upload(args)
    elif args.cmd == "down":
        cmd_down(args)


if __name__ == "__main__":
    main()
