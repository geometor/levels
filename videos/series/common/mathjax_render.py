"""Offline MathJax SVG -> ex-calibrated 2x supersampled RGBA renderer for series frames.

Uses the local ``mathjax-full`` persistent Node.js worker shipped in
``photon-platform/publish/tools/mathjax/render_math_svg.cjs`` and rasterizes
self-contained ``<path>`` SVGs via ``inkscape`` at 2x supersampling downsampled
with ``Image.Resampling.LANCZOS``. Zero network access, zero Matplotlib.
"""

from __future__ import annotations

import atexit
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Literal

from PIL import Image, ImageFilter

_MATHJAX_UNITS_PER_EX = 442.0
def _resolve_worker_script() -> Path:
    """Resolve offline MathJax worker script across local and Runpod environments."""
    env_override = os.environ.get("MATHJAX_WORKER_SCRIPT")
    candidates = [
        *([] if not env_override else [Path(env_override)]),
        Path(__file__).resolve().parent / "_mathjax_tool" / "render_math_svg.cjs",
        Path("/workspace-global/levels_series/_shared/mathjax/render_math_svg.cjs"),
        Path("/home/phi/PROJECTS/photon-platform/publish/tools/mathjax/render_math_svg.cjs"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    return candidates[-1]


_WORKER_SCRIPT = _resolve_worker_script()
_CACHE_DIR = Path(__file__).resolve().parent / ".mathjax_cache"
_MEMORY_CACHE: dict[tuple[str, float, bool], Image.Image] = {}
_CACHE_LOCK = threading.Lock()
_WORKER_LOCK = threading.Lock()
_WORKER_PROC: subprocess.Popen[str] | None = None

_VIEWBOX_RE = re.compile(r'viewBox="([^"]+)"')
_WIDTH_ATTR_RE = re.compile(r'\bwidth="[^"]*"')
_HEIGHT_ATTR_RE = re.compile(r'\bheight="[^"]*"')


def shutdown_mathjax_worker() -> None:
    """Terminate the persistent Node.js MathJax SVG worker cleanly."""
    global _WORKER_PROC
    with _WORKER_LOCK:
        proc = _WORKER_PROC
        _WORKER_PROC = None
    if proc is None:
        return
    try:
        if proc.stdin is not None:
            proc.stdin.close()
        proc.wait(timeout=2.0)
    except (OSError, subprocess.SubprocessError):
        proc.kill()


atexit.register(shutdown_mathjax_worker)


def _start_worker(node_bin: str) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [node_bin, str(_WORKER_SCRIPT)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )


def _render_mathjax_svg(tex: str, *, display: bool) -> str:
    global _WORKER_PROC, _WORKER_SCRIPT
    node_bin = shutil.which("node") or "/usr/bin/node"
    _WORKER_SCRIPT = _resolve_worker_script()
    if not _WORKER_SCRIPT.is_file():
        raise FileNotFoundError(f"Missing MathJax worker script: {_WORKER_SCRIPT}")
    payload = json.dumps({"tex": tex, "display": display}) + "\n"
    with _WORKER_LOCK:
        for _ in range(2):
            if _WORKER_PROC is None or _WORKER_PROC.poll() is not None:
                _WORKER_PROC = _start_worker(node_bin)
            proc = _WORKER_PROC
            if proc.stdin is None or proc.stdout is None:
                _WORKER_PROC = None
                continue
            try:
                proc.stdin.write(payload)
                proc.stdin.flush()
                raw_line = proc.stdout.readline()
            except OSError:
                proc.kill()
                _WORKER_PROC = None
                continue
            if not raw_line:
                proc.kill()
                _WORKER_PROC = None
                continue
            resp = json.loads(raw_line)
            if not resp.get("ok"):
                raise RuntimeError(f"MathJax failed for {tex!r}: {resp.get('error')}")
            return str(resp["svg"])
    raise RuntimeError(f"MathJax worker failed to respond for {tex!r}")


def _rasterize_mathjax_mask(tex: str, *, ex_px: float, display: bool) -> Image.Image:
    """Return a cached white-glyph RGBA mask rasterized at 2x supersampling."""
    key = (tex.strip(), round(float(ex_px), 2), bool(display))
    with _CACHE_LOCK:
        hit = _MEMORY_CACHE.get(key)
    if hit is not None:
        return hit

    _CACHE_DIR.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(f"v1|{key[0]}|{key[1]:.2f}|{int(key[2])}".encode()).hexdigest()[:24]
    cache_png = _CACHE_DIR / f"mj_{digest}.png"
    if cache_png.is_file():
        img = Image.open(cache_png).convert("RGBA")
        with _CACHE_LOCK:
            _MEMORY_CACHE[key] = img
        return img

    svg = _render_mathjax_svg(key[0], display=key[2])
    m = _VIEWBOX_RE.search(svg)
    if not m:
        raise RuntimeError(f"MathJax SVG missing viewBox for {tex!r}")
    parts = [float(v) for v in m.group(1).split()]
    vb_w, vb_h = max(1.0, parts[2]), max(1.0, parts[3])

    target_w = max(4, round((vb_w / _MATHJAX_UNITS_PER_EX) * key[1]))
    target_h = max(4, round((vb_h / _MATHJAX_UNITS_PER_EX) * key[1]))
    ss_w, ss_h = target_w * 2, target_h * 2

    svg_white = svg.replace("currentColor", "#ffffff")
    svg_open_m = re.match(r"<svg\b[^>]*>", svg_white)
    if svg_open_m:
        tag = svg_open_m.group(0)
        tag = _WIDTH_ATTR_RE.sub(f'width="{ss_w}px"', tag, count=1)
        tag = _HEIGHT_ATTR_RE.sub(f'height="{ss_h}px"', tag, count=1)
        svg_white = tag + svg_white[len(svg_open_m.group(0)) :]

    with tempfile.TemporaryDirectory(prefix="mj_svg_") as td:
        svg_path = Path(td) / "eq.svg"
        raw_png = Path(td) / "eq_2x.png"
        svg_path.write_text(svg_white, encoding="utf-8")
        env = {
            "HOME": "/tmp",
            "XDG_CONFIG_HOME": "/tmp",
            "XDG_CACHE_HOME": "/tmp",
            "PATH": "/usr/local/bin:/usr/bin:/bin",
        }
        cmd = [
            "inkscape",
            str(svg_path),
            "--export-type=png",
            "--export-background-opacity=0",
            f"--export-width={ss_w}",
            f"--export-height={ss_h}",
            f"--export-filename={raw_png}",
        ]
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not raw_png.is_file():
            raise RuntimeError(
                f"Inkscape failed for MathJax {tex!r} (rc={res.returncode}): {res.stderr[-600:]}"
            )
        img_2x = Image.open(raw_png).convert("RGBA")
        # Ensure pure white RGB channels so tinting via alpha is razor clean
        alpha_ch = img_2x.getchannel("A")
        white_2x = Image.new("RGBA", img_2x.size, (255, 255, 255, 0))
        white_2x.putalpha(alpha_ch)
        img = white_2x.resize((target_w, target_h), Image.Resampling.LANCZOS)

    img.save(cache_png)
    with _CACHE_LOCK:
        _MEMORY_CACHE[key] = img
    return img


def render_mathjax_rgba(
    tex: str,
    *,
    ex_px: float = 16.0,
    color: tuple[int, int, int] = (248, 249, 250),
    alpha: float = 1.0,
    display: bool = True,
    halo_px: int = 3,
    halo_color: tuple[int, int, int] = (5, 7, 12),
) -> Image.Image:
    """Render a LaTeX expression via offline MathJax into a tinted RGBA image with optional halo."""
    mask = _rasterize_mathjax_mask(tex, ex_px=ex_px, display=display)
    pad = max(0, int(halo_px)) + 2
    mw, mh = mask.size
    ow, oh = mw + 2 * pad, mh + 2 * pad
    a_clamp = max(0.0, min(1.0, float(alpha)))

    fg_a = mask.getchannel("A")
    if a_clamp < 0.999:
        fg_a = fg_a.point(lambda v: int(v * a_clamp))

    fg = Image.new("RGBA", (ow, oh), (0, 0, 0, 0))
    fg_tile = Image.new("RGBA", (mw, mh), (*color, 255))
    fg_tile.putalpha(fg_a)
    fg.paste(fg_tile, (pad, pad))

    if halo_px <= 0:
        return fg

    halo_src = Image.new("L", (ow, oh), 0)
    halo_src.paste(fg_a, (pad, pad))
    k = max(3, 2 * int(halo_px) + 1)
    if k % 2 == 0:
        k += 1
    halo_a = halo_src.filter(ImageFilter.MaxFilter(size=k)).filter(ImageFilter.GaussianBlur(0.8))
    halo = Image.new("RGBA", (ow, oh), (*halo_color, 255))
    halo.putalpha(halo_a)
    return Image.alpha_composite(halo, fg)


def paste_mathjax(
    im: Image.Image,
    tex: str,
    x: int,
    y: int,
    *,
    align: Literal["left", "center", "right"] = "left",
    anchor_y: Literal["top", "center", "bottom"] = "top",
    ex_px: float = 16.0,
    color: tuple[int, int, int] = (248, 249, 250),
    alpha: float = 1.0,
    display: bool = True,
    halo_px: int = 3,
    halo_color: tuple[int, int, int] = (5, 7, 12),
) -> tuple[int, int, int, int]:
    """Composite a MathJax-typeset RGBA equation onto ``im`` and return its ``(x0, y0, x1, y1)``."""
    eq = render_mathjax_rgba(
        tex,
        ex_px=ex_px,
        color=color,
        alpha=alpha,
        display=display,
        halo_px=halo_px,
        halo_color=halo_color,
    )
    ew, eh = eq.size
    if align == "right":
        x0 = round(x - ew)
    elif align == "center":
        x0 = round(x - ew * 0.5)
    else:
        x0 = round(x)

    if anchor_y == "bottom":
        y0 = round(y - eh)
    elif anchor_y == "center":
        y0 = round(y - eh * 0.5)
    else:
        y0 = round(y)

    w, h = im.size
    cx0, cy0 = max(0, x0), max(0, y0)
    cx1, cy1 = min(w, x0 + ew), min(h, y0 + eh)
    if cx1 > cx0 and cy1 > cy0:
        sub_eq = eq.crop((cx0 - x0, cy0 - y0, cx1 - x0, cy1 - y0))
        patch = im.crop((cx0, cy0, cx1, cy1)).convert("RGBA")
        im.paste(Image.alpha_composite(patch, sub_eq).convert("RGB"), (cx0, cy0))
    return (x0, y0, x0 + ew, y0 + eh)
