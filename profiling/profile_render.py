"""Render-head performance profiler — appends one JSON record per run to profiling/render_profile.json
(a pretty-printed JSON list, kept in git).

Drives the real render head (mndv_cli.Open3DRenderClient) in-process, configured exactly like the host's
UI defaults, through the same ZMQ command handlers the host uses (no sockets). Two benchmarks per point count:

  render         : N x render(force=True) of an unchanged scene
  switch_render  : N x [SET_FRAME_INDEX (toggle between 2 pregenerated frames A/B) + render(force=True)]
                   = point position/colour update + render, as during animation
  (--field adds  switch_render_field: same with the vector field shown)

Each record stores system info (OS, CPU name/cores/clock, RAM, GPU, graphics API/driver path, versions),
git state (commit, branch, dirty-diff hash), settings, and timing stats (mean/median/std/p5/p95/min/max, ms).

    uv run python profiling/profile_render.py --label baseline
    uv run python profiling/profile_render.py --label colleague-patch
    uv run python profiling/profile_render.py --report          # compare all records

Renders in this process (Open3D >= 0.20 renders offscreen natively on Windows, macOS and Linux).
"""
import argparse
import hashlib
import json
import logging
import os
import pickle
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / 'profiling' / 'render_profile.json'
sys.path.insert(0, str(REPO))


def _run(cmd, timeout=15):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception:
        return ''


# --------------------------------------------------------------------------- system info

def _windows_host_info():
    ps = ('$c=Get-CimInstance Win32_Processor | Select-Object -First 1; '
          '$g=Get-CimInstance Win32_VideoController | ForEach-Object { $_.Name + " | driver " + $_.DriverVersion }; '
          '$m=(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory; '
          '$o=Get-CimInstance Win32_OperatingSystem; '
          '[pscustomobject]@{cpu=$c.Name.Trim(); cores=$c.NumberOfCores; threads=$c.NumberOfLogicalProcessors; '
          'max_mhz=$c.MaxClockSpeed; gpus=@($g); mem_gb=[math]::Round($m/1GB,1); '
          'os=$o.Caption + " " + $o.Version} | ConvertTo-Json -Compress')
    exe = 'powershell.exe' if shutil.which('powershell.exe') else 'powershell'
    out = _run([exe, '-NoProfile', '-Command', ps], timeout=30)
    try:
        return json.loads(out)
    except Exception:
        return {}


def _first(pattern, text, cast=str):
    m = re.search(pattern, text, re.MULTILINE)
    return cast(m.group(1).strip()) if m else None


def system_info():
    info = {
        'os': platform.platform(),
        'os_system': platform.system(),
        'machine': platform.machine(),
        'machine_id': hashlib.sha1(platform.node().encode()).hexdigest()[:8],  # anonymised hostname
        'python': platform.python_version(),
        'cpu_logical': os.cpu_count(),
    }
    if sys.platform.startswith('linux'):
        cpuinfo = Path('/proc/cpuinfo').read_text(errors='ignore')
        info['cpu'] = _first(r'^model name\s*:\s*(.+)$', cpuinfo)
        info['cpu_mhz_current'] = _first(r'^cpu MHz\s*:\s*([\d.]+)$', cpuinfo, float)
        cores = set(re.findall(r'^physical id\s*:\s*(\d+)\s*$[\s\S]*?^core id\s*:\s*(\d+)\s*$', cpuinfo, re.MULTILINE))
        info['cpu_physical'] = len(cores) or None
        lscpu = _run(['lscpu'])
        info['cpu_mhz_max'] = _first(r'^CPU max MHz:\s*([\d.]+)', lscpu, float)
        mem = Path('/proc/meminfo').read_text()
        info['mem_gb'] = round(_first(r'^MemTotal:\s*(\d+)', mem, int) / 1024 ** 2, 1)
        info['wsl'] = 'microsoft' in Path('/proc/version').read_text().lower()
        nvsmi = shutil.which('nvidia-smi') or ('/usr/lib/wsl/lib/nvidia-smi' if Path('/usr/lib/wsl/lib/nvidia-smi').exists() else None)
        if nvsmi:
            info['gpu'] = _run([nvsmi, '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'])
        if not info.get('gpu'):
            info['gpu'] = '; '.join(l for l in _run(['lspci']).splitlines() if re.search('VGA|3D|Display', l)) or None
        eglinfo = _run(['eglinfo', '-B']) if shutil.which('eglinfo') else ''
        info['gl_renderer'] = _first(r'OpenGL core profile renderer:\s*(.+)$', eglinfo) or \
            _first(r'renderer:\s*(.+)$', eglinfo)
    elif sys.platform == 'darwin':
        sc = lambda k: _run(['sysctl', '-n', k])
        info['cpu'] = sc('machdep.cpu.brand_string')
        info['cpu_physical'] = int(sc('hw.physicalcpu') or 0) or None
        info['cpu_perf_cores'] = int(sc('hw.perflevel0.physicalcpu') or 0) or None
        hz = sc('hw.cpufrequency_max')
        info['cpu_mhz_max'] = round(int(hz) / 1e6) if hz.isdigit() else None   # not exposed on Apple Silicon
        info['mem_gb'] = round(int(sc('hw.memsize') or 0) / 1024 ** 3, 1)
        try:
            disp = json.loads(_run(['system_profiler', 'SPDisplaysDataType', '-json'], timeout=30))
            info['gpu'] = '; '.join(f"{g.get('sppci_model')} ({g.get('spdisplays_mtlgpufamilysupport', '')}, "
                                    f"{g.get('sppci_cores', '?')} cores)" for g in disp.get('SPDisplaysDataType', []))
        except Exception:
            info['gpu'] = None
    elif sys.platform == 'win32':
        info['windows'] = _windows_host_info()
    info['graphics_env'] = {k: os.environ[k] for k in
                            ('GALLIUM_DRIVER', 'MESA_D3D12_DEFAULT_ADAPTER_NAME', 'LIBGL_ALWAYS_SOFTWARE',
                             'EGL_PLATFORM', 'MESA_LOADER_DRIVER_OVERRIDE', 'XDG_SESSION_TYPE') if k in os.environ}
    return info


def _windows_gfx_dlls():
    """Graphics DLLs loaded in this process (Filament logs nothing to stdout on Windows)."""
    import ctypes
    k = ctypes.windll.kernel32
    k.GetModuleHandleW.restype = ctypes.c_void_p
    return [d for d in ('vulkan-1.dll', 'nvoglv64.dll', 'amdvlk64.dll', 'igvk64.dll', 'opengl32.dll',
                        'd3d11.dll', 'd3d12.dll') if k.GetModuleHandleW(d)]


def graphics_api(init_log, info):
    """Best-effort description of the rendering path Open3D/Filament used."""
    low = init_log.lower()
    if sys.platform == 'win32':
        dlls = _windows_gfx_dlls()
        info['windows_gfx_dlls'] = dlls
        if 'vulkan-1.dll' in dlls:   # NVIDIA's Vulkan ICD is nvoglv64.dll (shared with its OpenGL driver)
            low += ' vulkan (inferred from loaded vulkan-1.dll)'
    if 'vulkan' in low:
        api = 'Vulkan'
    elif 'metal' in low:
        api = 'Metal'
    else:
        api = 'OpenGL'   # Open3D's Filament build uses its OpenGL backend for offscreen rendering
    ctx = 'EGL headless' if 'egl headless' in low else \
        {'darwin': 'macOS', 'win32': 'Windows native'}.get(sys.platform, 'Linux headless')
    driver = None
    if api == 'OpenGL' and info.get('wsl') and info['graphics_env'].get('GALLIUM_DRIVER') == 'd3d12':
        driver = 'Mesa d3d12 (WSLg -> DirectX 12 -> host GPU)'   # GALLIUM_DRIVER only affects OpenGL
    if 'llvmpipe' in low or 'software device' in low or info['graphics_env'].get('LIBGL_ALWAYS_SOFTWARE') == '1':
        driver = f'llvmpipe (software {api})'
    device = re.search(r"Selected physical device '([^']+)'", init_log) or re.search(r'Vulkan device driver:\s*(.+)', init_log)
    return {'api': api, 'context': ctx, 'driver_path': driver, 'gl_renderer': info.get('gl_renderer'),
            'device': device.group(1).strip() if device else None}


def git_state():
    g = lambda *a: _run(['git', '-C', str(REPO), *a])
    diff = g('diff', 'HEAD')
    return {'commit': g('rev-parse', '--short', 'HEAD'), 'branch': g('rev-parse', '--abbrev-ref', 'HEAD'),
            'subject': g('log', '-1', '--format=%s'), 'dirty': bool(diff),
            'diff_sha1': hashlib.sha1(diff.encode()).hexdigest()[:10] if diff else None}


# --------------------------------------------------------------------------- benchmark

class _CaptureFd:
    """Capture C-level stdout/stderr (Open3D / Filament / EGL print there)."""

    def __enter__(self):
        self.tmp = tempfile.TemporaryFile(mode='w+b')
        sys.stdout.flush(); sys.stderr.flush()
        self.saved = [os.dup(1), os.dup(2)]
        os.dup2(self.tmp.fileno(), 1); os.dup2(self.tmp.fileno(), 2)
        return self

    def __exit__(self, *exc):
        sys.stdout.flush(); sys.stderr.flush()
        os.dup2(self.saved[0], 1); os.dup2(self.saved[1], 2)
        for fd in self.saved:
            os.close(fd)
        self.tmp.seek(0)
        self.text = self.tmp.read().decode(errors='replace')
        self.tmp.close()


def ui_default_commands(show_field):
    """The settings the host sends a fresh head (mndv.MainWindow._sync_all_settings_to_client defaults)."""
    import mndv_constants as C
    send = lambda s: (10 ** (s.slider_default / s.send_divisor)) if s.log_scale else s.slider_default / s.send_divisor
    perspective = False                               # UI default: Perspective unchecked
    return [
        {'cmd': 'SET_POINT_SIZE', 'size': send(C.POINT_SIZE_SLIDER)},
        {'cmd': 'SET_BACKGROUND', 'r': C.BACKGROUND_RED_SLIDER.slider_default / 100,
         'g': C.BACKGROUND_GREEN_SLIDER.slider_default / 100, 'b': C.BACKGROUND_BLUE_SLIDER.slider_default / 100},
        {'cmd': 'SET_PROJECTION', 'perspective': perspective},
        {'cmd': 'SET_SHOW_FIELD', 'show': show_field},
        {'cmd': 'SET_FIELD_SCALE', 'size': send(C.FIELD_SCALE_SLIDER)},
        {'cmd': 'SET_FIELD_COLOR', 'gray': send(C.FIELD_COLOR_SLIDER)},
        {'cmd': 'SET_FIELD_LINE_WIDTH', 'width': send(C.FIELD_LINE_WIDTH_SLIDER) * (1. if perspective else 10.)},
        {'cmd': 'SET_RENDERING', 'msaa': [1, 2, 4, 8][C.MSAA_DEFAULT_INDEX], 'antialiasing': True,
         'aa_temporal': False, 'ambient_occlusion': False, 'ao_ssct': False, 'post_processing': False,
         'shadowing': False, 'shadow_type': 'PCF'},
        {'cmd': 'SET_POINT_MODIFIER', 'mode': 'none'},
        {'cmd': 'SET_COLOR_MODE', 'mode': 'point_id'},
    ]


def make_frames(n, seed=0):
    """Two pregenerated frames (A, B): positions, colours, field — the host's frames-file format."""
    rng = np.random.default_rng(seed)
    frames = []
    for _ in range(2):
        xyz = rng.normal(size=(n, 3)).astype(np.float64)
        colors = {'point_id': rng.random((n, 3)), 'z_depth': rng.random((n, 3))}
        field = (0.1 * rng.normal(size=(n, 3))).astype(np.float64)
        frames.append((xyz, colors, field))
    return frames


def stats(ms):
    a = np.asarray(ms)
    return {'mean': round(float(a.mean()), 3), 'median': round(float(np.median(a)), 3),
            'std': round(float(a.std()), 3), 'p5': round(float(np.percentile(a, 5)), 3),
            'p95': round(float(np.percentile(a, 95)), 3), 'min': round(float(a.min()), 3),
            'max': round(float(a.max()), 3), 'fps_mean': round(1000 / float(a.mean()), 1)}


def bench(client, n_runs, warmup, step):
    for i in range(warmup):
        step(i)
    wall, internal, blank = [], [], 0
    for i in range(n_runs):
        t0 = time.perf_counter()
        r = step(i)
        wall.append((time.perf_counter() - t0) * 1000)
        if r:
            internal.append(r[1])
            blank += int(not np.asarray(r[0]).any())   # all-zero image = dropped frame reached the host
    return {'wall_ms': stats(wall), 'render_ms_internal': stats(internal) if internal else None,
            'blank_frames': blank}


def run_profile(args):
    import open3d as o3d

    import mndv_cli
    log = logging.getLogger('profile')
    log.addHandler(logging.NullHandler())
    log.propagate = False
    width, height = (int(v) for v in args.size.lower().split('x'))

    settings = ui_default_commands(show_field=False)
    with _CaptureFd() as cap:   # Filament reports backend/device at engine creation and first render
        client = mndv_cli.Open3DRenderClient(client_id=0, width=width, height=height, logger=log)
        bad = [(cmd['cmd'], r) for cmd in settings
               if not (r := client._handle_command(dict(cmd))).get('ok', False)]
        client.render(force=True)
    for name, r in bad:
        print(f"warning: {name} -> {r}")

    info = system_info()
    record = {
        'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
        'label': args.label, 'notes': args.notes,
        'git': git_state(), 'system': info,
        'graphics': {**graphics_api(cap.text, info), 'open3d': o3d.__version__,
                     'init_log': [l for l in cap.text.splitlines() if l.strip()][:30]},
        'versions': {'numpy': np.__version__, 'open3d': o3d.__version__},
        'settings': {'size': [width, height], 'runs': args.runs, 'warmup': args.warmup, 'commands': settings},
        'results': [],
    }

    tmpdir = Path(tempfile.mkdtemp(prefix='mndv_prof_'))
    try:
        for n in args.points:
            fpath = tmpdir / f'frames_{n}.pkl'
            with open(fpath, 'wb') as f:
                pickle.dump(make_frames(n), f)
            r = client._handle_command({'cmd': 'LOAD_FRAMES_FILE', 'path': str(fpath)})
            assert r.get('ok'), r
            client._handle_command({'cmd': 'SET_SHOW_FIELD', 'show': False})
            client.render(force=True)
            img = client.render(force=True)[0]
            res = {'points': n, 'image_nonblank': bool(np.asarray(img).std() > 0)}

            res['render'] = bench(client, args.runs, args.warmup, lambda i: client.render(force=True))

            def switch(i):
                client._handle_command({'cmd': 'SET_FRAME_INDEX', 'index': (i + 1) % 2})
                return client.render(force=True)
            client._handle_command({'cmd': 'SET_FRAME_INDEX', 'index': 0})
            res['switch_render'] = bench(client, args.runs, args.warmup, switch)

            if args.field:
                client._handle_command({'cmd': 'SET_SHOW_FIELD', 'show': True})
                res['switch_render_field'] = bench(client, args.runs, args.warmup, switch)
                client._handle_command({'cmd': 'SET_SHOW_FIELD', 'show': False})

            record['results'].append(res)
            line = f"  {n:>9,} pts  render {res['render']['wall_ms']['mean']:8.2f} ms   " \
                   f"switch+render {res['switch_render']['wall_ms']['mean']:8.2f} ms"
            if args.field:
                line += f"   +field {res['switch_render_field']['wall_ms']['mean']:8.2f} ms"
            print(line, flush=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    records = load_records()
    records.append(record)
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(records, indent=2) + '\n', encoding='utf-8')
    print(f"appended record #{len(records) - 1} to {OUT.relative_to(REPO)}")
    from mndv_cli_utils import hard_exit
    hard_exit(0)   # Open3D's OffscreenRenderer destructor can crash at exit; keeps exit code on Windows


# --------------------------------------------------------------------------- report

def load_records(path=OUT):
    """All records (a JSON list); [] if the file doesn't exist yet."""
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else []


def report(path=OUT):
    recs = load_records(path)
    if not recs:
        sys.exit(f"no records yet: {path}")
    print(f"{'#':>3} {'when':16} {'label':18} {'commit':9} {'machine':8} {'gpu':28} {'points':>9} "
          f"{'render ms':>10} {'switch ms':>10} {'+field ms':>10}")
    for i, r in enumerate(recs):
        g = r['git']
        sysi = r['system']
        win_gpus = (sysi.get('windows') or sysi.get('windows_host') or {}).get('gpus') or []
        real = [g for g in win_gpus if re.search('nvidia|amd|radeon|intel|arc', g, re.IGNORECASE)] or win_gpus or ['?']
        gpu = (sysi.get('gpu') or real[0])[:28]
        for res in r['results']:
            fld = res.get('switch_render_field', {}).get('wall_ms', {}).get('mean')
            print(f"{i:>3} {r['timestamp'][:16]:16} {str(r['label'])[:18]:18} "
                  f"{g['commit'] + ('*' if g['dirty'] else ''):9} {sysi['machine_id']:8} {gpu:28} "
                  f"{res['points']:>9,} {res['render']['wall_ms']['mean']:>10.2f} "
                  f"{res['switch_render']['wall_ms']['mean']:>10.2f} {fld if fld is not None else '':>10}")
    print("(* = uncommitted changes; see git.diff_sha1 in the record)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--label', default='', help='free text, e.g. baseline / colleague-patch')
    ap.add_argument('--notes', default='')
    ap.add_argument('--points', type=lambda s: [int(float(v)) for v in s.split(',')],
                    default=[10_000, 100_000, 1_000_000], help='comma list (default 1e4,1e5,1e6)')
    ap.add_argument('--runs', type=int, default=1000)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--size', default='960x540', help='render size WxH (a typical 2x2-grid viewport)')
    ap.add_argument('--field', action='store_true', help='also time frame switch with the vector field shown')
    ap.add_argument('--report', action='store_true', help='print a comparison table of all records')
    args = ap.parse_args()
    if args.report:
        return report()
    run_profile(args)


if __name__ == '__main__':
    main()
