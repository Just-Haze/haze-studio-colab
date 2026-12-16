"""The T4 proof. Run it on a Colab T4 (see colab/tools/bench_t4.py): it installs the pinned TensorRT, builds an engine for every
upscaler (timing each build), and runs the same synthetic clips through tuned PyTorch fp16 and through TensorRT, one model at a
time. It prints a readable table and one line starting with ZYNK_BENCH, and leaves the accepted engines plus a ready engines.json
in /content/engines (to publish later as a release, if this build ever ships prebuilt engines).

An engine whose output is more than 40 dB (PSNR) away from PyTorch's is rejected and is not exported. Each model runs in its own
try block, so one failure never stops the rest; the whole run stops starting new work after 25 minutes."""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .nets import trt

BUDGET_S = 25 * 60
FRAMES = 60
EXPORT_DIR = Path('/content/engines')
CACHE = Path('/tmp/.zynk-cache')
# label, input width, input height, factor asked for (the net's own scale applies). The x4 nets are timed at 540x960 (x4, a
# phone-size clip); the native x2 net is timed at 1080x1920 (x2, the 1080p to 4K case). 1080p for the x4 nets is opt-in.
CASES = (('540x960', 540, 960, 4), ('1080x1920', 1080, 1920, 2))
X2_MODELS = ('esrgan-anime-x2',)
DEFAULT_MODELS = ('esrgan-general-x4v3', 'esrgan-anime', 'esrgan-anime-x2', 'esrgan-x4plus')
# CudaNets.upscaler key per model id; ':dniNN' is the compact model blended with its denoising twin (Boost's default is 50)
UPS_IDS = {'general': 'esrgan-general-x4v3', 'anime': 'esrgan-anime', 'anime-x2': 'esrgan-anime-x2', 'x4plus': 'esrgan-x4plus', 'x2plus': 'esrgan-x2plus'}
KEYS = {'esrgan-general-x4v3': 'general', 'esrgan-anime': 'anime', 'esrgan-anime-x2': 'anime-x2', 'esrgan-x4plus': 'x4plus', 'esrgan-x2plus': 'x2plus'}
MODELS = ('esrgan-general-x4v3', 'esrgan-general-x4v3:dni50', 'esrgan-anime', 'esrgan-anime-x2', 'esrgan-x4plus', 'esrgan-x2plus', 'rife-4.26')


# --- bookkeeping (tested without a GPU) --------------------------------------------------------------------------------
class Budget:
    def __init__(self, seconds: float = BUDGET_S, clock=time.monotonic):
        self._clock, self._start, self._total = clock, clock(), seconds

    def left(self) -> float:
        return max(0.0, self._total - (self._clock() - self._start))

    def allow(self, stages_left: int) -> float:
        """An equal share of what is left for each stage still to run."""
        return self.left() / max(1, stages_left)

    def exhausted(self) -> bool:
        return self.left() <= 0


def settings_from_env(env=None) -> dict:
    """ZYNK_BENCH_MODELS (comma list), ZYNK_BENCH_FRAMES (default 60), ZYNK_BENCH_1080=1 adds the 1080p case."""
    env = os.environ if env is None else env
    raw = env.get('ZYNK_BENCH_MODELS', '')
    models = [m.strip() for m in raw.split(',') if m.strip() in MODELS] if raw.strip() else list(DEFAULT_MODELS)
    try:
        frames = max(1, min(600, int(env.get('ZYNK_BENCH_FRAMES', FRAMES))))
    except ValueError:
        frames = FRAMES
    return {'models': models or list(DEFAULT_MODELS), 'frames': frames, 'cases': CASES if env.get('ZYNK_BENCH_1080') == '1' else CASES[:1]}


def cases_for(model: str, cases=CASES) -> tuple:
    """The native x2 net is timed at 1080x1920 to 2x; every x4 net at the cases chosen (540x960 to 4x unless ZYNK_BENCH_1080=1)."""
    return tuple(c for c in CASES if c[0] == '1080x1920') if model.partition(':')[0] in X2_MODELS else tuple(cases)


def frames_for(allowed_s: float, per_frame_s: float, wanted: int = 120) -> int:
    """How many frames fit in the time allowed (at most `wanted`; 0 means not even one)."""
    if per_frame_s <= 0:
        return wanted
    return max(0, min(wanted, int(allowed_s / per_frame_s + 1e-9)))


def accept(psnr_db) -> bool:
    return psnr_db is not None and psnr_db >= trt.MIN_PSNR_DB


def accept_both(vs_torch, vs_fp32) -> bool:
    """The engine must match tuned PyTorch AND the fp32 reference (when one could be taken) to MIN_PSNR_DB."""
    return accept(vs_torch) and (vs_fp32 is None or accept(vs_fp32))


def label(model: str, variant: str = '') -> str:
    return f'{model}+{variant}' if variant else model


def measured_speedups(rows: list[dict]) -> dict:
    """model -> the slowest speedup over its cases, only for models whose every row was accepted and really faster."""
    by: dict[str, list] = {}
    for r in rows:
        if r.get('variant'):
            continue  # the blended variant shares its model's speedup
        by.setdefault(r['model'], []).append(r)
    out = {}
    for model, rs in by.items():
        if all(r['accepted'] and r.get('speedup') for r in rs):
            slowest = min(r['speedup'] for r in rs)
            if slowest > 1.0:
                out[model] = round(slowest, 2)
    return out


MAX_LINE = 5800  # the final line must stay under 6000 characters so a pasted log keeps it whole


def step(text: str) -> None:
    """One progress line, so someone watching the cell can see where the bench is."""
    print('ZYNK_BENCH_STEP ' + ' '.join(str(text).split()), flush=True)


def _dump(result: dict) -> str:
    return 'ZYNK_BENCH ' + json.dumps(result, separators=(',', ':'), sort_keys=True)


def json_line(result: dict) -> str:
    """One line, prefix + compact JSON. If it is over MAX_LINE the free text is cut first, then the least useful parts are
    dropped; the rows (the measurements) and measured speedups are kept to the end."""
    line = _dump(result)
    if len(line) <= MAX_LINE:
        return line
    r = json.loads(json.dumps(result))
    for cut in (120, 60, 30):
        for x in r.get('rows', []):
            if 'note' in x:
                x['note'] = str(x['note'])[:cut]
        for x in r.get('builds', []):
            for k in ('why', 'source'):
                if k in x and x[k] is not None:
                    x[k] = str(x[k])[:cut]
        if 'error' in r:
            r['error'] = str(r['error'])[:cut * 2]
        if len(_dump(r)) <= MAX_LINE:
            return _dump(r)
    for x in r.get('rows', []):
        x.pop('top', None)  # the least important: the per-op profile
    if len(_dump(r)) <= MAX_LINE:
        return _dump(r)
    keep = ('python', 'driver', 'cuda', 'torch', 'tensorrt', 'gpu', 'compute_capability')
    if 'versions' in r:
        r['versions'] = {k: str(v)[:40] for k, v in r['versions'].items() if k in keep}
    for x in r.get('rows', []):
        x['note'] = str(x.get('note', ''))[:20]
    if len(_dump(r)) > MAX_LINE:
        r['builds'] = [{k: x[k] for k in ('model', 'seconds', 'ok') if k in x} for x in r.get('builds', [])]
    if len(_dump(r)) > MAX_LINE:
        r['truncated'] = True
        while len(_dump(r)) > MAX_LINE and r.get('builds'):
            r['builds'].pop()
    return _dump(r)


def _f(v, spec='.1f', none='-'):
    return none if v is None else format(v, spec)


def table(rows: list[dict]) -> str:
    head = f'{"model":30} {"case":16} {"frames":>6} {"torch fps":>9} {"trt fps":>8} {"speedup":>8} {"psnr dB":>8} {"torch MB":>8} {"trt MB":>7}  status'
    lines = [head, '-' * len(head)]
    for r in rows:
        status = 'ok' if r['accepted'] else ('skipped' if str(r.get('note', '')).startswith('skipped') else 'FAILED')
        sp = '-' if r.get('speedup') is None else f'{r["speedup"]:.2f}x'
        lines.append(f'{label(r["model"], r.get("variant", "")):30} {r["case"]:16} {r["frames"]:>6} {_f(r.get("torch_fps")):>9} {_f(r.get("trt_fps")):>8} '
                     f'{sp:>8} {_f(r.get("psnr_db")):>8} {_f(r.get("torch_peak_mb"), ".0f"):>8} {_f(r.get("trt_peak_mb"), ".0f"):>7}  {status}'
                     + (f' ({r["note"]})' if r.get('note') else ''))
    return '\n'.join(lines)


def breakdown(rows: list[dict]) -> str:
    """Where a frame's time goes, per row and path (ms per frame: up = host to GPU, net = the model, post = blend and sharpen,
    dl = to 8 bit and back to the host), then the biggest GPU operations of the PyTorch path."""
    lines = []
    for r in rows:
        if not (r.get('ms_t') or r.get('ms_r')):
            continue
        lines.append(f'{label(r["model"], r.get("variant", ""))} {r["case"]}')
        for name, key in (('torch', 'ms_t'), ('trt', 'ms_r')):
            if r.get(key):
                lines.append(f'  {name:5} ' + '  '.join(f'{k} {v:.1f}' for k, v in r[key].items()) + f'  (sum {sum(r[key].values()):.1f} ms)')
        if r.get('top'):
            lines.append('  top ops (torch): ' + ', '.join(f'{n} {pct}%' for n, pct in r['top']))
    return '\n'.join(lines)


def failure_row(model: str, note: str) -> dict:
    return dict(model=model.split(':')[0], variant=model.split(':')[1] if ':' in model else '', case='-', frames=0, torch_fps=None, trt_fps=None,
                speedup=None, torch_peak_mb=None, trt_peak_mb=None, psnr_db=None, accepted=False, note=note)


def run_all(models, ctx, run_model, budget: Budget):
    rows, builds = [], []
    for i, model in enumerate(models):
        if budget.exhausted():
            rows.append(failure_row(model, 'skipped: the 25 minute budget was used up'))
            continue
        try:
            got, build = run_model(model, ctx)
            rows.extend(got)
            builds.append(build)
        except Exception as e:  # a model that cannot be measured must not stop the others
            step(f'{model}: FAILED {type(e).__name__}')
            rows.append(failure_row(model, f'{type(e).__name__}: {str(e)[:160]}'))
            builds.append({'model': model, 'seconds': None, 'ok': False})
        for r in rows[-3:]:
            print(table([r]).splitlines()[-1], flush=True)
    return rows, builds


def export_engines(root: Path, out: Path, env: trt.Env, rows: list[dict], release: str = 'engines-v1') -> list[Path]:
    """Copies the engines whose every row was accepted into `out` and writes the engines.json that goes with them."""
    root, out = Path(root), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    good: dict[tuple, bool] = {}
    for r in rows:
        if not r['model'].startswith('esrgan-'):
            continue  # only the upscalers have engines in production
        k = (r['model'], r.get('tag', r.get('variant', '')))
        good[k] = good.get(k, True) and bool(r['accepted'])
    engines, files = {}, []
    for (model, variant), ok in sorted(good.items()):
        key = trt.engine_key(model, env, variant)
        src = root / f'{key}.engine'
        if not ok or not src.exists():
            continue
        dst = out / src.name
        shutil.copyfile(src, dst)
        engines[key] = {'file': dst.name, 'sha256': trt.sha256_file(dst), 'bytes': dst.stat().st_size}
        files.append(dst)
    manifest = out / 'engines.json'
    manifest.write_text(json.dumps({'format': 1, 'release': release, 'engines': engines, 'measured': measured_speedups(rows)}, indent=1) + '\n',
                        encoding='utf-8', newline='\n')
    return files + [manifest]


def versions(run=subprocess.run) -> dict:
    v = {'python': platform.python_version(), 'platform': platform.platform()}
    try:
        v['driver'] = run(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'], capture_output=True, text=True,
                          timeout=30).stdout.strip().splitlines()[0]
    except Exception:
        v['driver'] = 'unknown'
    try:
        v['tensorrt'] = getattr(trt.load_tensorrt(), '__version__', 'unknown')  # installed as tensorrt or as tensorrt_bindings
    except Exception:
        v['tensorrt'] = 'not installed'
    for name, mod in (('torch', 'torch'), ('numpy', 'numpy'), ('spandrel', 'spandrel')):
        try:
            v[name] = getattr(__import__(mod), '__version__', 'unknown')
        except Exception:
            v[name] = 'not installed'
    try:
        import torch
        v['cuda'] = torch.version.cuda
        v['cudnn'] = str(torch.backends.cudnn.version())
        p = torch.cuda.get_device_properties(0)
        v['gpu'], v['compute_capability'], v['gpu_memory_mb'] = p.name, f'{p.major}.{p.minor}', round(p.total_memory / 2 ** 20)
    except Exception:
        pass
    return v


def have_cuda() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


# --- the GPU work (measured on a T4, not testable here) ------------------------------------------------------------------
class Ctx:
    def __init__(self, torch_nets, trt_nets, env, budget, stages, ref_nets=None, frames=FRAMES, cases=CASES[:1]):
        self.torch_nets, self.trt_nets, self.env, self.budget, self.stages_left = torch_nets, trt_nets, env, budget, stages
        self.ref_nets, self.frames, self.cases = ref_nets, frames, cases


def make_frames(w: int, h: int, n: int):
    """Deterministic frames with edges, smooth areas and noise, drifting a little from frame to frame."""
    import numpy as np
    rng = np.random.default_rng(3)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 90 + 60 * np.sin(x / 37.0) * np.cos(y / 53.0) + 40 * ((x // 64 + y // 64) % 2) + rng.normal(0, 6, (h, w)).astype(np.float32)
    base = np.clip(np.stack([base, base * 0.9 + 12 * np.sin(y / 29.0), base * 0.8 + 20], axis=2), 0, 255).astype(np.uint8)
    for i in range(n):
        yield np.ascontiguousarray(np.roll(base, 3 * (i % 8), axis=1))


def _device_used_mb() -> float:
    import torch
    free, total = torch.cuda.mem_get_info()
    return (total - free) / 2 ** 20


def _time_path(make_up, w: int, h: int, allowed_s: float, wanted: int, fixed: bool = False):
    """Warm up, then time `wanted` frames (fewer if the time allowed runs out, unless fixed). Returns (fps, memory held in MB,
    frames timed, sample outputs). Frames are made outside the clock: the net and the copy back are what is measured."""
    import gc
    import torch
    from .gpu import TileState
    gc.collect()
    torch.cuda.empty_cache()
    base = _device_used_mb()
    up = make_up()
    tiles = TileState()
    each = []
    frames = make_frames(w, h, 3 + 8)
    for _ in range(3):  # cudnn picks its kernels on the first frames
        f = next(frames)
        t0 = time.perf_counter()
        tiles.run(lambda t: up(f, t))
        torch.cuda.synchronize()
        each.append(time.perf_counter() - t0)
    n = wanted if fixed else frames_for(allowed_s, sum(each[1:]) / 2, wanted)
    if n == 0:
        return None, None, 0, []
    pool = list(frames)
    picks, outs, spent = {0, n // 2, n - 1}, [], 0.0
    for i in range(n):
        f = pool[i % len(pool)]
        t0 = time.perf_counter()
        out = tiles.run(lambda t: up(f, t))
        spent += time.perf_counter() - t0
        if i in picks:
            outs.append(out.copy())
    torch.cuda.synchronize()
    held = _device_used_mb() - base
    return n / spent, max(0.0, held), n, outs


def _profile(nets, make_up, w: int, h: int, frames: int = 8, ops: bool = False):
    """Where one frame's time goes on this path: ms per stage (host to GPU, model, blend and sharpen, 8 bit back to the host), and
    optionally the biggest GPU operations. Separate from the fps timing, so the clock's synchronising never slows that."""
    import torch
    from .gpu import TileState
    from .nets.prof import StageClock, top_ops
    up, tiles = make_up(), TileState()
    pool = list(make_frames(w, h, frames + 3))
    tiles.run(lambda t: up(pool[0], t))
    torch.cuda.synchronize()
    nets.prof = StageClock(sync=torch.cuda.synchronize)
    try:
        for f in pool[1:frames + 1]:
            tiles.run(lambda t: up(f, t))
        ms = nets.prof.ms_per_frame()
    finally:
        nets.prof = None
    top = None
    if ops:
        try:
            from torch.profiler import ProfilerActivity, profile
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as pr:
                for f in pool[:3]:
                    tiles.run(lambda t: up(f, t))
                torch.cuda.synchronize()
            rows = []
            for e in pr.key_averages():
                t = getattr(e, 'self_device_time_total', None)
                if t is None:
                    t = getattr(e, 'self_cuda_time_total', 0)
                if t:
                    rows.append((e.key, float(t)))
            top = [list(x) for x in top_ops(rows, 5)]
        except Exception as e:
            top = [[f'profiler failed: {type(e).__name__}', 0.0]]
    return ms, top


def _reference_frame(ctx: Ctx, key: str, noise: int, w: int, h: int, index: int):
    """The same frame through the fp32 net (the exact reference), or None if fp32 does not fit or fails."""
    if ctx.ref_nets is None:
        return None
    from .gpu import TileState
    try:
        frame = list(make_frames(w, h, index + 1))[index]
        up = ctx.ref_nets.upscaler(key, 45, 0, 0, noise)
        out = TileState().run(lambda t: up(frame, t))
        ctx.ref_nets.release()
        return out
    except Exception:
        return None


def run_upscaler(model_variant: str, ctx: Ctx):
    import numpy as np
    import torch
    model, _, variant = model_variant.partition(':')
    noise = int(variant[3:]) if variant.startswith('dni') else 0
    key = KEYS[model]
    rows = []
    step(f'{model_variant}: building the engine')
    t0 = time.perf_counter()
    ctx.trt_nets.upscaler(key, 45, 0, 0, noise)  # builds (or loads) the engine: this is the build time
    build_s = time.perf_counter() - t0
    store = ctx.trt_nets._store
    used = ctx.trt_nets.accel_status()['accel']['crisp'] == 'tensorrt'
    build = {'model': model_variant, 'seconds': round(build_s, 1), 'ok': used, 'source': getattr(store, 'source', None),
             'why': None if used else getattr(store, 'reason', '') or 'TensorRT was not used'}
    print(f'[{model_variant}] engine {"ready" if used else "NOT used"} after {build_s:.0f}s ({build["source"]}){"" if used else ": " + str(build["why"])}', flush=True)
    runner = ctx.trt_nets._loaded.get(f'trt:{model}:{variant}') if used else None
    tag = getattr(runner, 'tag', None) if runner else None
    for case, w, h, factor in cases_for(model, ctx.cases):
        step(f'{model_variant}: {case} on PyTorch then TensorRT')
        share = ctx.budget.allow(ctx.stages_left) / 2
        ctx.stages_left -= 1
        torch_fps, torch_mb, n, a = _time_path(lambda: ctx.torch_nets.upscaler(key, 45, 0, 0, noise), w, h, share, ctx.frames)
        ctx.torch_nets.release()
        row = dict(model=model, variant=variant, case=f'{case}->{factor}x', frames=n, torch_fps=torch_fps, trt_fps=None, speedup=None,
                   torch_peak_mb=torch_mb, trt_peak_mb=None, psnr_db=None, accepted=False, note='', tag=tag)
        try:
            step(f'{model_variant}: {case} where the time goes (PyTorch)')
            row['ms_t'], row['top'] = _profile(ctx.torch_nets, lambda: ctx.torch_nets.upscaler(key, 45, 0, 0, noise), w, h, ops=True)
            ctx.torch_nets.release()
        except Exception as e:
            row['note'] = f'profile failed: {type(e).__name__}'
        if not used:
            row['note'] = f'engine not used: {build["why"]}'
        elif n == 0:
            row['note'] = 'skipped: no time left'
        else:
            trt_fps, trt_mb, n2, b = _time_path(lambda: ctx.trt_nets.upscaler(key, 45, 0, 0, noise), w, h, share, n, fixed=True)
            ctx.trt_nets.release()
            row['trt_fps'], row['trt_peak_mb'] = trt_fps, trt_mb
            if trt_fps and torch_fps:
                row['speedup'] = round(trt_fps / torch_fps, 3)
            pairs = list(zip(a, b))
            if pairs:
                row['psnr_db'] = round(min(trt.psnr(x, y) for x, y in pairs), 2)
            ref = _reference_frame(ctx, key, noise, w, h, 3)  # the first timed frame is the 4th made (3 warm-up frames come first)
            p32 = round(trt.psnr(b[0], ref), 2) if ref is not None and b else None
            row['p32'] = p32
            row['accepted'] = accept_both(row['psnr_db'], p32)
            if not row['accepted']:
                row['note'] = f'rejected: PSNR {row["psnr_db"]} dB vs PyTorch, {p32} dB vs fp32; both need {trt.MIN_PSNR_DB}'
            try:
                step(f'{model_variant}: {case} where the time goes (TensorRT)')
                row['ms_r'], _ = _profile(ctx.trt_nets, lambda: ctx.trt_nets.upscaler(key, 45, 0, 0, noise), w, h)
                ctx.trt_nets.release()
            except Exception as e:
                row['note'] = (row['note'] + f' profile failed: {type(e).__name__}').strip()
        rows.append(row)
    return rows, build


def run_rife(ctx: Ctx):
    """RIFE through TensorRT as an experiment: its GridSample layers are a known slow spot in TensorRT 10, so this only
    measures. Production keeps RIFE on PyTorch unless this shows TensorRT clearly ahead (and the PSNR gate passes)."""
    import math
    import torch
    import torch.nn.functional as F
    nets = ctx.torch_nets
    nets.set_precision('fast')
    fn = nets.interpolator('rife')
    net = nets._loaded['rife']
    rows, build = [], {'model': 'rife-4.26', 'seconds': None, 'ok': False}
    for case, w, h, _ in ctx.cases:
        if ctx.budget.exhausted():
            rows.append(failure_row('rife-4.26', 'skipped: the 25 minute budget was used up'))
            break
        pw, ph = math.ceil(w / 64) * 64, math.ceil(h / 64) * 64
        div = torch.tensor([(pw - 1.0) / 2.0, (ph - 1.0) / 2.0], device='cuda')
        gx = torch.linspace(-1.0, 1.0, pw, device='cuda').view(1, 1, 1, pw).expand(-1, -1, ph, -1)
        gy = torch.linspace(-1.0, 1.0, ph, device='cuda').view(1, 1, ph, 1).expand(-1, -1, -1, pw)
        grid = torch.cat([gx, gy], 1)

        class Step(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.net = net

            def forward(self, x0, x1, t):
                ts = t.view(1, 1, 1, 1).expand(1, 1, ph, pw)
                return self.net(x0, x1, ts, div, grid, self.net.encode(x0), self.net.encode(x1))
        frames = list(make_frames(w, h, 8))
        a, b = frames[0], frames[1]
        x0 = F.pad(nets._to_tensor(a), (0, pw - w, 0, ph - h))
        x1 = F.pad(nets._to_tensor(b), (0, pw - w, 0, ph - h))
        t = torch.full((1,), 0.5, dtype=torch.float16, device='cuda')
        eng = Path(CACHE) / f'rife-{pw}x{ph}.engine'
        t0 = time.perf_counter()
        import tempfile
        with tempfile.TemporaryDirectory(dir=str(CACHE)) as d:
            trt.export_onnx(Step().half().cuda().eval(), Path(d) / 'rife.onnx', example=(x0, x1, t))
            trt.build_engine(Path(d) / 'rife.onnx', eng, lambda pct: None)
        build = {'model': 'rife-4.26', 'seconds': round(time.perf_counter() - t0, 1), 'ok': True}
        runner = trt.TrtRunner(eng, tile=None)
        n = 30  # RIFE is only an experiment here

        def clock(call):
            call()
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            for _ in range(n):
                out = call()
            torch.cuda.synchronize()
            return n / (time.perf_counter() - t1), out
        torch_fps, ref = clock(lambda: fn(a, b, 0.5))
        trt_fps, got = clock(lambda: nets._to_frame(runner(x0, x1, t)[:, :, :h, :w]))
        score = round(trt.psnr(ref, got), 2)
        rows.append(dict(model='rife-4.26', variant='', case=f'{case} interpolate', frames=n, torch_fps=torch_fps, trt_fps=trt_fps,
                         speedup=round(trt_fps / torch_fps, 3), torch_peak_mb=None, trt_peak_mb=None, psnr_db=score, accepted=accept(score),
                         note='experiment: production keeps RIFE on PyTorch unless TensorRT is clearly ahead'))
    return rows, build


def main(argv=None) -> int:
    step('start')
    ap = argparse.ArgumentParser(description='ZYNK Studio T4 proof')
    ap.add_argument('--budget', type=int, default=BUDGET_S, help='seconds before it stops starting new work')
    ap.add_argument('--export', default=str(EXPORT_DIR))
    cfg = settings_from_env()
    ap.add_argument('--models', default=','.join(cfg['models']))
    a = ap.parse_args(argv)
    if not have_cuda():
        step('no GPU found')
        print('No GPU found. Pick Runtime, Change runtime type, T4 GPU, then run again.', flush=True)
        return 2
    budget = Budget(a.budget)
    step('reading versions')
    v = versions()
    print('Versions:', json.dumps(v, indent=1), flush=True)
    from .nets.cuda import CudaNets
    CACHE.mkdir(parents=True, exist_ok=True)
    step('installing the pinned TensorRT and the ONNX exporter (a few minutes the first time)')
    print('Installing the pinned TensorRT (a 3.8 to 4.4 GB download; a few minutes the first time)...', flush=True)
    trt_nets = CudaNets(CACHE, use_trt=True)
    trt_nets.set_precision('fast')
    t0 = time.perf_counter()
    trt_nets.prepare_trt()
    if trt_nets._trt_state != 'ready':
        print(f'FAILED: TensorRT is not available: {trt_nets._trt_why}', flush=True)
        print(json_line({'versions': v, 'rows': [], 'builds': [], 'error': trt_nets._trt_why}), flush=True)
        return 3
    v = versions()
    step(f'TensorRT {v["tensorrt"]} ready')
    print(f'TensorRT {v["tensorrt"]} ready after {time.perf_counter() - t0:.0f}s', flush=True)
    torch_nets = CudaNets(CACHE, use_trt=False)
    torch_nets.set_precision('fast')
    ref_nets = CudaNets(CACHE, use_trt=False)
    ref_nets.set_precision('best')  # fp32: the exact reference the engines are also compared with
    wanted = [m for m in a.models.split(',') if m in MODELS]
    models = [m for m in wanted if m != 'rife-4.26']
    ctx = Ctx(torch_nets, trt_nets, trt.detect_env(), budget, stages=sum(len(cases_for(m, cfg['cases'])) for m in models) + 1, ref_nets=ref_nets,
              frames=cfg['frames'], cases=cfg['cases'])
    step(f'measuring {len(models)} models, {cfg["frames"]} frames each')
    rows, builds = run_all(models, ctx, run_upscaler, budget)
    if 'rife-4.26' in wanted:
        step('measuring RIFE (experiment)')
        try:
            r, b = run_rife(ctx)
            rows += r
            builds.append(b)
        except Exception as e:
            rows.append(failure_row('rife-4.26', f'{type(e).__name__}: {str(e)[:160]}'))
    print('\n' + table(rows), flush=True)
    print('\nWhere the time goes (ms per frame):\n' + breakdown(rows), flush=True)
    step('exporting the accepted engines')
    files = export_engines(trt_nets._store.root, Path(a.export), ctx.env, rows)
    print(f'\nExported {len([f for f in files if f.suffix == ".engine"])} engine(s) and engines.json to {a.export}', flush=True)
    print(json_line({'versions': v, 'rows': rows, 'builds': builds, 'measured': measured_speedups(rows),
                     'seconds': round(a.budget - budget.left(), 1)}), flush=True)
    return 0 if any(r['accepted'] for r in rows) else 1


if __name__ == '__main__':
    sys.exit(main())
