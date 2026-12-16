"""Topaz Video AI engine (Linux beta): runs the user's own Topaz 'bin/ffmpeg' with the tvai_up / tvai_fi filters.

The Topaz files are NOT part of the ZYNK worker: the notebook installs them from the member's own .deb into
/root/.zynk-topaz and logs in with the member's own Topaz account (TVAI_MODEL_DIR points at its models folder)."""
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

from .. import encode as _encode
from ..jobs import JobError
from ..media import FrameWriter, mux, probe
from ..settings import MAX_FPS, SHORT_SIDE, out_frame_count, resolve_fps
from .common import Cancelled, read_step, run_tool

FI_MODEL = 'chr-2'
META_FILES = ('benchmarks.json', 'audio-codecs.json', 'video-encoders.json', 'model-recommendation-rules.json')
_LOGIN: dict = {'proc': None, 'log': None}


def topaz_dir() -> Path | None:
    raw = (os.environ.get('ZYNK_TOPAZ_DIR') or '').strip()
    if not raw:
        return None
    p = Path(raw)
    return p if (p / 'bin' / 'ffmpeg').is_file() else None


def models_dir(root: Path) -> Path:
    return Path(root) / 'models'


def _logged_in(root: Path) -> bool:
    md = models_dir(root)
    return any((md / n).is_file() for n in ('auth.json', 'auth.tpz'))


def catalog() -> list[dict]:
    root = topaz_dir()
    if root is None:
        return []
    out = []
    for jf in sorted(models_dir(root).glob('*.json')):
        if jf.name in META_FILES or jf.name.startswith('.'):
            continue
        try:
            j = json.loads(jf.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not isinstance(j, dict) or 'shortName' not in j or 'modelType' not in j:
            continue
        key = jf.stem
        label = str(j.get('displayName') or key)
        out.append({'id': key, 'label': f'{label} ({key})', 'kind': str(j.get('modelType') or '')})
    out.sort(key=lambda m: (m['kind'], str(m['id'])))
    return out


def status() -> dict:
    root = topaz_dir()
    if root is None:
        return {'available': False, 'models': [], 'default': '', 'loggedIn': False}
    models = catalog()
    # Only modelType 1 (upscale / enhance / HDR) can ride tvai_up; 2 is interpolation, 4/5 are stabilize.
    ups = [m for m in models if m['kind'] == '1']
    ids = {m['id'] for m in ups}
    default = 'prob-4' if 'prob-4' in ids else (ups[0]['id'] if ups else '')
    return {'available': bool(ups), 'models': ups, 'default': default, 'loggedIn': _logged_in(root)}


def _env(root: Path) -> dict:
    md = str(models_dir(root))
    env = os.environ.copy()
    env['TVAI_MODEL_DIR'] = md
    env['TVAI_MODEL_DATA_DIR'] = md
    env['LD_LIBRARY_PATH'] = str(root / 'lib') + (':' + env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    env.setdefault('HOME', '/root')
    return env


# ------------------------------------------------------------------ account login (OAuth on 127.0.0.1, driven from the page)
def _tail_login() -> str:
    try:
        return Path('/tmp/.zynk-topaz-login.log').read_text(errors='replace')[-900:]
    except Exception:
        return ''


def login_start() -> dict:
    root = topaz_dir()
    if root is None:
        raise JobError('Topaz engine is not installed in this session.')
    url_file = Path('/tmp/.zynk-topaz-login-url')
    proc = _LOGIN.get('proc')
    if proc is not None and proc.poll() is None and url_file.exists():
        return {'ok': True, 'url': url_file.read_text(encoding='utf-8').strip()}
    url_file.unlink(missing_ok=True)
    fake = Path('/tmp/.zynk-topaz-bin')
    fake.mkdir(parents=True, exist_ok=True)
    xo = fake / 'xdg-open'
    xo.write_text('#!/bin/sh\nprintf "%s" "$1" > /tmp/.zynk-topaz-login-url\n', encoding='utf-8')
    xo.chmod(0o755)
    env = _env(root)
    env['PATH'] = str(fake) + ':' + env.get('PATH', '')
    log = Path('/tmp/.zynk-topaz-login.log').open('wb')
    _LOGIN['log'] = log
    _LOGIN['proc'] = subprocess.Popen([str(root / 'bin' / 'login')], cwd=str(root / 'bin'), env=env,
                                      stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    for _ in range(80):
        if url_file.exists() and url_file.read_text(encoding='utf-8').strip():
            return {'ok': True, 'url': url_file.read_text(encoding='utf-8').strip()}
        if _LOGIN['proc'].poll() is not None:
            break
        time.sleep(0.25)
    return {'ok': False, 'error': 'login_no_url', 'log': _tail_login()}


def login_complete(redirect: str) -> dict:
    root = topaz_dir()
    if root is None:
        raise JobError('Topaz engine is not installed in this session.')
    import urllib.request
    raw = str(redirect or '').strip()
    m = re.search(r'https?://(?:127\.0\.0\.1|localhost)(?::\d+)?(?:/[^\s]*)?', raw)
    if not m:
        raise JobError('Paste the full link from the page that opened after you signed in (it starts with http://127.0.0.1).')
    try:
        with urllib.request.urlopen(m.group(0), timeout=20) as r:
            r.read()
    except Exception:
        pass  # the local login server may close the connection after answering
    proc = _LOGIN.get('proc')
    for _ in range(80):
        if _logged_in(root):
            break
        if proc is not None and proc.poll() is not None:
            break
        time.sleep(0.25)
    time.sleep(0.4)
    ok = _logged_in(root)
    return {'ok': ok, 'loggedIn': ok, 'log': _tail_login()}


# ------------------------------------------------------------------ rendering
def _even(n: float) -> int:
    return max(2, int(round(n)) // 2 * 2)


def _size_target(w: int, h: int, size: str) -> tuple[int, int]:
    short = min(w, h)
    want = SHORT_SIDE[size]
    if want == short:
        return _even(w), _even(h)
    f = want / short
    return _even(w * f), _even(h * f)


def _pump(args: list[str], env: dict, total_frames: int, progress) -> tuple[int, str]:
    """Runs one engine command, parses -progress pipe:1 for frame counts, keeps stderr in a temp file."""
    log = tempfile.TemporaryFile()
    proc = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=log, stdin=subprocess.DEVNULL, env=env,
                            text=True, encoding='utf-8', errors='replace', bufsize=1)
    started = time.time()
    last_frame = 0
    cur: dict[str, str] = {}
    try:
        cur_fps = 0.0
        for line in proc.stdout:
            if progress.cancelled:
                proc.kill()
                raise Cancelled()
            line = line.strip()
            if '=' not in line:
                continue
            k, v = line.split('=', 1)
            cur[k.strip()] = v.strip()
            if k.strip() != 'progress':
                continue
            try:
                frame = int(float(cur.get('frame', '0') or 0))
            except ValueError:
                frame = 0
            try:
                cur_fps = float(cur.get('fps', '0') or 0)
            except ValueError:
                cur_fps = 0.0
            if frame > last_frame:
                progress.tick(min(total_frames, frame) - last_frame if total_frames else frame - last_frame)
                last_frame = frame
                if total_frames:
                    left = max(0.0, total_frames - frame)
                    eta = int(left / cur_fps) if cur_fps > 0.05 else None
                    if eta is not None:
                        progress.busy(f'Topaz engine · {min(100, int(100 * frame / total_frames))}% · {cur_fps:.1f} fps · ETA {eta} s')
            cur = {}
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
    finally:
        try:
            proc.stdout.close()
        except Exception:
            pass
    log.seek(0)
    tail = log.read().decode('utf-8', errors='replace')[-1600:]
    log.close()
    return (proc.returncode if proc.returncode is not None else -1), tail


def _is_auth_error(text: str) -> bool:
    low = text.lower()
    return any(k in low for k in ('watermark', 'licens', 'not logged', 'auth token', 'unauthorized', 'login', 'expired'))


def _nvenc_ok(name: str, pix: str, root: Path) -> bool:
    try:
        r = subprocess.run([str(root / 'bin' / 'ffmpeg'), '-hide_banner', '-loglevel', 'error', '-f', 'lavfi', '-i',
                            'color=s=256x256:d=0.1', '-pix_fmt', pix, '-c:v', name, '-f', 'null', '-'],
                           capture_output=True, timeout=40, env=_env(root))
        return r.returncode == 0
    except Exception:
        return False


def _transcode(src: Path, dst: Path, big: bool) -> None:
    """Fallback when NVENC is not usable on the Colab GPU: re-encode the ProRes pass with the system ffmpeg."""
    if big:
        args = ['-c:v', 'libx265', '-crf', '20', '-preset', 'medium', '-x265-params', 'log-level=error', '-tag:v', 'hvc1']
    else:
        args = ['-c:v', 'libx264', '-crf', '17', '-preset', 'fast']
    r = subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(src), '-an', '-vf', 'format=yuv420p', *args,
                        '-movflags', '+faststart', str(dst)], capture_output=True, timeout=6 * 3600)
    if r.returncode != 0 or not dst.is_file():
        raise JobError('Topaz finished, but the final encode failed.')


def run_topaz(job, progress, nets):
    s = job.settings
    root = topaz_dir()
    if root is None:
        raise JobError('Topaz engine is not installed in this session.')

    def body(ws):
        info = read_step(job, progress)
        if info.image:
            raise JobError('Topaz works on videos.')
        w, h = info.w, info.h
        vf: list[str] = []
        if s.size != 'source':
            tw, th = _size_target(w, h, s.size)
            if (tw, th) != (_even(w), _even(h)):
                vf.append(f'tvai_up=model={s.model}:device=0:scale=1:w={tw}:h={th}')
                vf.append(f'scale={tw}:{th}:flags=lanczos')
            else:
                vf.append(f'tvai_up=model={s.model}:device=0:scale=1')
                tw, th = _even(w), _even(h)
        else:
            sc = int(s.scale)
            vf.append(f'tvai_up=model={s.model}:device=0:scale={sc}')
            tw, th = _even(w * sc), _even(h * sc)
        target = resolve_fps(s.fps, info.fps)
        out_fps = min(info.fps, float(MAX_FPS))
        slow = int(s.slowmo or 1)
        if (slow > 1 or target) and not (models_dir(root) / f'{FI_MODEL}.json').is_file():
            raise JobError('Frame generation needs the Chronos model (chr-2), which this Topaz build does not have.')
        if slow > 1:
            vf.append(f'tvai_fi=model={FI_MODEL}:slowmo={slow}:rdt=-0.001:device=0')
        elif target:
            vf.append(f'tvai_fi=model={FI_MODEL}:fps={target:g}:device=0')
            out_fps = target
        total = out_frame_count(info.frames, info.fps, out_fps, slow if slow > 1 else 1)
        progress.step('Topaz engine', total)
        big = tw > 4096 or th > 2304 or (tw * th) > (4096 * 2304)
        env = _env(root)
        ff = str(root / 'bin' / 'ffmpeg')
        base = [ff, '-hide_banner', '-nostdin', '-loglevel', 'warning', '-progress', 'pipe:1', '-nostats',
                '-i', str(job.input), '-map', '0:v:0', '-an', '-vf', ','.join(vf)]
        use_nv = min(tw, th) >= 256 and _nvenc_ok('hevc_nvenc' if big else 'h264_nvenc', 'yuv420p', root)
        if use_nv:
            enc = ['-c:v', 'hevc_nvenc' if big else 'h264_nvenc', '-preset', 'p5', '-rc', 'vbr', '-cq', '18', '-b:v', '0',
                   '-pix_fmt', 'yuv420p']
            if big:
                enc += ['-tag:v', 'hvc1']
            video = ws.tmp().with_suffix('.mp4')
            rc, tail = _pump([*base, *enc, '-movflags', '+faststart', '-y', str(video)], env, total, progress)
        else:
            pass_file = ws.tmp().with_suffix('.mov')
            rc, tail = _pump([*base, '-c:v', 'prores_ks', '-profile:v', '1', '-pix_fmt', 'yuv422p10le', '-y', str(pass_file)],
                             env, total, progress)
            video = None
            if rc == 0 and pass_file.is_file():
                progress.step('Encoding', total)
                video = ws.tmp().with_suffix('.mp4')
                _transcode(pass_file, video, big)
                progress.busy('')
        if rc != 0 or video is None or not video.is_file() or video.stat().st_size == 0:
            if _is_auth_error(tail):
                raise JobError('Topaz engine is not signed in or its licence is not active. Connect your Topaz account '
                               'in the Topaz tab, then start again.')
            raise JobError(f'Topaz engine stopped (exit code {rc}). ' + (tail.strip().splitlines()[-1] if tail.strip() else 'No output.'))
        progress.busy('')
        ext = _encode.container_ext(s.export, 'hevc' if big else 'h264')
        ws.final = ws.final.with_suffix(ext)
        progress.step('Saving', 1)
        out = mux(video, job.input, ws.final, s.export.keep_audio, stretch=slow if slow > 1 else 1.0)
        progress.tick()
        return out

    return run_tool(job, progress, body)
