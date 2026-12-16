"""Apollo 8 / Chronos 2 — the decrypted Topaz frame interpolation ONNX models on ONNX Runtime.

Chronos takes two frames plus a time t in [0,1] (a 7-channel input: frame A, frame B, t) and returns the frame at t.
Apollo takes four consecutive frames (prev, cur, next, next2) and returns 8 sub-frames at t = (k+1)/8 between the two
middle frames; a requested t maps to block round(8t)-1. Both run tiled with 64 px overlap and triangle blending."""
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..jobs import JobError
from ..media import read_frames
from ..settings import MAX_FPS, out_frame_count, resolve_fps
from .common import Cancelled, _writer, read_step, run_tool, save_step
from .onnx_common import blend_window, pad_to_tile, sessions, tile_starts

OVERLAP = 64
CH_TH, CH_TW = 256, 352    # Chronos tile (H, W)
AP_TH, AP_TW = 384, 480    # Apollo tile (H, W)


def motion_tiles(model: str, w: int, h: int) -> int:
    if model == 'apollo':
        return len(tile_starts(max(h, AP_TH), AP_TH, OVERLAP)) * len(tile_starts(max(w, AP_TW), AP_TW, OVERLAP))
    return len(tile_starts(max(h, CH_TH), CH_TH, OVERLAP)) * len(tile_starts(max(w, CH_TW), CH_TW, OVERLAP))


class ChronosInterpolator:
    def __init__(self, sess):
        self.sessions = sess if isinstance(sess, (list, tuple)) else [sess]
        self.input = self.sessions[0].get_inputs()[0].name
        self.weight = blend_window(CH_TH, CH_TW, 1)

    def interp(self, f0: np.ndarray, f1: np.ndarray, t: float) -> np.ndarray:
        a, h, w = pad_to_tile(f0.astype(np.float32) * (1.0 / 255.0), CH_TH, CH_TW)
        b, _, _ = pad_to_tile(f1.astype(np.float32) * (1.0 / 255.0), CH_TH, CH_TW)
        ys = tile_starts(a.shape[0], CH_TH, OVERLAP)
        xs = tile_starts(a.shape[1], CH_TW, OVERLAP)
        tchan = np.full((CH_TH, CH_TW, 1), float(t), dtype=np.float16)
        tiles = [(y0, x0) for y0 in ys for x0 in xs]
        n = len(self.sessions)

        def work(item):
            idx, (y0, x0) = item
            x = np.empty((1, CH_TH, CH_TW, 7), dtype=np.float16)
            x[0, :, :, 0:3] = a[y0:y0 + CH_TH, x0:x0 + CH_TW].astype(np.float16)
            x[0, :, :, 3:6] = b[y0:y0 + CH_TH, x0:x0 + CH_TW].astype(np.float16)
            x[0, :, :, 6:7] = tchan
            y = self.sessions[idx % n].run(None, {self.input: x})[0][0].astype(np.float32)
            return y0, x0, y

        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(work, list(enumerate(tiles))))
        acc = np.zeros((a.shape[0], a.shape[1], 3), dtype=np.float32)
        wsum = np.zeros((a.shape[0], a.shape[1], 1), dtype=np.float32)
        for y0, x0, y in results:
            acc[y0:y0 + CH_TH, x0:x0 + CH_TW] += np.clip(y, 0.0, 1.0) * self.weight
            wsum[y0:y0 + CH_TH, x0:x0 + CH_TW] += self.weight
        out = acc[:h, :w] / np.maximum(wsum[:h, :w], 1e-6)
        return (np.clip(out, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


class ApolloInterpolator:
    def __init__(self, sess):
        self.sessions = sess if isinstance(sess, (list, tuple)) else [sess]
        self.weight = blend_window(AP_TH, AP_TW, 1)

    def interp_blocks(self, window: list, ts: list) -> dict:
        """window = [prev, cur, next, next2] uint8 frames; ts = requested times in (0,1). Returns {t: uint8 frame}."""
        frames = []
        h = w = 0
        for fr in window:
            p, h, w = pad_to_tile(fr.astype(np.float32) * (1.0 / 255.0), AP_TH, AP_TW)
            frames.append(p)
        ph, pw = frames[0].shape[0], frames[0].shape[1]
        blocks = {}
        for t in ts:
            k = int(round(8.0 * float(t))) - 1
            blocks[t] = max(0, min(7, k))
        ks = sorted(set(blocks.values()))
        ys = tile_starts(ph, AP_TH, OVERLAP)
        xs = tile_starts(pw, AP_TW, OVERLAP)
        tiles = [(y0, x0) for y0 in ys for x0 in xs]
        n = len(self.sessions)

        def work(item):
            idx, (y0, x0) = item
            feed = {}
            for i in range(4):
                feed[f'in{i}'] = frames[i][y0:y0 + AP_TH, x0:x0 + AP_TW][None].astype(np.float16)
            out = self.sessions[idx % n].run(None, feed)[0][0]
            return y0, x0, out

        with ThreadPoolExecutor(max_workers=n) as pool:
            results = list(pool.map(work, list(enumerate(tiles))))
        acc = {k: np.zeros((ph, pw, 3), dtype=np.float32) for k in ks}
        wsum = np.zeros((ph, pw, 1), dtype=np.float32)
        for y0, x0, out in results:
            for k in ks:
                part = np.clip(out[:, :, 3 * k:3 * k + 3].astype(np.float32), 0.0, 1.0)
                acc[k][y0:y0 + AP_TH, x0:x0 + AP_TW] += part * self.weight
            wsum[y0:y0 + AP_TH, x0:x0 + AP_TW] += self.weight
        result = {}
        for t, k in blocks.items():
            fr = acc[k][:h, :w] / np.maximum(wsum[:h, :w], 1e-6)
            result[t] = (np.clip(fr, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        return result


class FrameStore:
    """Sequential source-frame access with a tiny look-back window (for prev/next context)."""

    def __init__(self, it):
        self.it = it
        self.start = 0
        self.buf: list = []
        self.ended = False

    def _pull(self, i: int) -> None:
        while not self.ended and self.start + len(self.buf) <= i:
            try:
                self.buf.append(next(self.it))
            except StopIteration:
                self.ended = True
                break

    def get(self, i: int):
        if i < 0:
            i = 0
        self._pull(i)
        if not self.buf:
            return None
        j = min(max(0, i - self.start), len(self.buf) - 1)
        return self.buf[j]

    def drop_before(self, i: int) -> None:
        k = i - self.start
        if k > 0 and k <= len(self.buf):
            del self.buf[:k]
            self.start += k


def run_motion(job, progress, nets):
    s = job.settings
    if s.fps == 'keep' and int(s.slowmo or 1) == 1:
        raise JobError('Nothing to change: pick a higher frame rate or slow motion.')

    def body(ws):
        info = read_step(job, progress)
        if info.image:
            raise JobError('Apollo and Chronos work on videos.')
        target = resolve_fps(s.fps, info.fps)
        out_fps = min(target or info.fps, MAX_FPS)
        slowmo = int(s.slowmo or 1)
        rate = out_fps * slowmo
        n_src = max(1, int(info.frames or 1))
        n_out = out_frame_count(n_src, info.fps, out_fps, slowmo)
        key = s.model  # 'apollo' | 'chronos'
        title = 'Apollo 8' if key == 'apollo' else 'Chronos 2'
        progress.busy(f'Preparing the {title} model…')
        sess = sessions(nets.cache, key, progress)
        progress.busy('')
        provider = ', '.join(sess[0].get_providers()) if sess else 'none'
        progress.note(f'{title} loaded on {provider} · {len(sess)} ONNX sessions')
        engine = ApolloInterpolator(sess) if key == 'apollo' else ChronosInterpolator(sess)

        plan: list = []
        need: dict = {}
        for k in range(n_out):
            pos = round(k * info.fps / rate, 6)
            idx = int(pos)
            t = pos - idx
            if t < 1e-3 or idx >= n_src - 1:
                plan.append((min(idx, n_src - 1), 0.0))
                continue
            t_key = round(t, 4)
            plan.append((idx, t_key))
            need.setdefault(idx, set()).add(t_key)

        progress.step('Smoothing motion', n_out)
        writer = _writer(ws.tmp(), info.w, info.h, out_fps, progress, last=True, export=s.export)
        source = read_frames(job.input, info)
        store = FrameStore(source)
        cur_idx = None
        cur_map: dict = {}
        try:
            for idx, t in plan:
                if progress.cancelled:
                    raise Cancelled()
                if t == 0.0:
                    frame = store.get(idx)
                    if frame is None:
                        raise JobError('This video has no frames.')
                else:
                    if idx != cur_idx:
                        store.drop_before(idx - 1 if key == 'apollo' else idx)
                        ts = sorted(need.get(idx, ()))
                        if key == 'apollo':
                            window = [store.get(idx + d) for d in (-1, 0, 1, 2)]
                            if any(fr is None for fr in window):
                                raise JobError('This video has no frames.')
                            cur_map = engine.interp_blocks(window, ts)
                        else:
                            f0 = store.get(idx)
                            f1 = store.get(idx + 1)
                            if f0 is None or f1 is None:
                                raise JobError('This video has no frames.')
                            cur_map = {tt: engine.interp(f0, f1, tt) for tt in ts}
                        cur_idx = idx
                    frame = cur_map.get(t)
                    if frame is None:
                        frame = store.get(idx)
                writer.write(frame)
                progress.tick()
            writer.close()
        except BaseException:
            writer.abort()
            raise
        finally:
            try:
                source.close()
            except Exception:
                pass
        return save_step(ws, writer.path, job, progress, s.export, stretch=slowmo if slowmo > 1 else 1.0)

    return run_tool(job, progress, body)
