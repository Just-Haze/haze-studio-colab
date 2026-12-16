"""Boost Fast: clean, upscale, fix faces, smooth motion. Boost Best swaps the upscaler for SeedVR2."""
from ..media import probe
from ..settings import SHORT_SIDE
from .common import Cancelled, encode_pass, finish_encode, fps_target, frame_pass, read_step, run_tool, save_step, smooth_pass
from .picture import restore_image, restore_video


def run_boost(job, progress, nets):
    s = job.settings

    def body(ws):
        info = read_step(job, progress)
        if info.image:
            if s.speed == 'best':
                progress.note('Photos use Fast.')
            return restore_image(ws, job, info, progress, nets, s)
        target = fps_target(s.fps, info.fps)
        if s.fps != 'keep' and target is None:
            progress.note(f'Already {round(info.fps)}fps')
        if s.speed == 'best':
            return best(ws, info, target)
        video, info = restore_video(ws, job, info, progress, nets, s, last=target is None, export=s.export)
        if target is not None:
            video = smooth_pass(video, ws.tmp(), info, target, progress, nets, 'rife', last=True, export=s.export)
        video = finish_encode(ws, video, job, info, progress, s.export)
        return save_step(ws, video, job, progress, s.export)

    def best(ws, info, target):
        # SeedVR2 restores the whole picture (faces and noise included), so Cleaning and Fixing faces are skipped.
        src = job.input
        if info.hdr or info.vfr or info.rotation:
            # SeedVR2 reads with OpenCV: no tone-mapping, rotation or constant rate. Hand it a clean SDR copy.
            src = frame_pass(src, ws.tmp(), info, progress, 'Preparing', lambda f: f, last=False)
        progress.step('Upscaling', 0)
        restore = nets.video_restorer()
        try:
            video = restore(src, ws.tmp(), SHORT_SIDE[s.size], lambda: progress.cancelled)
        finally:
            nets.release()
        if progress.cancelled or video is None:
            raise Cancelled()
        progress.tick()
        # SeedVR2's command line writes its own encode; one more pass applies the Export choices and our colour tags.
        if target is not None:
            video = smooth_pass(video, ws.tmp(), probe(video), target, progress, nets, 'rife', last=True, export=s.export)
        else:
            video = encode_pass(ws, video, probe(video), progress, s.export)
        return save_step(ws, video, job, progress, s.export)

    return run_tool(job, progress, body)
