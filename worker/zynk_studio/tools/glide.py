from .common import finish_encode, fps_target, read_step, run_tool, save_step, smooth_pass


def run_glide(job, progress, nets):
    s = job.settings

    def body(ws):
        info = read_step(job, progress)
        target = fps_target(s.fps, info.fps)
        if s.fps != 'keep' and target is None:
            progress.note(f'Already {round(info.fps)}fps')
        if s.slowmo > 1 and s.export.keep_audio and info.has_audio:
            progress.note('The sound is slowed down with the picture')
        video = job.input
        if target is not None or s.slowmo > 1 or s.dedupe:
            stats: dict = {}
            video = smooth_pass(job.input, ws.tmp(), info, target, progress, nets, s.model, last=True, export=s.export,
                                slowmo=s.slowmo, dedupe=s.dedupe, stats=stats)
            if s.dedupe:
                n = stats.get('replaced', 0)
                progress.note(f'Replaced {n} repeated frame{"" if n == 1 else "s"}' if n else 'No repeated frames found')
        video = finish_encode(ws, video, job, info, progress, s.export)
        # Slow motion keeps its sound: media.mux stretches it with atempo to the slowed picture's length.
        return save_step(ws, video, job, progress, s.export, stretch=s.slowmo)

    return run_tool(job, progress, body)
