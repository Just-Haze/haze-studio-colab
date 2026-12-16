from .common import finish_encode, read_step, run_tool, save_step
from .picture import restore_image, restore_video


def run_crisp(job, progress, nets):
    s = job.settings

    def body(ws):
        info = read_step(job, progress)
        if info.image:
            return restore_image(ws, job, info, progress, nets, s)
        video, info = restore_video(ws, job, info, progress, nets, s, last=True, export=s.export)
        video = finish_encode(ws, video, job, info, progress, s.export)
        return save_step(ws, video, job, progress, s.export)

    return run_tool(job, progress, body)
