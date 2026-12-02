"""Reading a Dolby Vision profile 5 source: its base layer is IPTPQc2 and means nothing until libplacebo applies the
RPU, so every read the service makes of such a SOURCE goes through the chain av1transcode's engine uses
(app/dovi.dv_apply_chain): decoded in software, uploaded to Vulkan, the RPU applied, BT.2020 / PQ / limited range
4:2:0 10-bit back. What the service writes (the denoised video) and what the engine produced (the encode) are HDR10
already and are read as they are.

The server turns a job's "dovi" parameter into the environment of the step's process:
  GRAIN_DOVI_SRC   the source path the chain applies to (only that path, whatever else the step reads)
  GRAIN_DOVI_VK    the Vulkan device, as ffmpeg's -init_hw_device vulkan=vk:<device> takes it ("" = ffmpeg's choice)
"""
import os

SRC = os.environ.get("GRAIN_DOVI_SRC", "")
VK = os.environ.get("GRAIN_DOVI_VK", "")
CHAIN = ("format=yuv420p10le,hwupload,"
         "libplacebo=apply_dolbyvision=1:format=yuv420p10le"
         ":colorspace=bt2020nc:color_primaries=bt2020:color_trc=smpte2084:range=tv,"
         "hwdownload,format=yuv420p10le")
# what the converted picture is, for the reads that pick a display model or tag an output by the source's own tags
TAGS = {"color_primaries": "bt2020", "color_transfer": "smpte2084", "color_space": "bt2020nc", "color_range": "tv"}


def applies(path):
    """Whether reads of path need the RPU applied."""
    return bool(SRC) and os.path.realpath(path) == os.path.realpath(SRC)


def pre(path):
    """ffmpeg options before -i path: the Vulkan device the chain runs on."""
    if not applies(path):
        return []
    return ["-init_hw_device", f"vulkan=vk:{VK}" if VK else "vulkan=vk", "-filter_hw_device", "vk"]


def vf(path, *first):
    """-vf for a read of path: `first` (filters that must see the frames as decoded, e.g. a select that drops frames
    before they are uploaded), then the RPU chain when path needs it. [] when there is nothing to filter."""
    chain = [f for f in first if f] + ([CHAIN] if applies(path) else [])
    return ["-vf", ",".join(chain)] if chain else []


def stream_tags(path, s):
    """ffprobe's stream entries `s` with the converted picture's colour tags in place of what a P5 stream says."""
    return dict(s, **TAGS) if applies(path) else s
