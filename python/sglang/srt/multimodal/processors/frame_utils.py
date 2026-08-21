"""Shared helpers for computing video frame counts in multimodal processors."""

import math
from typing import Union

from sglang.utils import logger


def round_by_factor(number: Union[int, float], factor: int) -> int:
    """Returns the closest integer to 'number' that is divisible by 'factor'."""
    return round(number / factor) * factor


def ceil_by_factor(number: Union[int, float], factor: int) -> int:
    """Returns the smallest integer greater than or equal to 'number' that is divisible by 'factor'."""
    return math.ceil(number / factor) * factor


def floor_by_factor(number: Union[int, float], factor: int) -> int:
    """Returns the largest integer less than or equal to 'number' that is divisible by 'factor'."""
    return math.floor(number / factor) * factor


def smart_nframes(
    ele: dict,
    total_frames: int,
    video_fps: Union[int, float],
    frame_factor: int,
    default_fps: float,
    fps_min_frames: int,
    fps_max_frames: int,
) -> int:
    """calculate the number of frames for video used for model inputs.

    Args:
        ele (dict): a dict contains the configuration of video.
            support either `fps` or `nframes`:
                - nframes: the number of frames to extract for model inputs.
                - fps: the fps to extract frames for model inputs.
                    - min_frames: the minimum number of frames of the video, only used when fps is provided.
                    - max_frames: the maximum number of frames of the video, only used when fps is provided.
        total_frames (int): the original total number of frames of the video.
        video_fps (int | float): the original fps of the video.
        frame_factor (int): the number of frames must be divisible by this factor.
        default_fps (float): the fps used when `ele` does not specify one.
        fps_min_frames (int): the default minimum number of frames.
        fps_max_frames (int): the default maximum number of frames.

    Raises:
        ValueError: nframes should in interval [frame_factor, total_frames].

    Returns:
        int: the number of frames for video used for model inputs.
    """
    assert not (
        "fps" in ele and "nframes" in ele
    ), "Only accept either `fps` or `nframes`"
    if "nframes" in ele:
        nframes = round_by_factor(ele["nframes"], frame_factor)
    else:
        fps = ele.get("fps", default_fps)
        min_frames = ceil_by_factor(ele.get("min_frames", fps_min_frames), frame_factor)
        max_frames = floor_by_factor(
            ele.get("max_frames", min(fps_max_frames, total_frames)), frame_factor
        )
        nframes = total_frames / video_fps * fps
        if nframes > total_frames:
            logger.warning(
                f"smart_nframes: nframes[{nframes}] > total_frames[{total_frames}]"
            )
        nframes = min(min(max(nframes, min_frames), max_frames), total_frames)
        nframes = floor_by_factor(nframes, frame_factor)
    if not (frame_factor <= nframes and nframes <= total_frames):
        raise ValueError(
            f"nframes should in interval [{frame_factor}, {total_frames}], but got {nframes}."
        )
    return nframes
