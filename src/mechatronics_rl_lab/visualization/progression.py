"""Automated progression video builders (side-by-side & sequential learning curves)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def _load_font(size: int) -> ImageFont.ImageFont:
    for name in ("DejaVuSans-Bold.ttf", "arialbd.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _make_title_card(width: int, height: int, title: str, subtitle: str) -> np.ndarray:
    img = Image.new("RGB", (width, height), (10, 14, 22))
    draw = ImageDraw.Draw(img)
    font_big = _load_font(max(24, width // 22))
    font_sub = _load_font(max(16, width // 42))

    draw.rectangle([(0, height // 2 - 70), (width, height // 2 + 70)], fill=(18, 25, 38))
    draw.text((width // 2, height // 2 - 18), title, fill=(248, 250, 252), font=font_big, anchor="mm")
    draw.text((width // 2, height // 2 + 30), subtitle, fill=(56, 189, 248), font=font_sub, anchor="mm")
    return np.asarray(img, dtype=np.uint8)


def build_side_by_side_mp4(
    labeled_clips: Sequence[tuple[str, Sequence[np.ndarray]]],
    output_path: str | Path,
    fps: int = 50,
    tile_width: int = 640,
    tile_height: int = 480,
) -> Path:
    """Stitch multiple training-stage clips horizontally into a synchronized MP4.

    Example: `[("Episode 1: Chaos", frames_0), ("Mid-Training", frames_mid), ("Converged", frames_end)]`
    """
    if not labeled_clips:
        raise ValueError("labeled_clips must contain at least one clip.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    num_frames = min(len(frames) for _, frames in labeled_clips)
    header_h = 48
    total_w = tile_width * len(labeled_clips)
    total_h = tile_height + header_h
    font = _load_font(20)

    with imageio.get_writer(
        str(out), fps=fps, codec="libx264", pixelformat="yuv420p", quality=7
    ) as writer:
        for i in range(num_frames):
            canvas = Image.new("RGB", (total_w, total_h), (12, 16, 24))
            draw = ImageDraw.Draw(canvas)
            for col, (label, frames) in enumerate(labeled_clips):
                x0 = col * tile_width
                tile = Image.fromarray(frames[i]).resize(
                    (tile_width, tile_height), Image.Resampling.BILINEAR
                )
                canvas.paste(tile, (x0, header_h))
                draw.rectangle([(x0, 0), (x0 + tile_width, header_h)], fill=(15, 23, 42))
                draw.text(
                    (x0 + tile_width // 2, header_h // 2),
                    label,
                    fill=(248, 250, 252),
                    font=font,
                    anchor="mm",
                )
                if col > 0:
                    draw.line([(x0, 0), (x0, total_h)], fill=(51, 65, 85), width=2)
            writer.append_data(np.asarray(canvas, dtype=np.uint8))

    return out


def build_sequential_progression_mp4(
    labeled_clips: Sequence[tuple[str, str, Sequence[np.ndarray]]],
    output_path: str | Path,
    fps: int = 50,
    title_card_seconds: float = 1.2,
) -> Path:
    """Concatenate training stages sequentially with crisp title cards in between.

    Args:
        labeled_clips: Sequence of `(title, subtitle, frames)` tuples.
        output_path: Output `.mp4` path.
        fps: Video framerate.
        title_card_seconds: Duration of each stage transition card.
    """
    if not labeled_clips:
        raise ValueError("labeled_clips must contain at least one clip.")

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    first_frame = labeled_clips[0][2][0]
    height, width = first_frame.shape[:2]
    card_frames = max(1, round(title_card_seconds * fps))

    with imageio.get_writer(
        str(out), fps=fps, codec="libx264", pixelformat="yuv420p", quality=7
    ) as writer:
        for title, subtitle, frames in labeled_clips:
            card = _make_title_card(width, height, title, subtitle)
            for _ in range(card_frames):
                writer.append_data(card)
            for frame in frames:
                if frame.shape[0] != height or frame.shape[1] != width:
                    resized = Image.fromarray(frame).resize(
                        (width, height), Image.Resampling.BILINEAR
                    )
                    writer.append_data(np.asarray(resized, dtype=np.uint8))
                else:
                    writer.append_data(frame)

    return out
