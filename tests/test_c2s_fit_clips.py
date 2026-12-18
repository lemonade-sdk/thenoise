"""The clip path of the spectrum fit tool (scripts/c2s_fit_spectrum.py)."""
import importlib.util
import random
from pathlib import Path

import pytest
import torch

_SPEC = importlib.util.spec_from_file_location(
    "c2s_fit_spectrum", Path(__file__).resolve().parents[1]
    / "scripts" / "c2s_fit_spectrum.py")
fit = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(fit)


class TestFitSize:
    def test_exact_multiple_survives(self):
        assert fit.fit_size(640, 384, 2_000_000, 16) == (640, 384)

    def test_downscaled_to_the_multiple(self):
        w, h = fit.fit_size(1927, 1083, 1927 * 1083, 16)
        assert w % 16 == 0 and h % 16 == 0

    def test_area_cap(self):
        w, h = fit.fit_size(4096, 4096, 1_000_000, 16)
        assert w * h <= 1_000_000 + 2 * 16 * 4096

    def test_too_small_or_too_thin(self):
        assert fit.fit_size(300, 100, 2_000_000, 16) is None
        assert fit.fit_size(64, 64, 2_000_000, 16) is None  # 64x64 < min area
        assert fit.fit_size(10000, 30, 2_000_000, 16) is None  # height -> 16


class TestSnapWindow:
    def test_snaps_down_to_one_mod_ratio(self):
        assert fit.snap_window(17, 4) == 17
        assert fit.snap_window(18, 4) == 17
        assert fit.snap_window(3, 4) == 1
        assert fit.snap_window(9, 8) == 9

    def test_ratio_one_is_the_identity(self):
        assert fit.snap_window(23, 1) == 23


def _write_mp4(path: Path, frames: int, w: int, h: int) -> None:
    av = pytest.importorskip("av")
    with av.open(str(path), "w") as out:
        stream = out.add_stream("mpeg4", rate=24)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        for i in range(frames):
            arr = torch.zeros(h, w, 3, dtype=torch.uint8)
            arr[:, :, 0] = (17 * i) % 255
            arr[:, 10:30, 1] = 200
            frame = av.VideoFrame.from_ndarray(arr.numpy(), format="rgb24")
            for packet in stream.encode(frame):
                out.mux(packet)
        for packet in stream.encode():
            out.mux(packet)


class TestLoadClip:
    def test_window_shape_and_range(self, tmp_path):
        path = tmp_path / "clip.mp4"
        _write_mp4(path, 40, 512, 288)
        rng = random.Random(0)
        clip = fit.load_clip(path, 2_000_000, 8, 17, 4, rng)
        assert clip.shape == (1, 3, 17, 288, 512)
        assert -1.0 <= clip.min() and clip.max() <= 1.0

    def test_window_never_exceeds_the_file(self, tmp_path):
        path = tmp_path / "clip.mp4"
        _write_mp4(path, 10, 512, 288)
        clip = fit.load_clip(path, 2_000_000, 8, 25, 4, random.Random(0))
        assert clip is not None
        assert clip.shape[2] == fit.snap_window(10, 4)

    def test_short_clip_is_skipped(self, tmp_path):
        path = tmp_path / "clip.mp4"
        _write_mp4(path, 2, 512, 288)
        assert fit.load_clip(path, 2_000_000, 8, 25, 4, random.Random(0)) is None

    def test_image_file_is_not_a_clip(self, tmp_path):
        path = tmp_path / "notavideo.mp4"
        path.write_bytes(b"not an mp4")
        assert fit.load_clip(path, 2_000_000, 8, 25, 4, random.Random(0)) is None
