import importlib.util
import json
import math
import subprocess
import sys
import types
import wave
from array import array
from dataclasses import dataclass
from pathlib import Path

import pytest


_PACKAGE_PATH = Path(__file__).resolve().parent.parent / "gling_local"

_fake_pkg = types.ModuleType("gling_local")
_fake_pkg.__path__ = [_PACKAGE_PATH.as_posix()]
sys.modules.setdefault("gling_local", _fake_pkg)


@dataclass
class _CutSpan:
    start: float
    end: float
    reason: str
    confidence: float


_types_module = types.ModuleType("gling_local.types")
_types_module.CutSpan = _CutSpan
sys.modules.setdefault("gling_local.types", _types_module)


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


audio_transitions = _load_module("gling_local.audio_transitions", _PACKAGE_PATH / "audio_transitions.py")
media_module = _load_module("gling_local.media", _PACKAGE_PATH / "media.py")

render_video_with_cuts = media_module.render_video_with_cuts


FFMPEG_BIN = "ffmpeg"


def _generate_fixture_video(tmp_path: Path) -> Path:
    video_path = tmp_path / "fixture.mp4"
    cmd = [
        FFMPEG_BIN,
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=640x360:r=30:d=6",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=6",
        "-filter_complex",
        "[1:a]volume='if(lt(t,2),0.9,if(lt(t,4),0.2,0.9))'[outa]",
        "-map",
        "0:v",
        "-map",
        "[outa]",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-crf",
        "32",
        str(video_path),
    ]
    subprocess.run(cmd, check=True)
    return video_path


def _extract_rms_levels(wav_path: Path, window_sec: float = 2.0) -> list[float]:
    with wave.open(str(wav_path), "rb") as wf:
        channels = wf.getnchannels()
        assert channels == 1
        frame_rate = wf.getframerate()
        window = int(frame_rate * window_sec)
        frames = wf.readframes(wf.getnframes())
        samples = array("h", frames)

    levels = []
    total_samples = len(samples)
    for start in range(0, total_samples, window):
        chunk = samples[start : start + window]
        if not chunk or len(chunk) < window:
            continue
        mean_square = sum(sample * sample for sample in chunk) / len(chunk)
        rms = math.sqrt(mean_square) / 32768.0
        levels.append(rms)
    return levels


@pytest.mark.integration
def test_smart_mode_preserves_audio_and_levels(tmp_path: Path):
    input_video = _generate_fixture_video(tmp_path)
    output_video = tmp_path / "output.mp4"

    keep_segments = [(0.0, 2.0), (2.0, 4.0), (4.0, 6.0)]

    render_video_with_cuts(
        input_video,
        keep_segments,
        output_video,
        transition_mode="smart",
        audio_loudness_match=True,
    )

    extract_cmd = [
        FFMPEG_BIN,
        "-y",
        "-i",
        str(output_video),
        "-map",
        "0:a:0",
        "-ac",
        "1",
        str(tmp_path / "final.wav"),
    ]
    subprocess.run(extract_cmd, check=True)

    levels = _extract_rms_levels(tmp_path / "final.wav")
    assert len(levels) >= 3
    assert min(levels) > 1e-3

    diffs = [abs(20 * math.log10(levels[i] / levels[i + 1])) for i in range(len(levels) - 1)]
    assert all(diff < 3.0 for diff in diffs)

    cache_path = output_video.parent / f"{input_video.stem}_loudness.json"
    assert cache_path.exists()
    cache_content = json.loads(cache_path.read_text())
    assert len(cache_content) == len(keep_segments)
