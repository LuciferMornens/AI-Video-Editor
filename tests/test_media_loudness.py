from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

from gling_local.media import measure_audio_loudness


def _fake_run(*_args, **_kwargs):
    stderr = """
[Parsed_ebur128_0 @ 0x000] Summary:

  Integrated loudness:
    I:         -36.7 LUFS
    Threshold: -47.0 LUFS

  Loudness range:
    LRA:         4.9 LU
    Threshold: -57.0 LUFS
    LRA low:   -39.5 LUFS
    LRA high:  -34.5 LUFS

  True peak:
    Peak:      -16.5 dBFS
""".strip()
    return SimpleNamespace(stdout="", stderr=stderr, returncode=0)


def test_measure_audio_loudness_parses_summary_lines(tmp_path):
    dummy_video = tmp_path / "dummy.mp4"
    dummy_video.write_bytes(b"")

    with patch("gling_local.media.subprocess.run", side_effect=_fake_run):
        metrics = measure_audio_loudness(dummy_video)

    assert metrics["integrated_lufs"] == -36.7
    assert metrics["lra"] == 4.9
    assert metrics["true_peak_dbfs"] == -16.5
