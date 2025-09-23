from __future__ import annotations

import json
from pathlib import Path

from gling_local.transition_plan import enrich_transition_debug, load_transcript_words


def test_load_transcript_words_filters_invalid(tmp_path: Path) -> None:
    transcript = {
        "segments": [
            {
                "start": 0.0,
                "end": 2.0,
                "words": [
                    {"start": 0.0, "end": 0.5, "text": "hello"},
                    {"start": 0.5, "end": 1.0, "text": "world"},
                    {"start": 1.0, "end": 1.5},  # missing text
                ],
            }
        ]
    }
    transcript_path = tmp_path / "transcript.json"
    transcript_path.write_text(json.dumps(transcript))

    words = load_transcript_words(transcript_path)
    assert [w["text"] for w in words] == ["hello", "world"]


def test_enrich_transition_debug_includes_word_overlap() -> None:
    records = [
        {
            "index": 0,
            "start": 0.0,
            "end": 1.0,
            "next_overlap": 0.2,
            "silence": {"trailing_seconds": 0.2},
        },
        {
            "index": 1,
            "start": 1.0,
            "end": 2.0,
            "prev_overlap": 0.2,
            "silence": {"leading_seconds": 0.2},
        },
    ]
    words = [
        {"start": 0.7, "end": 0.9, "text": "privacy"},
        {"start": 0.9, "end": 1.1, "text": "and"},
        {"start": 1.1, "end": 1.3, "text": "security"},
    ]

    plan = enrich_transition_debug(records, words)
    assert len(plan["segments"]) == 2
    boundary = plan["boundaries"][0]
    assert boundary["from_index"] == 0
    assert boundary["to_index"] == 1
    assert boundary["overlap"] == 0.2
    assert boundary["word_overlap"] == ["and"]
