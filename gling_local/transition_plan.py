from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence


HEAD_WINDOW_SEC = 0.45
TAIL_WINDOW_SEC = 0.45


def load_transcript_words(transcript_path: Path) -> List[Dict[str, Any]]:
    if not transcript_path.exists():
        return []
    data = json.loads(transcript_path.read_text())
    segments = data.get("segments", []) or []
    words: List[Dict[str, Any]] = []
    for segment in segments:
        segment_words = segment.get("words", []) or []
        for word in segment_words:
            if any(key not in word for key in ("start", "end", "text")):
                continue
            words.append(word)
    return words


def _words_in_window(
    words: Sequence[Dict[str, Any]],
    start: float,
    end: float,
) -> List[str]:
    collected: List[str] = []
    for word in words:
        w_start = word.get("start")
        w_end = word.get("end")
        if w_start is None or w_end is None:
            continue
        if w_end < start or w_start > end:
            continue
        token = str(word.get("text", "")).strip()
        if token:
            collected.append(token)
    return collected


def enrich_transition_debug(
    records: Sequence[Dict[str, Any]],
    words: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    segments: List[Dict[str, Any]] = []
    for record in records:
        enriched = dict(record)
        if words:
            start = float(record.get("start", 0.0))
            end = float(record.get("end", start))
            head_end = min(end, start + HEAD_WINDOW_SEC)
            tail_start = max(start, end - TAIL_WINDOW_SEC)
            enriched["head_words"] = _words_in_window(words, start, head_end)
            enriched["tail_words"] = _words_in_window(words, tail_start, end)
        segments.append(enriched)

    boundaries: List[Dict[str, Any]] = []
    for idx in range(len(segments) - 1):
        current_seg = segments[idx]
        next_seg = segments[idx + 1]
        tail_words = current_seg.get("tail_words", []) or []
        head_words = next_seg.get("head_words", []) or []
        duplicates = [
            token
            for token in tail_words[-3:]
            if token in head_words[:3]
        ]
        boundaries.append(
            {
                "from_index": current_seg.get("index"),
                "to_index": next_seg.get("index"),
                "boundary_time": current_seg.get("end"),
                "overlap": current_seg.get("next_overlap"),
                "trailing_silence": (current_seg.get("silence") or {}).get("trailing_seconds"),
                "leading_silence": (next_seg.get("silence") or {}).get("leading_seconds"),
                "word_overlap": duplicates,
            }
        )

    return {
        "segments": segments,
        "boundaries": boundaries,
    }


def write_transition_plan(
    output_path: Path,
    debug_records: Iterable[Dict[str, Any]],
    transcript_words: Sequence[Dict[str, Any]],
    *,
    mode: str,
) -> Path:
    payload = enrich_transition_debug(list(debug_records), transcript_words)
    payload["mode"] = mode
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2))
    return output_path


__all__ = [
    "HEAD_WINDOW_SEC",
    "TAIL_WINDOW_SEC",
    "load_transcript_words",
    "enrich_transition_debug",
    "write_transition_plan",
]
