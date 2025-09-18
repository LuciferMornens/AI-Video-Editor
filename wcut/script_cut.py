from typing import List, Set
from dataclasses import dataclass
from .asr_whisper import Word

@dataclass
class Segment:
    start: float
    end: float

def make_segments_from_kept_words(words: List[Word],
                                  keep_indices: Set[int],
                                  pad: float = 0.12,
                                  merge_gap: float = 0.20) -> List[Segment]:
    """
    Construct cut segments from kept words. We cluster consecutive kept words and
    create a [start, end] for each cluster, padding slightly and merging near clusters.
    """
    clusters = []
    cur = None
    last_idx = None
    for w in words:
        if w.i in keep_indices:
            if cur is None:
                cur = [w.start, w.end]
            else:
                # contiguous in time and text index (allow small gaps)
                cur[1] = w.end
            last_idx = w.i
        else:
            if cur is not None:
                clusters.append(tuple(cur))
                cur = None
    if cur is not None:
        clusters.append(tuple(cur))

    # pad and merge
    padded = [(max(0.0, s - pad), e + pad) for (s,e) in clusters]
    if not padded:
        return []
    merged = [Segment(*padded[0])]
    for (s,e) in padded[1:]:
        if s - merged[-1].end <= merge_gap:
            merged[-1].end = e
        else:
            merged.append(Segment(s,e))
    return merged
