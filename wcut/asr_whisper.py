from dataclasses import dataclass
from typing import List, Dict, Any, Tuple
from faster_whisper import WhisperModel

@dataclass
class Word:
    i: int
    text: str
    start: float
    end: float

@dataclass
class ASRSegment:
    start: float
    end: float
    text: str
    words: List[Word]

def transcribe(audio_path: str, model_name="base", device="auto", compute_type="default",
               word_timestamps=True) -> Tuple[List[ASRSegment], List[Word]]:
    """
    Return (segments, words) with word-level timestamps.
    """
    model = WhisperModel(model_name, device=device, compute_type=compute_type)
    seg_iter, info = model.transcribe(audio_path, word_timestamps=word_timestamps, vad_filter=False)
    segments: List[ASRSegment] = []
    words_all: List[Word] = []
    idx = 0
    for seg in seg_iter:
        wlist: List[Word] = []
        for w in (seg.words or []):
            word = Word(i=idx, text=w.word, start=float(w.start), end=float(w.end))
            idx += 1
            wlist.append(word)
            words_all.append(word)
        segments.append(ASRSegment(start=float(seg.start), end=float(seg.end), text=seg.text.strip(), words=wlist))
    return segments, words_all
