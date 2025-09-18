import re, json
from typing import List, Dict, Any, Set
from .asr_whisper import Word
from .openai_integration import clean_transcript_with_openai

FILLERS = set([
    "uh","um","uhm","erm","er","ah","eh","huh","mm","mhm","hmm","uh-huh","huh-uh",
    "like","you","know","i","mean","sort","of","kind","kinda","sorta","right","okay","well"
])

def heuristic_remove_indices(words: List[Word]) -> Set[int]:
    idxs = set()
    # simple filler removal (case-insensitive), but 'like' is tricky; remove when isolated
    for w in words:
        t = re.sub(r"[^a-zA-Z\-']", "", w.text).lower()
        if t in {"uh","um","uhm","erm","er","ah","eh","huh","mm","mhm","hmm"}:
            idxs.add(w.i)
    # remove duplicates like "I I", "we we"
    for a,b in zip(words, words[1:]):
        ta = re.sub(r"[^a-zA-Z']", "", a.text).lower()
        tb = re.sub(r"[^a-zA-Z']", "", b.text).lower()
        if ta == tb and (b.start - a.end) < 0.6 and ta in {"i","we","you","they","it","the"}:
            idxs.add(a.i)
    return idxs

def ai_cleanup(words: List[Word], use_openai: bool, model: str, effort: str, api_key: str | None):
    word_dicts = [{"i":w.i, "text":w.text, "start":w.start, "end":w.end} for w in words]
    if use_openai:
        res = clean_transcript_with_openai(word_dicts, model=model, effort=effort, api_key=api_key)
        remove = set(res.remove_indices)
        corrected_text = res.corrected_text
        meta = {"filler_words_found": res.filler_words_found, "notes": res.notes or ""}
    else:
        remove = heuristic_remove_indices(words)
        kept_text = " ".join([w.text for w in words if w.i not in remove])
        corrected_text = kept_text  # offline path doesn't rewrite grammar
        meta = {"filler_words_found": [], "notes": "heuristic path"}
    return remove, corrected_text, meta
