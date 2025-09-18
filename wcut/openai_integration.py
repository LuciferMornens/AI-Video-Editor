import typing
import os, json
from typing import List
from pydantic import BaseModel
from openai import OpenAI


class CleanupResult(BaseModel):
    corrected_text: str
    remove_indices: List[int]
    filler_words_found: List[str]
    notes: typing.Optional[str] = None

def clean_transcript_with_openai(words: List[dict],
                                 model: str = "gpt-5-mini",
                                 effort: str = "low",
                                 api_key: str | None = None) -> CleanupResult:
    """
    Ask OpenAI to return which word indices to remove and a corrected caption text.
    `words` is a list of dicts of form: {i, text, start, end}
    """
    client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
    instructions = (
        "You are a dialog editor. Given a transcript as an array of word objects with ids and timestamps, "
        "return JSON listing exactly which word indices to delete in order to remove disfluencies and filler speech, "
        "including tokens like 'uh', 'um', 'uhm', 'mhm', 'er', 'ah', 'hmm', and discourse fillers like 'you know', "
        "'I mean', and 'like' when used as a filler. Also delete false starts (duplicate beginnings like 'I I', "
        "'we we'), stutters (e.g., 'th-th-this'), and repeated discourse markers when they do not add meaning. "
        "Do not add new words that were not spoken. "
        "The 'corrected_text' should be a clean, grammatically polished caption built from the **remaining words only**; "
        "it may add punctuation and casing but must not introduce words that were not spoken. "
        "If a removal would cause an ungrammatical fragment, prefer deleting the small clause containing the filler."
    )
    # Responses API
    response = client.responses.parse(
        model=model,
        reasoning={"effort": effort},
        input=[
            {"role":"system","content":instructions},
            {"role":"user","content":[{"type":"input_text","text":json.dumps({"words": words})}]}
        ],
        text_format=CleanupResult,
    )
    parsed = getattr(response, "output_parsed", None)
    if isinstance(parsed, CleanupResult):
        return parsed
    if parsed is not None:
        return CleanupResult(**parsed)
    # Fall back to manual decoding for older SDK responses.
    obj = json.loads(response.output[0].content[0].text)
    return CleanupResult(**obj)
