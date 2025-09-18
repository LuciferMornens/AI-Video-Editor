from typing import List, Tuple
from .utils import format_ts

def write_srt(segments: List[Tuple[float,float,str]], srt_path: str) -> str:
    with open(srt_path,'w',encoding='utf-8') as f:
        for i,(s,e,txt) in enumerate(segments, start=1):
            f.write(f"{i}\n{format_ts(s)} --> {format_ts(e)}\n{txt}\n\n")
    return srt_path
