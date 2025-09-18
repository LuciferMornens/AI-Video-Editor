import os
from typing import List, Optional
from dataclasses import dataclass
from .utils import run

@dataclass
class Cut:
    start: float
    end: float
    crop: Optional[str] = None

def write_concat_list(paths: List[str], txt_path: str):
    with open(txt_path, 'w', encoding='utf-8') as f:
        for p in paths:
            f.write(f"file '{os.path.abspath(p)}'\n")

def cut_segments_ffmpeg(input_video: str, cuts: List[Cut], out_dir: str)->List[str]:
    os.makedirs(out_dir, exist_ok=True)
    outs=[]
    for i,c in enumerate(cuts):
        fout = os.path.join(out_dir, f"seg_{i:04d}.mp4")
        vf = []
        if c.crop:
            vf.append(c.crop)
        cmd = ["ffmpeg","-hide_banner","-y","-ss",f"{c.start:.3f}","-to",f"{c.end:.3f}","-i",input_video]
        if vf:
            cmd += ["-vf", ",".join(vf)]
        cmd += ["-c:v","libx264","-preset","veryfast","-crf","20","-c:a","aac","-b:a","128k", fout]
        run(cmd)
        outs.append(fout)
    return outs

def concat_segments(parts: List[str], list_path: str, output_path: str):
    write_concat_list(parts, list_path)
    run(["ffmpeg","-hide_banner","-y","-f","concat","-safe","0","-i",list_path,"-c","copy", output_path])
