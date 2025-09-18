import subprocess, shlex, os, sys, json, shutil
from pathlib import Path
from typing import Optional, Tuple

def ensure_ffmpeg()->str:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg not found on PATH. Install via Homebrew on macOS: brew install ffmpeg")
    return ffmpeg

def run(cmd:list, check:bool=True, capture:bool=False):
    print(">>", " ".join(map(str, cmd)))
    if capture:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if check and p.returncode != 0:
            raise subprocess.CalledProcessError(p.returncode, cmd, p.stdout, p.stderr)
        return p.returncode, p.stdout, p.stderr
    else:
        p = subprocess.run(cmd)
        if check and p.returncode != 0:
            raise subprocess.CalledProcessError(p.returncode, cmd)
        return p.returncode, "", ""

def ffprobe_json(media_path:str)->dict:
    ensure_ffmpeg()
    cmd = ["ffprobe","-v","error","-show_format","-show_streams","-of","json", media_path]
    _, out, _ = run(cmd, capture=True)
    return json.loads(out or "{}")

def format_ts(t:float)->str:
    if t < 0: t = 0
    h=int(t//3600); m=int((t%3600)//60); s=(t%60)
    return f"{h:02d}:{m:02d}:{s:06.3f}".replace(".",",")
