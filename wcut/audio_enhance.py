import typing
import subprocess
from pathlib import Path
from .utils import run

def db_to_amp(db: float) -> float:
    return 10 ** (db / 20.0)

def build_voice_chain(denoise:str="arnndn", denoise_model:typing.Optional[str]=None,
                      highpass_hz:int=80, deesser:bool=True, deess_intensity:int=1,
                      compressor:bool=True, thresh_db:float=-18.0, ratio:float=3.0,
                      attack_ms:int=5, release_ms:int=50, makeup_db:float=6.0) -> str:
    chain=[]
    # denoise
    if denoise in ("arnndn","afftdn","anlmdn"):
        if denoise=="arnndn" and denoise_model and Path(denoise_model).exists():
            chain.append(f"arnndn=m='{Path(denoise_model).as_posix()}'")
        else:
            chain.append(denoise)
    if highpass_hz and highpass_hz>0:
        chain.append(f"highpass=f={int(highpass_hz)}")
    if deesser:
        chain.append(f"deesser=i={int(deess_intensity)}")
    if compressor:
        thr = db_to_amp(thresh_db)
        chain.append(f"acompressor=threshold={thr}:ratio={ratio}:attack={attack_ms}:release={release_ms}:makeup={makeup_db}dB")
    return ",".join(chain)

def apply_voice_chain(video_in:str, video_out:str, afilter:str):
    if not afilter:
        run(["ffmpeg","-hide_banner","-y","-i",video_in,"-c","copy", video_out])
        return
    run([
        "ffmpeg","-hide_banner","-y","-i",video_in,
        "-filter_complex", f"[0:a]{afilter}[aout]",
        "-map","0:v","-map","[aout]","-c:v","copy","-c:a","aac","-b:a","192k", video_out
    ])

def enhance_with_deepfilternet(video_in:str, video_out:str, tmp_wav:str):
    try:
        import deepfilternet as dfn  # noqa
    except Exception:
        run(["ffmpeg","-hide_banner","-y","-i",video_in,"-c","copy",video_out]); return
    run(["ffmpeg","-hide_banner","-y","-i",video_in,"-vn","-ac","1","-ar","48000", tmp_wav])
    import shutil, subprocess
    dfn_cli = shutil.which("dfn")
    den = tmp_wav.replace(".wav","_dfn.wav")
    if dfn_cli:
        subprocess.run([dfn_cli, tmp_wav, den], check=True)
        run(["ffmpeg","-hide_banner","-y","-i",video_in,"-i",den,"-map","0:v","-map","1:a","-c:v","copy","-c:a","aac","-b:a","192k", video_out])
    else:
        run(["ffmpeg","-hide_banner","-y","-i",video_in,"-c","copy",video_out])
