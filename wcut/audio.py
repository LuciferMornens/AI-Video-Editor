from .utils import run

def extract_audio_16k(input_video:str, out_wav:str):
    run(["ffmpeg","-hide_banner","-y","-i",input_video,"-ac","1","-ar","16000","-vn", out_wav])

def duck_music(video_in:str, music:str, video_out:str):
    run([
        "ffmpeg","-hide_banner","-y","-i",video_in,"-i",music,
        "-filter_complex",
        "[1:a]volume=0.35[bg];[bg][0:a]sidechaincompress=threshold=0.05:ratio=8:attack=5:release=250[duck];"
        "[0:a][duck]amix=inputs=2:normalize=1[aout]",
        "-map","0:v","-map","[aout]","-c:v","copy","-c:a","aac","-b:a","192k", video_out
    ])

def burn_subtitles(video_in: str, srt_path: str, video_out: str, crf=20, preset="veryfast"):
    run([
        "ffmpeg","-hide_banner","-y","-i",video_in,
        "-vf", f"subtitles={srt_path}",
        "-c:v","libx264","-crf",str(crf),"-preset",preset,
        "-c:a","aac","-b:a","192k",
        video_out
    ])
