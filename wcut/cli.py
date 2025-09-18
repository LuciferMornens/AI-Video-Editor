import os, sys, argparse, json, tempfile
from pathlib import Path
from typing import List, Tuple, Optional
from rich.console import Console
from .utils import ensure_ffmpeg
from .audio import extract_audio_16k, duck_music, burn_subtitles
from .audio_enhance import build_voice_chain, apply_voice_chain, enhance_with_deepfilternet
from .asr_whisper import transcribe
from .subtitles import write_srt
from .script_cut import make_segments_from_kept_words, Segment as CutSegment
from .ai_editor import ai_cleanup
from .cuts import Cut, cut_segments_ffmpeg, concat_segments

console = Console()

def run_pipeline(args):
    ensure_ffmpeg()
    outdir = Path(args.out or "out"); outdir.mkdir(parents=True, exist_ok=True)
    # 1) Audio extract for ASR
    wav16 = outdir / "audio16k.wav"
    extract_audio_16k(args.input, str(wav16))
    # 2) ASR (segments + words)
    segs, words = transcribe(str(wav16), model_name=args.asr_model, device=args.device)
    # Persist words for debugging
    with open(outdir/"words.json","w",encoding="utf-8") as f:
        json.dump([w.__dict__ for w in words], f, indent=2)
    # 3) AI cleanup → remove indices + corrected captions
    remove, corrected_text, meta = ai_cleanup(words, use_openai=args.ai_clean,
                                              model=args.ai_model, effort=args.ai_effort,
                                              api_key=args.openai_api_key)
    with open(outdir/"ai_cleanup.json","w",encoding="utf-8") as f:
        json.dump({"remove_indices": sorted(list(remove)), "meta": meta}, f, indent=2)
    keep = set(w.i for w in words) - remove
    cut_segments = make_segments_from_kept_words(words, keep, pad=args.pad, merge_gap=args.merge_gap)
    with open(outdir/"segments.json","w",encoding="utf-8") as f:
        json.dump([c.__dict__ for c in cut_segments], f, indent=2)
    # 4) Cut video & concat
    cuts = [Cut(start=c.start, end=c.end) for c in cut_segments]
    parts = cut_segments_ffmpeg(args.input, cuts, str(outdir/"cuts"))
    concat_txt = outdir / "concat.txt"
    base = outdir / "wcut_base.mp4"
    concat_segments(parts, str(concat_txt), str(base))
    # 5) Music ducking (optional)
    current = base
    if args.music:
        ducked = outdir / "wcut_ducked.mp4"
        duck_music(str(current), args.music, str(ducked))
        current = ducked
    # 6) Voice polish
    if args.denoise == 'deepfilternet':
        enhanced = outdir / "wcut_enhanced.mp4"
        enhance_with_deepfilternet(str(current), str(enhanced), str(outdir/"voice_tmp.wav"))
        current = enhanced
    else:
        af = build_voice_chain(denoise=args.denoise, denoise_model=args.denoise_model,
                               highpass_hz=args.hp, deesser=args.deesser,
                               deess_intensity=args.deess_intensity,
                               compressor=args.compressor, thresh_db=args.comp_thresh,
                               ratio=args.comp_ratio, attack_ms=args.comp_attack,
                               release_ms=args.comp_release, makeup_db=args.comp_makeup)
        if af:
            enhanced = outdir / "wcut_enhanced.mp4"
            from .audio_enhance import apply_voice_chain
            apply_voice_chain(str(current), str(enhanced), af)
            current = enhanced
    # 7) Loudness normalization (optional)
    if args.loudnorm:
        from .cuts import run
        ln = outdir / "wcut_loudnorm.mp4"
        run(["ffmpeg","-hide_banner","-y","-i",str(current),
             "-af","loudnorm=I=-16:TP=-1.5:LRA=11:dual_mono=true","-c:v","copy","-c:a","aac","-b:a","192k", str(ln)])
        current = ln
    # 8) Subtitles
    # Split corrected text across ASR segment times (rough heuristic for now)
    srt = outdir / "captions.srt"
    # Build coarse segment mapping: map each ASR segment to a slice of corrected text by proportion
    # Simple: write the whole corrected text as one caption timed to the full video
    write_srt([(cut_segments[0].start if cut_segments else 0.0,
                cut_segments[-1].end if cut_segments else 0.0,
                corrected_text)], str(srt))
    final = outdir / ("wcut_final.mp4" if args.burn_subs or not args.soft_subs else "wcut_final_softsubs.mp4")
    if args.burn_subs or not args.soft_subs:
        burn_subtitles(str(current), str(srt), str(final))
    else:
        from .cuts import run
        run(["ffmpeg","-hide_banner","-y","-i",str(current),"-i",str(srt),"-c","copy","-c:s","mov_text", str(final)])
    console.print("[bold green]DONE[/] →", final)
    return 0

def build_parser():
    p = argparse.ArgumentParser(description="wcut-ai — AI script-aware editor")
    p.add_argument("--input", required=True, help="Input video")
    p.add_argument("--out", default="out", help="Output folder")
    # ASR
    p.add_argument("--asr-model", default="base")
    p.add_argument("--device", default="auto")
    # AI cleanup
    p.add_argument("--ai-clean", action="store_true", help="Use OpenAI to clean script and cut by the cleaned words")
    p.add_argument("--ai-model", default="gpt-5-mini")
    p.add_argument("--ai-effort", default="low", choices=["minimal","low","medium","high"])
    p.add_argument("--openai-api-key", default=os.getenv("OPENAI_API_KEY",""))
    # Cutter params
    p.add_argument("--pad", type=float, default=0.12)
    p.add_argument("--merge-gap", type=float, default=0.20)
    # Music
    p.add_argument("--music", help="Optional music bed")
    # Voice enhance
    p.add_argument("--denoise", default="arnndn", choices=["off","arnndn","afftdn","anlmdn","deepfilternet"])
    p.add_argument("--denoise-model", default=None)
    p.add_argument("--hp", type=int, default=80)
    p.add_argument("--deesser", action="store_true")
    p.add_argument("--deess-intensity", type=int, default=1)
    p.add_argument("--compressor", action="store_true")
    p.add_argument("--comp-thresh", type=float, default=-18.0)
    p.add_argument("--comp-ratio", type=float, default=3.0)
    p.add_argument("--comp-attack", type=int, default=5)
    p.add_argument("--comp-release", type=int, default=50)
    p.add_argument("--comp-makeup", type=float, default=6.0)
    # Loudness & subs
    p.add_argument("--loudnorm", action="store_true")
    p.add_argument("--burn-subs", action="store_true")
    p.add_argument("--soft-subs", action="store_true")
    return p

def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.openai_api_key == "":
        args.openai_api_key = None
    return run_pipeline(args)

if __name__ == "__main__":
    raise SystemExit(main())
