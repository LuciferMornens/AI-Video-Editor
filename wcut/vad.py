import wave
from dataclasses import dataclass
from typing import List

@dataclass
class Segment:
    start: float
    end: float

def detect_speech_segments(wav_path: str, aggressiveness:int=2, pad:float=0.25,
                           min_speech:float=0.20, merge_gap:float=0.35)->List[Segment]:
    import webrtcvad
    with wave.open(wav_path,'rb') as wf:
        sr = wf.getframerate(); sw = wf.getsampwidth(); ch = wf.getnchannels()
        if ch != 1 or sw != 2: raise AssertionError("Expect mono 16-bit PCM WAV.")
        frame_ms = 30
        bytes_per_frame = int(sr*(frame_ms/1000.0))*sw
        frames=[]
        while True:
            buf = wf.readframes(int(sr*(frame_ms/1000.0)))
            if len(buf) < bytes_per_frame: break
            frames.append(buf)
    vad = webrtcvad.Vad(aggressiveness)
    ts=0.0; frame_dur=frame_ms/1000.0
    raw=[]; in_speech=False; s0=0.0
    for b in frames:
        sp = vad.is_speech(b, sr)
        if sp and not in_speech: in_speech=True; s0=ts
        if not sp and in_speech: in_speech=False; raw.append(Segment(s0, ts))
        ts += frame_dur
    if in_speech: raw.append(Segment(s0, ts))
    raw=[s for s in raw if (s.end-s.start)>=min_speech]
    merged=[]
    for s in raw:
        if not merged: merged.append(s); continue
        if s.start - merged[-1].end <= merge_gap: merged[-1].end = s.end
        else: merged.append(s)
    return [Segment(max(0.0, s.start-pad), s.end+pad) for s in merged]
