# wcut-ai — Mac-ready AI auto-editor (Wisecut-style) with script-aware cuts

**wcut-ai** is a local-first Python + FFmpeg editor that:
- Transcribes with Whisper (faster-whisper)
- **Cleans the script with AI** (OpenAI `gpt-5-mini` w/ low or minimal reasoning) to remove disfluencies ("uh, um, uhm, mhm", false starts, filler "like", "you know", etc.) and **generates a cut-list from the cleaned script**
- Cuts the video precisely at word timestamps
- Adds optional music with **side-chain ducking**
- Polishes dialog (**denoise → high-pass → de-ess → compress → loudness**)
- **Auto reframe** (9:16, 1:1) using MediaPipe Face Detection
- Exposes a **PySide6 GUI** for macOS and a CLI

> The AI cleanup only **deletes** disfluencies or repeated words. It never invents new audio. The captions reflect a grammatically corrected script; the audio reflects the kept words.

## Install (macOS)

```bash
brew install ffmpeg
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Set your OpenAI API key:
```bash
export OPENAI_API_KEY=sk-...
```

## Quick start (CLI)

```bash
python -m wcut.cli --input input.mov --ai-clean   --ai-model gpt-5-mini --ai-effort low   --music bed.mp3 --burn-subs --loudnorm --reframe 9:16
```

Outputs go to `./out/`:
- `wcut_final.mp4` (cuts based on cleaned script)
- `captions.srt` (grammar-corrected captions)
- `words.json` (ASR words with times)
- `ai_cleanup.json` (AI decisions)
- `segments.json` (final cut list)

## GUI (macOS)

```bash
source .venv/bin/activate
python -m wcut.gui
```

## OpenAI integration notes

- Models: **`gpt-5`, `gpt-5-mini`, `gpt-5-nano`**. We recommend **`gpt-5-mini`** for speed/cost. You can set `--ai-effort minimal|low|medium|high`.  citeturn0search0turn3search18
- We use the **Responses API** with **Structured Outputs** (`response_format.type = "json_schema"` with `strict: true`) so the model returns a JSON removing only indices we can map back to word timestamps.  citeturn2search0turn1search8

## License

This template is provided as-is; verify third-party licenses (FFmpeg, OpenAI SDK, MediaPipe, Whisper) for your use case.
