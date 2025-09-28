from __future__ import annotations

import json
from pathlib import Path
from typing import List, Literal, Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ProtectedTerm(BaseModel):
    canonical: str
    variants: List[str] = Field(default_factory=list)
    max_start_sec: float | None = 120.0


class PipelineConfig(BaseModel):
    """Configuration knobs for the local pipeline."""

    working_dir: Path = Field(default=Path("runs"))
    transcription_provider: Literal[
        "faster_whisper",
        "openai_whisper",
        "external",
        "deepgram_nova",
        "assemblyai",
    ] = "faster_whisper"
    whisper_model_size: str = "medium"
    openai_api_key: Optional[str] = None
    deepgram_api_key: Optional[str] = None
    deepgram_model: str = "nova-3"
    deepgram_smart_format: bool = True
    deepgram_punctuate: bool = True
    deepgram_filler_words: bool = True
    deepgram_utterances: bool = True
    deepgram_utt_split: float | None = 0.8
    deepgram_utterance_window_min_duration: float = 1.0
    assemblyai_api_key: Optional[str] = None
    assemblyai_model: str = "best"
    assemblyai_speaker_labels: bool = True
    assemblyai_format_text: bool = True
    assemblyai_punctuate: bool = True
    assemblyai_disfluencies: bool = True
    assemblyai_language_detection: bool = True
    filler_words: List[str] = Field(
        default_factory=lambda: [
            "um",
            "uh",
            "umm",
            "uhh",
            "uhm",
            "eh",
            "er",
            "so",
            "ah",
            "aah",
            "aaah",
            "ahh",
            "ahhh",
            "mhm",
            "hm",
            "hmm",
            "mm",
            "mmm",
            "huh",
        ]
    )
    filler_padding_sec: float = 0.15
    filler_waveform_expand: bool = True
    filler_waveform_window_sec: float = 0.3
    filler_waveform_min_silence_sec: float = 0.04
    filler_waveform_max_extra_sec: float = 0.25
    filler_waveform_threshold_db: float = -35.0
    pause_waveform_validate: bool = True
    pause_waveform_min_silence_sec: float = 0.06
    pause_waveform_threshold_db: float = -35.0
    pause_waveform_quiet_ratio: float = 0.85
    transcription_audio_sample_rate: int = 32000
    transcription_audio_channels: int = 1
    transcription_audio_format: str = "pcm_s16le"
    min_keep_duration_sec: float = 0.75
    min_pause_duration_sec: float = 0.35
    max_pause_merge_gap_sec: float = 0.1
    remove_silence: bool = True
    llm_provider: Literal["openai", "anthropic", "ollama", "none"] = "none"
    llm_model: str | None = "gpt-5"
    llm_cut_refine: bool = True
    llm_cut_max_ratio: float = 0.35
    llm_cut_min_duration: float = 1.5
    llm_cut_allow_single_words: bool = False
    llm_cut_max_duration: float = 15.0
    llm_cut_extend_sec: float = 1.0
    llm_allow_unbounded_cuts: bool = True
    llm_window_slack_sec: float = 1.0
    llm_pause_boundary_sec: float = 0.18
    semantic_redundancy_similarity: float = 0.82
    rambling_min_duration: float = 12.0
    rambling_unique_token_ratio: float = 0.35
    loudness_target_lufs: float = -16.0
    loudness_max_deviation: float = 2.0
    loudness_max_lra: float = 12.0
    audio_loudness_normalize: bool = True
    audio_loudness_norm_lra: float = 7.0
    audio_loudness_norm_true_peak: float = -1.5
    llm_additional_prompt: Optional[str] = None
    llm_transcript_max_chars: int | None = None
    llm_reasoning_effort: Literal["minimal", "low", "medium", "high"] | None = "medium"
    llm_verbosity: Literal["low", "medium", "high"] | None = "low"
    render_video_codec: str = "libx264"
    render_video_crf: int = 14
    render_video_preset: str = "slow"
    render_audio_codec: str = "aac"
    render_audio_bitrate: str | None = "192k"
    render_pix_fmt: str | None = "yuv420p"
    audio_transition_mode: Literal["fade", "crossfade", "smart"] = "fade"
    audio_fade_default_sec: float = 0.12
    audio_crossfade_sec: float = 0.18
    audio_transition_min_clip_ratio: float = 0.2
    audio_loudness_match: bool = False
    audio_transition_curve: Literal["linear", "sine", "log"] = "sine"
    audio_fade_fallback_sec: float = 0.06
    audio_fade_micro_crossfade_sec: float = 0.05
    protected_terms: List[ProtectedTerm] = Field(default_factory=lambda: [
        ProtectedTerm(canonical="lucci", variants=["lucie"], max_start_sec=180.0)
    ])
    protected_padding_sec: float = 0.25
    broll_provider: Literal["pexels", "storyblocks", "none"] = "none"
    pexels_api_key: Optional[str] = None
    log_level: str = "INFO"
    log_to_stdout: bool = False
    log_max_chars: int = 4000
    log_store_llm: bool = True

    class Config:
        arbitrary_types_allowed = True

    @classmethod
    def from_env(cls) -> "PipelineConfig":
        from os import getenv

        load_dotenv()

        kwargs: dict[str, object] = {}
        if env_val := getenv("GLING_WORKING_DIR"):
            kwargs["working_dir"] = Path(env_val)
        if env_val := getenv("GLING_TRANSCRIPTION_PROVIDER"):
            kwargs["transcription_provider"] = env_val
        if env_val := getenv("GLING_WHISPER_MODEL"):
            kwargs["whisper_model_size"] = env_val
        if env_val := getenv("OPENAI_API_KEY"):
            kwargs["openai_api_key"] = env_val
        if env_val := getenv("DEEPGRAM_API_KEY"):
            kwargs["deepgram_api_key"] = env_val
        if env_val := getenv("GLING_DEEPGRAM_MODEL"):
            kwargs["deepgram_model"] = env_val
        if env_val := getenv("GLING_DEEPGRAM_SMART_FORMAT"):
            kwargs["deepgram_smart_format"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_DEEPGRAM_PUNCTUATE"):
            kwargs["deepgram_punctuate"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_DEEPGRAM_FILLER_WORDS"):
            kwargs["deepgram_filler_words"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_DEEPGRAM_UTTERANCES"):
            kwargs["deepgram_utterances"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_DEEPGRAM_UTT_SPLIT"):
            try:
                kwargs["deepgram_utt_split"] = float(env_val)
            except ValueError:
                pass
        if env_val := getenv("GLING_DEEPGRAM_UTTERANCE_WINDOW_MIN_DURATION"):
            try:
                kwargs["deepgram_utterance_window_min_duration"] = float(env_val)
            except ValueError:
                pass
        if env_val := getenv("ASSEMBLYAI_API_KEY"):
            kwargs["assemblyai_api_key"] = env_val
        if env_val := getenv("GLING_ASSEMBLYAI_MODEL"):
            kwargs["assemblyai_model"] = env_val
        if env_val := getenv("GLING_ASSEMBLYAI_SPEAKER_LABELS"):
            kwargs["assemblyai_speaker_labels"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_ASSEMBLYAI_FORMAT_TEXT"):
            kwargs["assemblyai_format_text"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_ASSEMBLYAI_PUNCTUATE"):
            kwargs["assemblyai_punctuate"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_ASSEMBLYAI_DISFLUENCIES"):
            kwargs["assemblyai_disfluencies"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_ASSEMBLYAI_LANGUAGE_DETECTION"):
            kwargs["assemblyai_language_detection"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_LLM_PROVIDER"):
            kwargs["llm_provider"] = env_val
        if env_val := getenv("GLING_LLM_MODEL"):
            kwargs["llm_model"] = env_val
        if env_val := getenv("GLING_LLM_CUT_REFINE"):
            kwargs["llm_cut_refine"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_LLM_CUT_MAX_RATIO"):
            kwargs["llm_cut_max_ratio"] = float(env_val)
        if env_val := getenv("GLING_LLM_CUT_MIN_DURATION"):
            kwargs["llm_cut_min_duration"] = float(env_val)
        if env_val := getenv("GLING_LLM_CUT_ALLOW_SINGLE_WORDS"):
            kwargs["llm_cut_allow_single_words"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_LLM_CUT_MAX_DURATION"):
            kwargs["llm_cut_max_duration"] = float(env_val)
        if env_val := getenv("GLING_LLM_CUT_EXTEND_SEC"):
            kwargs["llm_cut_extend_sec"] = float(env_val)
        if env_val := getenv("GLING_LLM_ALLOW_UNBOUNDED_CUTS"):
            kwargs["llm_allow_unbounded_cuts"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_LLM_WINDOW_SLACK_SEC"):
            kwargs["llm_window_slack_sec"] = float(env_val)
        if env_val := getenv("GLING_LLM_PAUSE_BOUNDARY_SEC"):
            kwargs["llm_pause_boundary_sec"] = float(env_val)
        if env_val := getenv("GLING_FILLER_WAVEFORM_EXPAND"):
            kwargs["filler_waveform_expand"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_FILLER_WAVEFORM_WINDOW_SEC"):
            kwargs["filler_waveform_window_sec"] = float(env_val)
        if env_val := getenv("GLING_FILLER_WAVEFORM_MIN_SILENCE_SEC"):
            kwargs["filler_waveform_min_silence_sec"] = float(env_val)
        if env_val := getenv("GLING_FILLER_WAVEFORM_MAX_EXTRA_SEC"):
            kwargs["filler_waveform_max_extra_sec"] = float(env_val)
        if env_val := getenv("GLING_FILLER_WAVEFORM_THRESHOLD_DB"):
            kwargs["filler_waveform_threshold_db"] = float(env_val)
        if env_val := getenv("GLING_PAUSE_WAVEFORM_VALIDATE"):
            kwargs["pause_waveform_validate"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_PAUSE_WAVEFORM_MIN_SILENCE_SEC"):
            kwargs["pause_waveform_min_silence_sec"] = float(env_val)
        if env_val := getenv("GLING_PAUSE_WAVEFORM_THRESHOLD_DB"):
            kwargs["pause_waveform_threshold_db"] = float(env_val)
        if env_val := getenv("GLING_PAUSE_WAVEFORM_QUIET_RATIO"):
            kwargs["pause_waveform_quiet_ratio"] = float(env_val)
        if env_val := getenv("GLING_TRANSCRIPTION_AUDIO_SAMPLE_RATE"):
            kwargs["transcription_audio_sample_rate"] = int(env_val)
        if env_val := getenv("GLING_TRANSCRIPTION_AUDIO_CHANNELS"):
            kwargs["transcription_audio_channels"] = int(env_val)
        if env_val := getenv("GLING_TRANSCRIPTION_AUDIO_FORMAT"):
            kwargs["transcription_audio_format"] = env_val
        if env_val := getenv("GLING_MIN_KEEP_DURATION_SEC"):
            kwargs["min_keep_duration_sec"] = float(env_val)
        if env_val := getenv("GLING_SEMANTIC_REDUNDANCY_SIMILARITY"):
            kwargs["semantic_redundancy_similarity"] = float(env_val)
        if env_val := getenv("GLING_RAMBLING_MIN_DURATION"):
            kwargs["rambling_min_duration"] = float(env_val)
        if env_val := getenv("GLING_RAMBLING_UNIQUE_TOKEN_RATIO"):
            kwargs["rambling_unique_token_ratio"] = float(env_val)
        if env_val := getenv("GLING_LOUDNESS_TARGET_LUFS"):
            kwargs["loudness_target_lufs"] = float(env_val)
        if env_val := getenv("GLING_LOUDNESS_MAX_DEVIATION"):
            kwargs["loudness_max_deviation"] = float(env_val)
        if env_val := getenv("GLING_LOUDNESS_MAX_LRA"):
            kwargs["loudness_max_lra"] = float(env_val)
        if env_val := getenv("GLING_AUDIO_LOUDNESS_NORMALIZE"):
            kwargs["audio_loudness_normalize"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_AUDIO_LOUDNESS_NORM_LRA"):
            kwargs["audio_loudness_norm_lra"] = float(env_val)
        if env_val := getenv("GLING_AUDIO_LOUDNESS_NORM_TRUE_PEAK"):
            kwargs["audio_loudness_norm_true_peak"] = float(env_val)
        if env_val := getenv("GLING_LLM_ADDITIONAL_PROMPT"):
            kwargs["llm_additional_prompt"] = env_val
        if env_val := getenv("GLING_LLM_TRANSCRIPT_MAX_CHARS"):
            parsed = int(env_val)
            kwargs["llm_transcript_max_chars"] = parsed if parsed > 0 else None
        if env_val := getenv("GLING_LLM_REASONING_EFFORT"):
            lowered = env_val.lower()
            if lowered in {"minimal", "low", "medium", "high"}:
                kwargs["llm_reasoning_effort"] = lowered
        if env_val := getenv("GLING_LLM_VERBOSITY"):
            lowered = env_val.lower()
            if lowered in {"low", "medium", "high"}:
                kwargs["llm_verbosity"] = lowered
        if env_val := getenv("GLING_RENDER_VIDEO_CODEC"):
            kwargs["render_video_codec"] = env_val
        if env_val := getenv("GLING_RENDER_VIDEO_CRF"):
            kwargs["render_video_crf"] = int(env_val)
        if env_val := getenv("GLING_RENDER_VIDEO_PRESET"):
            kwargs["render_video_preset"] = env_val
        if env_val := getenv("GLING_RENDER_AUDIO_CODEC"):
            kwargs["render_audio_codec"] = env_val
        if env_val := getenv("GLING_RENDER_AUDIO_BITRATE"):
            kwargs["render_audio_bitrate"] = env_val
        if env_val := getenv("GLING_RENDER_PIX_FMT"):
            kwargs["render_pix_fmt"] = env_val
        if env_val := getenv("GLING_AUDIO_TRANSITION_MODE"):
            if env_val in {"fade", "crossfade", "smart"}:
                kwargs["audio_transition_mode"] = env_val
        if env_val := getenv("GLING_AUDIO_FADE_DEFAULT_SEC"):
            kwargs["audio_fade_default_sec"] = float(env_val)
        if env_val := getenv("GLING_AUDIO_CROSSFADE_SEC"):
            kwargs["audio_crossfade_sec"] = float(env_val)
        if env_val := getenv("GLING_AUDIO_TRANSITION_MIN_CLIP_RATIO"):
            kwargs["audio_transition_min_clip_ratio"] = float(env_val)
        if env_val := getenv("GLING_AUDIO_LOUDNESS_MATCH"):
            kwargs["audio_loudness_match"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_AUDIO_TRANSITION_CURVE"):
            if env_val in {"linear", "sine", "log"}:
                kwargs["audio_transition_curve"] = env_val
        if env_val := getenv("GLING_AUDIO_FADE_FALLBACK_SEC"):
            kwargs["audio_fade_fallback_sec"] = float(env_val)
        if env_val := getenv("GLING_AUDIO_FADE_MICRO_CROSSFADE_SEC"):
            kwargs["audio_fade_micro_crossfade_sec"] = float(env_val)
        if env_val := getenv("GLING_PROTECTED_TERMS"):
            try:
                parsed = json.loads(env_val)
                kwargs["protected_terms"] = parsed
            except json.JSONDecodeError:
                pass
        if env_val := getenv("GLING_PROTECTED_PADDING_SEC"):
            kwargs["protected_padding_sec"] = float(env_val)
        if env_val := getenv("GLING_BROLL_PROVIDER"):
            kwargs["broll_provider"] = env_val
        if env_val := getenv("PEXELS_API_KEY"):
            kwargs["pexels_api_key"] = env_val
        if env_val := getenv("GLING_LOG_LEVEL"):
            kwargs["log_level"] = env_val.upper()
        if env_val := getenv("GLING_LOG_TO_STDOUT"):
            kwargs["log_to_stdout"] = env_val.lower() in {"1", "true", "yes", "on"}
        if env_val := getenv("GLING_LOG_MAX_CHARS"):
            kwargs["log_max_chars"] = int(env_val)
        if env_val := getenv("GLING_LOG_STORE_LLM"):
            kwargs["log_store_llm"] = env_val.lower() in {"1", "true", "yes", "on"}
        return cls(**kwargs)


__all__ = ["PipelineConfig"]
