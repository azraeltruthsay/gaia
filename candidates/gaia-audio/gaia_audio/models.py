"""Pydantic request/response schemas for gaia-audio endpoints."""

from __future__ import annotations

from pydantic import BaseModel, Field

# ── Request schemas ──────────────────────────────────────────────────


class TranscribeRequest(BaseModel):
    """Audio bytes for transcription (sent as base64 or multipart)."""

    audio_base64: str | None = Field(None, description="Base64-encoded audio data")
    sample_rate: int = Field(16000, description="Sample rate of the audio")
    language: str | None = Field(None, description="Language hint (e.g. 'en')")


class SynthesizeRequest(BaseModel):
    """Text to synthesize into speech."""

    text: str = Field(..., description="Text to convert to speech")
    voice: str | None = Field(None, description="Voice ID or reference audio path")
    ref_text: str | None = Field(
        None,
        description=(
            "Transcription of the reference voice audio. Required by "
            "Qwen3-TTS-1.7B (PrimeSpeaker) in ICL mode; ignored by nano/espeak."
        ),
    )
    tier: str = Field("auto", description="TTS tier: 'auto', 'nano', or 'prime'")
    sample_rate: int = Field(24000, description="Desired output sample rate")


class RefineRequest(BaseModel):
    """Transcript text for nano-refinement."""

    text: str = Field(..., description="Raw transcript text")
    max_tokens: int = Field(2048, description="Maximum tokens to generate")


class AnalyzeAudioRequest(BaseModel):
    """Audio data for deep musical/environmental analysis."""

    audio_base64: str = Field(..., description="Base64-encoded audio data")
    sample_rate: int = Field(16000, description="Sample rate of the audio")


class HearRequest(BaseModel):
    """A clip for her hearing sense (hearing.py): measured and named."""

    audio_base64: str = Field(..., description="Base64-encoded audio (wav, mp3, flac, ogg, or anything ffmpeg reads)")
    sample_rate: int | None = Field(None, description="Only for raw PCM; encoded files carry their own")
    labels: bool = Field(True, description="Also name the sound with the AudioSet classifier")
    ask: list[str] | None = Field(
        None, description="Her own words to score against the clip (CLAP), e.g. ['a door closing']")


# ── Response schemas ─────────────────────────────────────────────────


class TranscribeResponse(BaseModel):
    """Transcription result with optional context metadata."""

    text: str
    language: str | None = None
    confidence: float = 0.0
    duration_seconds: float = 0.0
    latency_ms: float = 0.0
    segments: list[dict] = Field(default_factory=list, description="Per-segment metadata (timing, confidence, words)")
    context_markers: list[str] = Field(
        default_factory=list, description="Derived context signals (pace, pauses, noise)"
    )


class SynthesizeResponse(BaseModel):
    """Synthesis result (audio returned separately as streaming bytes)."""

    audio_base64: str
    sample_rate: int = 24000
    duration_seconds: float = 0.0
    latency_ms: float = 0.0
    engine_used: str = "nano_speaker"
    tier_used: str = "nano"


class RefineResponse(BaseModel):
    """Refinement result."""

    refined_text: str
    latency_ms: float = 0.0


class AnalyzeAudioResponse(BaseModel):
    """Result of deep audio analysis."""

    bpm: float
    key: str
    volume_db: float
    dynamic_range: float
    brightness: float
    semantic_tags: list[dict]
    latency_ms: float


class HearResponse(BaseModel):
    """What the clip measurably is, and the line she reads."""

    hud: str
    measured: dict
    labels: list[dict] = Field(default_factory=list)
    spans: list[dict] = Field(default_factory=list)
    asked: list[dict] = Field(default_factory=list)
    latency_ms: float = 0.0


class VoiceInfo(BaseModel):
    """Available voice metadata."""

    voice_id: str
    name: str
    engine: str
    language: str = "en"
    description: str = ""


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = "ok"
    service: str = "gaia-audio"
    version: str = "0.1.0"


class AudioStatusResponse(BaseModel):
    """Full status for dashboard."""

    state: str = "idle"
    gpu_mode: str = "idle"
    stt_model: str | None = None
    tts_engine: str | None = None
    vram_used_mb: float = 0.0
    muted: bool = False
    last_transcription: str | None = None
    last_synthesis_text: str | None = None
    queue_depth: int = 0
    events: list[AudioEventResponse] = []


class AudioEventResponse(BaseModel):
    """Single audio processing event for dashboard stream."""

    timestamp: str
    event_type: str
    detail: str = ""
    latency_ms: float = 0.0
