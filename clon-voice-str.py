import os
import json
import argparse
import re
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".numba_cache").resolve()))

import torch
import torchaudio as ta

from chatterbox.mtl_tts import ChatterboxMultilingualTTS
from chatterbox.tts_turbo import ChatterboxTurboTTS

DEFAULT_SUBTITLES_PATH = Path("./assets/subtitles/subtitles_video_fr.srt")
DEFAULT_AUDIO_PROMPT_PATH = Path("./assets/audio/voice-reference.wav")
DEFAULT_OUTPUT_DIR = Path("./output-srt")
DEFAULT_SILENCE_THRESHOLD_RATIO = 0.02
DEFAULT_TRIM_PADDING_SECONDS = 0.05

TIMESTAMP_PATTERN = re.compile(
    r"(?P<start>\d{2}:\d{2}:\d{2},\d{3})\s*-->\s*"
    r"(?P<end>\d{2}:\d{2}:\d{2},\d{3})"
)


def get_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def ensure_channel_first(wav: torch.Tensor) -> torch.Tensor:
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)

    return wav


def wav_duration_seconds(wav: torch.Tensor, sample_rate: int) -> float:
    return wav.shape[-1] / sample_rate


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def trim_edge_silence(
    wav: torch.Tensor,
    sample_rate: int,
    threshold_ratio: float,
    padding_seconds: float,
) -> torch.Tensor:
    mono_abs = wav.abs().mean(dim=0)
    peak = mono_abs.max().item()
    threshold = max(peak * threshold_ratio, 1e-4)
    voiced_indices = (mono_abs > threshold).nonzero(as_tuple=False).flatten()

    if voiced_indices.numel() == 0:
        return wav

    padding_samples = int(round(padding_seconds * sample_rate))
    start = max(0, voiced_indices[0].item() - padding_samples)
    end = min(wav.shape[-1], voiced_indices[-1].item() + padding_samples + 1)
    return wav[..., start:end]


def pad_to_duration(wav: torch.Tensor, sample_rate: int, duration_seconds: float) -> torch.Tensor:
    target_samples = max(1, int(round(duration_seconds * sample_rate)))
    current_samples = wav.shape[-1]

    if current_samples >= target_samples:
        return wav

    padding = target_samples - current_samples
    return torch.nn.functional.pad(wav, (0, padding))


def build_generation_profiles(args: argparse.Namespace) -> list[dict]:
    if args.model == "multilingual":
        base = {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "cfg_weight": args.cfg_weight,
            "exaggeration": args.exaggeration,
            "min_p": args.min_p,
        }
        profiles = [
            base,
            {
                **base,
                "cfg_weight": clamp(args.cfg_weight - 0.15, 0.0, 1.5),
            },
            {
                **base,
                "cfg_weight": clamp(args.cfg_weight + 0.15, 0.0, 1.5),
            },
            {
                **base,
                "temperature": clamp(args.temperature + 0.10, 0.05, 2.0),
            },
            {
                **base,
                "repetition_penalty": clamp(args.repetition_penalty + 0.10, 1.0, 2.0),
            },
        ]
    else:
        base = {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": args.top_k,
            "repetition_penalty": args.repetition_penalty,
        }
        profiles = [
            base,
            {
                **base,
                "temperature": clamp(args.temperature + 0.10, 0.05, 2.0),
                "top_p": clamp(args.top_p + 0.03, 0.05, 1.0),
            },
            {
                **base,
                "temperature": clamp(args.temperature - 0.10, 0.05, 2.0),
                "top_p": clamp(args.top_p - 0.05, 0.05, 1.0),
            },
            {
                **base,
                "repetition_penalty": clamp(args.repetition_penalty + 0.10, 1.0, 2.0),
            },
            {
                **base,
                "repetition_penalty": clamp(args.repetition_penalty - 0.10, 1.0, 2.0),
            },
        ]

    return profiles[: max(1, args.attempts_per_segment)]


def timing_score(generated_duration: float, target_duration: float) -> float:
    delta = generated_duration - target_duration
    if delta <= 0:
        return abs(delta)

    return delta * 3


def load_tts_model(args: argparse.Namespace, device: str):
    if args.model == "multilingual":
        model = ChatterboxMultilingualTTS.from_pretrained(
            device=device,
            t3_model=args.multilingual_t3_model,
        )
    else:
        model = ChatterboxTurboTTS.from_pretrained(device=device)

    model.prepare_conditionals(str(args.voice))
    return model


def generate_wav(model, text: str, profile: dict, args: argparse.Namespace) -> torch.Tensor:
    if args.model == "multilingual":
        return model.generate(
            text,
            language_id=args.language_id,
            **profile,
        )

    return model.generate(text, **profile)


def generate_best_timed_wav(
    model,
    text: str,
    target_duration: float,
    profiles: list[dict],
    args: argparse.Namespace,
) -> tuple[torch.Tensor, float, float, dict]:
    best_wav = None
    best_raw_duration = 0.0
    best_speech_duration = 0.0
    best_profile = profiles[0]
    best_score = float("inf")

    for attempt, profile in enumerate(profiles, start=1):
        wav = generate_wav(model, text, profile, args)
        wav = ensure_channel_first(wav)
        raw_duration = wav_duration_seconds(wav, model.sr)

        if not args.keep_silence:
            wav = trim_edge_silence(
                wav=wav,
                sample_rate=model.sr,
                threshold_ratio=args.silence_threshold_ratio,
                padding_seconds=args.trim_padding,
            )

        speech_duration = wav_duration_seconds(wav, model.sr)
        score = timing_score(speech_duration, target_duration)

        print(
            "  "
            f"attempt {attempt}/{len(profiles)}: "
            f"raw={raw_duration:.2f}s, speech={speech_duration:.2f}s, "
            f"delta={speech_duration - target_duration:+.2f}s, "
            f"temperature={profile['temperature']:.2f}, "
            f"top_p={profile['top_p']:.2f}, "
            f"repetition_penalty={profile['repetition_penalty']:.2f}, "
            f"cfg_weight={profile.get('cfg_weight', 0.0):.2f}"
        )

        if score < best_score:
            best_wav = wav
            best_raw_duration = raw_duration
            best_speech_duration = speech_duration
            best_profile = profile
            best_score = score

    if best_wav is None:
        raise RuntimeError("No audio was generated")

    return best_wav, best_raw_duration, best_speech_duration, best_profile


def parse_srt_timestamp(timestamp: str) -> float:
    hours_text, minutes_text, rest = timestamp.split(":")
    seconds_text, milliseconds_text = rest.split(",")

    hours = int(hours_text)
    minutes = int(minutes_text)
    seconds = int(seconds_text)
    milliseconds = int(milliseconds_text)

    return hours * 3600 + minutes * 60 + seconds + milliseconds / 1000


def load_srt_segments(subtitles_path: Path) -> list[dict]:
    content = subtitles_path.read_text(encoding="utf-8-sig")
    blocks = re.split(r"\n\s*\n", content.strip())
    segments = []

    for fallback_index, block in enumerate(blocks):
        lines = [line.strip() for line in block.splitlines() if line.strip()]
        if len(lines) < 2:
            continue

        timestamp_line_index = None
        timestamp_match = None
        for line_index, line in enumerate(lines):
            timestamp_match = TIMESTAMP_PATTERN.search(line)
            if timestamp_match:
                timestamp_line_index = line_index
                break

        if timestamp_line_index is None or timestamp_match is None:
            continue

        subtitle_id = lines[0] if timestamp_line_index > 0 else str(fallback_index)
        text_lines = lines[timestamp_line_index + 1 :]
        text = " ".join(text_lines).strip()

        if not text:
            continue

        start = parse_srt_timestamp(timestamp_match.group("start"))
        end = parse_srt_timestamp(timestamp_match.group("end"))
        segments.append(
            {
                "id": subtitle_id,
                "start": start,
                "end": end,
                "text": text,
            }
        )

    if not segments:
        raise ValueError(f"No valid SRT segments found in {subtitles_path}")

    return segments


def segment_filename(index: int, segment: dict) -> str:
    start = float(segment["start"])
    end = float(segment["end"])
    return f"segment_{index:03d}_{start:06.2f}-{end:06.2f}.wav"


def generate_segments(
    subtitles_path: Path,
    audio_prompt_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> None:
    if not subtitles_path.exists():
        raise FileNotFoundError(f"SRT subtitles not found: {subtitles_path}")
    if not audio_prompt_path.exists():
        raise FileNotFoundError(f"Reference audio not found: {audio_prompt_path}")

    segments = load_srt_segments(subtitles_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    args.voice = audio_prompt_path
    print(f"Loading {args.model} model on {device}...")
    model = load_tts_model(args, device)

    profiles = build_generation_profiles(args)
    manifest = []
    for index, segment in enumerate(segments):
        text = str(segment["text"]).strip()
        start = float(segment["start"])
        end = float(segment["end"])
        subtitle_duration = end - start

        if subtitle_duration <= 0:
            print(f"Skipping segment {index}: invalid duration {subtitle_duration:.3f}s")
            continue

        print(
            f"Generating segment {index + 1}/{len(segments)} "
            f"({subtitle_duration:.2f}s): {text}"
        )
        wav, raw_duration, speech_duration, selected_profile = generate_best_timed_wav(
            model=model,
            text=text,
            target_duration=subtitle_duration,
            profiles=profiles,
            args=args,
        )
        wav = pad_to_duration(wav, model.sr, subtitle_duration)
        saved_duration = wav_duration_seconds(wav, model.sr)

        output_path = output_dir / segment_filename(index, segment)
        ta.save(str(output_path), wav, model.sr)

        manifest.append(
            {
                "id": segment["id"],
                "start": start,
                "end": end,
                "duration": subtitle_duration,
                "raw_generated_duration": raw_duration,
                "speech_duration": speech_duration,
                "saved_duration": saved_duration,
                "duration_delta": saved_duration - subtitle_duration,
                "speech_duration_delta": speech_duration - subtitle_duration,
                "generation_profile": selected_profile,
                "text": text,
                "audio": str(output_path),
            }
        )

    manifest_path = output_dir / "segments_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as file:
        json.dump({"segments": manifest}, file, ensure_ascii=False, indent=2)

    print(f"Done. Generated {len(manifest)} files in {output_dir}")
    print(f"Manifest: {manifest_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate cloned-voice audio files from SRT subtitle segments."
    )
    parser.add_argument("--subtitles", type=Path, default=DEFAULT_SUBTITLES_PATH)
    parser.add_argument("--voice", type=Path, default=DEFAULT_AUDIO_PROMPT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--model",
        choices=["turbo", "multilingual"],
        default="turbo",
        help="Use turbo for English-only speed, or multilingual for language/accent control.",
    )
    parser.add_argument(
        "--language-id",
        default="en",
        help="Language/accent tag for multilingual mode, for example en or es.",
    )
    parser.add_argument(
        "--multilingual-t3-model",
        default=None,
        help="Optional multilingual T3 checkpoint selector, for example v3.",
    )
    parser.add_argument(
        "--attempts-per-segment",
        type=int,
        default=3,
        help="Number of natural generations to try per subtitle segment.",
    )
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--repetition-penalty", type=float, default=1.2)
    parser.add_argument(
        "--cfg-weight",
        "--accent-strength",
        dest="cfg_weight",
        type=float,
        default=0.5,
        help=(
            "Multilingual only. Higher values follow the reference voice/accent more; "
            "lower values follow the language tag more."
        ),
    )
    parser.add_argument(
        "--exaggeration",
        type=float,
        default=0.5,
        help="Multilingual only. Expressiveness control.",
    )
    parser.add_argument(
        "--min-p",
        type=float,
        default=0.05,
        help="Multilingual only. Sampling control.",
    )
    parser.add_argument(
        "--keep-silence",
        action="store_true",
        help="Keep leading and trailing silence from the model output.",
    )
    parser.add_argument(
        "--silence-threshold-ratio",
        type=float,
        default=DEFAULT_SILENCE_THRESHOLD_RATIO,
        help="Relative amplitude threshold used to trim edge silence.",
    )
    parser.add_argument(
        "--trim-padding",
        type=float,
        default=DEFAULT_TRIM_PADDING_SECONDS,
        help="Seconds of margin to keep before and after detected speech.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_segments(
        subtitles_path=args.subtitles,
        audio_prompt_path=args.voice,
        output_dir=args.output,
        args=args,
    )
