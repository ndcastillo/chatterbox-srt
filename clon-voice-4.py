import os
import json
import argparse
from pathlib import Path

os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(".numba_cache").resolve()))

import torch
import torchaudio as ta

from chatterbox.tts_turbo import ChatterboxTurboTTS

DEFAULT_SUBTITLES_PATH = Path("./assets/subtitles/subtitles_video.json")
DEFAULT_AUDIO_PROMPT_PATH = Path("./assets/audio/voice-reference.wav")
DEFAULT_OUTPUT_DIR = Path("./output-option-4")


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


def load_segments(subtitles_path: Path) -> list[dict]:
    with subtitles_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    segments = data.get("segments")
    if not isinstance(segments, list):
        raise ValueError(f"No valid 'segments' list found in {subtitles_path}")

    return segments


def segment_filename(index: int, segment: dict) -> str:
    start = float(segment["start"])
    end = float(segment["end"])
    return f"segment_{index:03d}_{start:06.2f}-{end:06.2f}.wav"


def clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def build_generation_profiles(args: argparse.Namespace) -> list[dict]:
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
            "temperature": clamp(args.temperature - 0.10, 0.05, 2.0),
            "top_p": clamp(args.top_p - 0.05, 0.05, 1.0),
        },
        {
            **base,
            "temperature": clamp(args.temperature + 0.10, 0.05, 2.0),
            "top_p": clamp(args.top_p + 0.03, 0.05, 1.0),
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


def generate_best_duration_match(
    model: ChatterboxTurboTTS,
    text: str,
    target_duration: float,
    profiles: list[dict],
) -> tuple[torch.Tensor, float, dict]:
    best_wav = None
    best_duration = 0.0
    best_profile = profiles[0]
    best_error = float("inf")

    for attempt, profile in enumerate(profiles, start=1):
        wav = model.generate(text, **profile)
        wav = ensure_channel_first(wav)
        generated_duration = wav_duration_seconds(wav, model.sr)
        duration_error = abs(generated_duration - target_duration)

        print(
            "  "
            f"attempt {attempt}/{len(profiles)}: "
            f"{generated_duration:.2f}s "
            f"(delta {generated_duration - target_duration:+.2f}s), "
            f"temperature={profile['temperature']:.2f}, "
            f"top_p={profile['top_p']:.2f}, "
            f"top_k={profile['top_k']}, "
            f"repetition_penalty={profile['repetition_penalty']:.2f}"
        )

        if duration_error < best_error:
            best_wav = wav
            best_duration = generated_duration
            best_profile = profile
            best_error = duration_error

    if best_wav is None:
        raise RuntimeError("No audio was generated")

    return best_wav, best_duration, best_profile


def generate_segments(
    subtitles_path: Path,
    audio_prompt_path: Path,
    output_dir: Path,
    text_key: str,
    args: argparse.Namespace,
) -> None:
    if not subtitles_path.exists():
        raise FileNotFoundError(f"Subtitles JSON not found: {subtitles_path}")
    if not audio_prompt_path.exists():
        raise FileNotFoundError(f"Reference audio not found: {audio_prompt_path}")

    segments = load_segments(subtitles_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = get_device()
    print(f"Loading model on {device}...")
    model = ChatterboxTurboTTS.from_pretrained(device=device)
    model.prepare_conditionals(str(audio_prompt_path))

    profiles = build_generation_profiles(args)
    manifest = []
    for index, segment in enumerate(segments):
        text = str(segment.get(text_key) or segment.get("text") or "").strip()
        start = float(segment["start"])
        end = float(segment["end"])
        subtitle_duration = end - start

        if not text:
            print(f"Skipping segment {index}: empty text")
            continue
        if subtitle_duration <= 0:
            print(f"Skipping segment {index}: invalid duration {subtitle_duration:.3f}s")
            continue

        print(
            f"Generating segment {index + 1}/{len(segments)} "
            f"target={subtitle_duration:.2f}s: {text}"
        )
        wav, generated_duration, selected_profile = generate_best_duration_match(
            model=model,
            text=text,
            target_duration=subtitle_duration,
            profiles=profiles,
        )

        output_path = output_dir / segment_filename(index, segment)
        ta.save(str(output_path), wav, model.sr)

        manifest.append(
            {
                "id": segment.get("id", str(index)),
                "start": start,
                "end": end,
                "duration": subtitle_duration,
                "generated_duration": generated_duration,
                "duration_delta": generated_duration - subtitle_duration,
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
        description=(
            "Generate cloned-voice subtitle segments by trying model sampling "
            "settings and keeping the natural audio closest to each target duration."
        )
    )
    parser.add_argument("--subtitles", type=Path, default=DEFAULT_SUBTITLES_PATH)
    parser.add_argument("--voice", type=Path, default=DEFAULT_AUDIO_PROMPT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--text-key",
        default="text",
        help="Segment field to synthesize. Use 'text_en' for English when present.",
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
    return parser.parse_args()


if __name__ == "__main__":
    parsed_args = parse_args()
    generate_segments(
        subtitles_path=parsed_args.subtitles,
        audio_prompt_path=parsed_args.voice,
        output_dir=parsed_args.output,
        text_key=parsed_args.text_key,
        args=parsed_args,
    )
