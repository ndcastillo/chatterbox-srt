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
DEFAULT_OUTPUT_DIR = Path("./output")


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


def generate_segments(
    subtitles_path: Path,
    audio_prompt_path: Path,
    output_dir: Path,
    text_key: str,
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

        print(f"Generating segment {index + 1}/{len(segments)} ({subtitle_duration:.2f}s): {text}")
        wav = model.generate(text)
        wav = ensure_channel_first(wav)
        generated_duration = wav_duration_seconds(wav, model.sr)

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
        description="Generate one cloned-voice audio file per subtitle segment."
    )
    parser.add_argument("--subtitles", type=Path, default=DEFAULT_SUBTITLES_PATH)
    parser.add_argument("--voice", type=Path, default=DEFAULT_AUDIO_PROMPT_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--text-key",
        default="text",
        help="Segment field to synthesize. Use 'text_en' for English when present.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    generate_segments(
        subtitles_path=args.subtitles,
        audio_prompt_path=args.voice,
        output_dir=args.output,
        text_key=args.text_key,
    )
