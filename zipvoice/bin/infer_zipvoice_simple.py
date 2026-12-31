#!/usr/bin/env python3
# Copyright         2025  Xiaomi Corp.        (authors: Han Zhu)
#
# See ../../../../LICENSE for clarification regarding multiple authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Iterator, Optional, Tuple

import safetensors.torch
import soundfile as sf
import torch
from lhotse.utils import fix_random_seed

from zipvoice.bin.infer_zipvoice import get_vocoder
from zipvoice.models.zipvoice_simple import ZipVoiceSimple
from zipvoice.tokenizer.tokenizer import Tokenizer, get_tokenizer
from zipvoice.utils.checkpoint import check_speaker_mapping, load_checkpoint
from zipvoice.utils.feature import VocosFbankConfig
from zipvoice.utils.infer import (
    batchify_tokens,
    chunk_tokens_punctuation,
    cross_fade_concat,
)


def get_parser():
    parser = argparse.ArgumentParser(
        description="Synthesize speech from text and a ZipVoice Simple speaker ID.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing model.json, tokens.txt and the checkpoint.",
    )
    parser.add_argument(
        "--checkpoint-name", default="model.pt", help="Checkpoint filename."
    )
    parser.add_argument(
        "--vocoder-path",
        type=Path,
        help="Local Vocos directory. Otherwise use charactr/vocos-mel-24khz.",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--list-speakers",
        action="store_true",
        help="List training speaker IDs and exit.",
    )
    inputs.add_argument("--text", help="Text to synthesize.")
    inputs.add_argument(
        "--test-list", type=Path, help="TSV with name, text and optional speaker ID."
    )
    parser.add_argument(
        "--speaker-id", help="Training speaker label, unless supplied in the TSV."
    )
    parser.add_argument(
        "--res-wav-path",
        type=Path,
        default=Path("result.wav"),
        help="Output WAV for --text.",
    )
    parser.add_argument(
        "--res-dir",
        type=Path,
        default=Path("results"),
        help="Output directory for --test-list.",
    )
    parser.add_argument(
        "--frames-per-token",
        type=float,
        help="Override the speaker's mean acoustic frames per token.",
    )
    parser.add_argument(
        "--tokenizer",
        choices=["simple", "emilia", "espeak", "libritts"],
        help="Override the training tokenizer.",
    )
    parser.add_argument("--lang", help="Override the training language for espeak.")
    parser.add_argument(
        "--feat-scale", type=float, help="Override the training feature scale."
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="Speech rate multiplier. Values above one speed up speech.",
    )
    parser.add_argument(
        "--num-step", type=int, default=8, help="Number of Euler steps."
    )
    parser.add_argument(
        "--guidance-scale",
        type=float,
        default=1.0,
        help="Classifier-free guidance scale. Set to zero to disable.",
    )
    parser.add_argument(
        "--t-shift", type=float, default=0.5, help="Time schedule shift in (0, 1]."
    )
    parser.add_argument(
        "--max-duration",
        type=float,
        default=100,
        help="Maximum estimated audio duration per batch in seconds.",
    )
    parser.add_argument(
        "--num-thread", type=int, default=1, help="Number of CPU threads."
    )
    parser.add_argument("--seed", type=int, default=666, help="Random seed.")
    return parser


def read_inputs(args: argparse.Namespace) -> Iterator[Tuple[Path, str, Optional[str]]]:
    """Yield output path, transcript and speaker label for each requested WAV."""
    if args.text is not None:
        yield args.res_wav_path, args.text, args.speaker_id
        return

    seen = set()
    with args.test_list.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            name, _, rest = line.rstrip("\r\n").partition("\t")
            text, sep, speaker = rest.partition("\t")
            if (
                not name
                or Path(name).name != name
                or not text.strip()
                or (sep and not speaker.strip())
                or "\t" in speaker
            ):
                raise ValueError(
                    f"{args.test_list}:{line_no}: expected name<TAB>text[<TAB>speaker]"
                )
            if name in seen:
                raise ValueError(f"Duplicate output name: {name}")
            seen.add(name)
            yield args.res_dir / f"{name}.wav", text, speaker.strip() or args.speaker_id
    if not seen:
        raise ValueError(f"Empty test list: {args.test_list}")


@torch.inference_mode()
def generate_sentence(
    text: str,
    model: ZipVoiceSimple,
    vocoder: torch.nn.Module,
    tokenizer: Tokenizer,
    frames_per_token: float,
    speed: float = 1.0,
    num_step: int = 8,
    guidance_scale: float = 1.0,
    t_shift: float = 0.5,
    feat_scale: float = 0.1,
    max_duration: float = 100,
    speaker_id: Optional[int] = None,
) -> torch.Tensor:
    """Synthesize text in duration-bounded batches and return mono audio (1, samples)."""
    sampling_rate = VocosFbankConfig.sampling_rate
    seconds_per_token = (
        frames_per_token * VocosFbankConfig.hop_length / sampling_rate / speed
    )
    max_tokens = max(1, int(min(25, max_duration) / seconds_per_token))
    tokens = tokenizer.texts_to_tokens([text.strip()])[0]
    chunks = chunk_tokens_punctuation(tokens, max_tokens)
    # A sentence without punctuation can still exceed the duration limit.
    chunks = [
        chunk[i : i + max_tokens]
        for chunk in chunks
        for i in range(0, len(chunk), max_tokens)
    ]
    ids = [seq for seq in tokenizer.tokens_to_token_ids(chunks) if seq]
    if not ids:
        raise ValueError("Text contains no tokens in the model vocabulary")

    batches, order = batchify_tokens(ids, max_duration, 0.0, seconds_per_token)
    wavs = []
    for batch in batches:
        durations = torch.tensor([len(seq) * frames_per_token for seq in batch])
        features, lengths = model.sample(
            tokens=batch,
            durations=durations,
            speaker_ids=(
                torch.full((len(batch),), speaker_id)
                if speaker_id is not None
                else None
            ),
            speed=speed,
            num_step=num_step,
            guidance_scale=guidance_scale,
            t_shift=t_shift,
        )
        features = features.transpose(1, 2) / feat_scale
        for mel, length in zip(features, lengths.tolist()):
            # Centered inverse STFT needs at least two frames.
            mel = mel[:, :length]
            if length == 1:
                mel = mel.expand(-1, 2)
            wavs.append(vocoder.decode(mel.unsqueeze(0)).clamp(-1, 1).cpu())

    ordered = [wav for _, wav in sorted(zip(order, wavs))]
    return cross_fade_concat(ordered, sample_rate=sampling_rate)


@torch.inference_mode()
def main():
    parser = get_parser()
    args = parser.parse_args()
    with (args.model_dir / "model.json").open() as f:
        config = json.load(f)
    defaults = config["inference"]
    speaker_to_id = defaults["speaker_to_id"]
    num_speakers = config["model"]["num_speakers"]
    if max(1, len(speaker_to_id)) != num_speakers:
        parser.error("Speaker mapping in model.json does not match num_speakers")
    if args.list_speakers:
        if speaker_to_id:
            for speaker in sorted(speaker_to_id):
                print(speaker)
        else:
            print("Single unlabeled voice. Omit --speaker-id.")
        return
    for key in ("tokenizer", "lang", "feat_scale"):
        if getattr(args, key) is None:
            setattr(args, key, defaults[key])
    for key in ("speed", "feat_scale", "max_duration"):
        value = getattr(args, key)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")

    torch.set_num_threads(args.num_thread)
    fix_random_seed(args.seed)
    tokenizer = get_tokenizer(args.tokenizer, args.model_dir / "tokens.txt", args.lang)
    model = ZipVoiceSimple(
        **config["model"], vocab_size=tokenizer.vocab_size, pad_id=tokenizer.pad_id
    )
    checkpoint = args.model_dir / args.checkpoint_name
    if checkpoint.suffix == ".safetensors":
        safetensors.torch.load_model(model, str(checkpoint))
    else:
        metadata = load_checkpoint(checkpoint, model=model, strict=True)
        check_speaker_mapping(metadata, speaker_to_id)
        del metadata

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    vocoder = None
    for path, text, speaker in read_inputs(args):
        if speaker is None and num_speakers > 1:
            parser.error("Provide --speaker-id or a speaker ID in each TSV row")
        if speaker is not None and speaker not in speaker_to_id:
            parser.error(f"Unknown speaker ID {speaker!r}. See --list-speakers.")
        rate = args.frames_per_token
        if rate is None:
            rate = (
                defaults["frames_per_token_by_speaker"][speaker]
                if speaker is not None
                else defaults["frames_per_token"]
            )
        if not math.isfinite(rate) or rate <= 0:
            parser.error("Provide a positive finite --frames-per-token")
        if vocoder is None:
            vocoder = get_vocoder(args.vocoder_path).to(device).eval()
        logging.info(
            f"Using {device}, speaker {speaker!r}, {rate:.3f} frames per token"
        )
        wav = generate_sentence(
            text=text,
            model=model,
            vocoder=vocoder,
            tokenizer=tokenizer,
            frames_per_token=rate,
            speaker_id=speaker_to_id[speaker] if num_speakers > 1 else None,
            speed=args.speed,
            num_step=args.num_step,
            guidance_scale=args.guidance_scale,
            t_shift=args.t_shift,
            feat_scale=args.feat_scale,
            max_duration=args.max_duration,
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, wav.squeeze(0).numpy(), VocosFbankConfig.sampling_rate)
        logging.info(f"Saved {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
