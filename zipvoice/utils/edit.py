"""Single-span editing of mono recordings with ZipVoice and ZipVoice-Distill."""

import logging
import math
import os
import re
from pathlib import Path
from typing import Optional, Tuple

import torch
import torchaudio


def add_edit_arguments(parser):
    group = parser.add_argument_group(
        "Voice editing",
        "Mark the old words with {braces} in --prompt-text. Use --text for "
        "the replacement. MFA finds the timestamps automatically.",
    )
    group.add_argument(
        "--edit-start",
        type=float,
        help="Manual start in seconds (omit for automatic alignment)",
    )
    group.add_argument(
        "--edit-end",
        type=float,
        help="Manual exclusive end in seconds (omit for automatic alignment)",
    )
    group.add_argument(
        "--edit-duration", type=float, help="New duration in seconds (default: keep)"
    )
    group.add_argument(
        "--mfa-model-dir", help="Override the automatically selected MFA directory"
    )


def is_edit_request(parser, args):
    options = args.edit_start, args.edit_end, args.edit_duration, args.mfa_model_dir
    marked = any(c in (args.prompt_text or "") for c in "{}")
    if not marked and all(v is None for v in options):
        return False
    if args.test_list or args.raw_evaluation or args.remove_long_sil or args.speed != 1:
        parser.error("Editing requires one recording, no silence trimming and speed 1")
    if not (args.prompt_wav and args.prompt_text and args.text and args.text.strip()):
        parser.error("Editing requires --prompt-wav, --prompt-text and --text")
    try:
        left, _, right = split_transcript(args.prompt_text)
    except ValueError as ex:
        parser.error(str(ex))
    if args.edit_start is not None or args.edit_end is not None:
        if args.mfa_model_dir is not None:
            parser.error("Use either MFA or manual timestamps")
        if (left and args.edit_start is None) or (right and args.edit_end is None):
            parser.error("Supply both manual boundaries or omit both for MFA")
    return True


def split_transcript(transcript: str) -> Tuple[str, str, str]:
    match = re.fullmatch(r"([^{}]*)\{([^{}]+)\}([^{}]*)", transcript)
    if not match or not any(c.isalnum() for c in match[2]):
        raise ValueError("Mark one span of words, e.g. 'I like {red} apples.'")
    left, old, right = match.groups()
    # Keep the full transcript for MFA without treating punctuation as speech.
    if not any(c.isalnum() for c in left):
        left, old = "", left + old
    if not any(c.isalnum() for c in right):
        old, right = old + right, ""
    if not (left or right):
        raise ValueError("Keep some speech and transcript before or after the edit")
    return left, old, right


def aligned_times(parts: Tuple[str, str, str], result) -> Tuple[float, float]:
    """Match complete aligned words, preserving the position of repeated phrases."""

    def key(text):
        return "".join(c for c in text.casefold() if c.isalnum())

    left, old, right = map(key, parts)
    if not old or not (left or right):
        raise ValueError("Alignment requires marked words and at least one context")

    words = next((t.intervals for t in result.tiers if t.name == "words"), [])
    # Index the normalized transcript by word boundaries. Silence intervals have
    # no label. A mark inside a word must not silently select the whole word.
    starts, ends = {}, {}
    labels = []
    position = 0
    for interval in words:
        label = key(interval.text)
        if label:
            starts[position] = interval.start
            labels.append(label)
            position += len(label)
            ends[position] = interval.end

    if (
        "".join(labels) != left + old + right
        or len(left) not in starts
        or len(left + old) not in ends
    ):
        raise ValueError(
            "MFA could not match the marked words. Check the transcript or use manual times."
        )
    return starts[len(left)], ends[len(left + old)]


def find_mfa_model_dir(transcript, zipvoice_model_dir=None):
    """Look for a local MFA release matching the original recording's script."""
    override = os.environ.get("ZIPVOICE_MFA_MODEL_DIR")
    if override:
        return Path(override)

    chinese = re.search(
        r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U0002ffff]", transcript
    )
    name = "zh-aishell3-pinyin" if chinese else "english-mfa-v3.1.0"
    roots = []
    if zipvoice_model_dir:
        folder = Path(zipvoice_model_dir).absolute()
        roots.extend([folder, folder.parent])
    roots.append(Path.cwd())
    for root in roots:
        candidate = root / name
        if (candidate / "meta.json").is_file() and (
            candidate / "lexicon.txt"
        ).is_file():
            return candidate
    raise FileNotFoundError(
        f"Automatic editing requires {name}. Extract it in the working directory "
        f"from https://github.com/k2-fsa/sherpa-onnx/releases/download/fa-models/{name}.tar.bz2 "
        "or set ZIPVOICE_MFA_MODEL_DIR to an installed model."
    )


def align_span(waveform, sample_rate, parts, model_dir):
    try:
        from sherpa_onnx import ForcedAligner, ForcedAlignerConfig
    except ImportError as ex:
        raise ImportError(
            "Install sherpa-onnx with ForcedAligner support or supply manual times"
        ) from ex

    config = ForcedAlignerConfig()
    config.model_dir = str(model_dir)
    config.lexicon = str(Path(model_dir) / "lexicon.txt")
    if not config.validate():
        raise ValueError(f"Invalid MFA model or lexicon in {model_dir}")
    aligner = ForcedAligner(config)
    stream = aligner.create_stream()
    stream.accept_waveform(sample_rate, waveform.squeeze(0).numpy())
    return aligned_times(parts, aligner.compute(stream, "".join(parts)))


@torch.inference_mode()
def edit_audio(
    waveform: torch.Tensor,
    sample_rate: int,
    transcript: str,
    replacement: str,
    *,
    model,
    vocoder,
    tokenizer,
    feature_extractor,
    device: torch.device,
    start: Optional[float] = None,
    end: Optional[float] = None,
    mfa_model_dir: Optional[str] = None,
    zipvoice_model_dir: Optional[str] = None,
    duration: Optional[float] = None,
    num_step: int = 16,
    guidance_scale: float = 1.0,
    t_shift: float = 0.5,
    target_rms: float = 0.1,
    feat_scale: float = 0.1,
) -> torch.Tensor:
    """Replace {marked words} in a (1, samples) CPU waveform at its native rate.

    By default MFA locates the marked words. Set mfa_model_dir to override
    model discovery or supply manual [start, end) times in seconds.
    By default the new audio occupies the old sample range. Only the replacement
    is resampled back to the source rate. No silence trimming is applied.
    """
    if waveform.ndim != 2 or waveform.size(0) != 1 or sample_rate <= 0:
        raise ValueError(
            "Voice editing requires a mono recording and valid sample rate"
        )
    parts = split_transcript(transcript)
    replacement = replacement.strip()
    if not any(c.isalnum() for c in replacement):
        raise ValueError("Expected words in the replacement text")
    if not parts[2] and replacement[-1].isalnum():
        # Keep the sentence ending with the replacement for final intonation.
        ending = parts[1].rstrip()[-1]
        if ending in ".!?。！？":
            replacement += ending
    length = waveform.size(1) / sample_rate
    if start is None and end is None:
        if mfa_model_dir is None:
            mfa_model_dir = find_mfa_model_dir(transcript, zipvoice_model_dir)
        logging.info("Aligning marked words with MFA model %s", mfa_model_dir)
        start, end = align_span(waveform, sample_rate, parts, mfa_model_dir)
        # MFA rounds word boundaries to frames. The last may extend past EOF.
        if not parts[2] and length < end <= length + 0.01:
            end = length
    else:
        if mfa_model_dir is not None:
            raise ValueError("Use either MFA or manual timestamps")
        if not parts[0] and start is None:
            start = 0.0
        if not parts[2] and end is None:
            end = length
    if start is None or end is None or not 0 <= start < end <= length:
        raise ValueError("Expected 0 <= start < end <= recording duration")
    if duration is not None and not (math.isfinite(duration) and duration > 0):
        raise ValueError("Replacement duration must be finite and positive")
    if (
        not all(map(math.isfinite, (t_shift, feat_scale, target_rms, guidance_scale)))
        or num_step <= 0
        or t_shift <= 0
        or feat_scale <= 0
        or target_rms < 0
    ):
        raise ValueError("Invalid sampling or normalization settings")

    # Round positive half-sample ties up, as in the native runtime.
    def sample_index(seconds):
        return math.floor(seconds * sample_rate + 0.5)

    begin, stop = sample_index(start), sample_index(end)
    count = stop - begin if duration is None else sample_index(duration)
    config = feature_extractor.config
    rate, hop = config.sampling_rate, config.hop_length
    if begin >= stop or count <= 0:
        raise ValueError("Edit and replacement must each span at least one sample")
    logging.info(
        "Replacing samples [%d, %d) with %d samples at %d Hz",
        begin,
        stop,
        count,
        sample_rate,
    )

    # Retain any leading/trailing silence outside the aligned words, but only
    # condition on sides with speech. Extract them separately to avoid leakage.
    prefix, suffix = waveform[:, :begin], waveform[:, stop:]
    contexts = [
        audio for audio, text in ((prefix, parts[0]), (suffix, parts[2])) if text
    ]
    if min(a.numel() for a in contexts) * rate / sample_rate <= config.n_fft // 2:
        raise ValueError(
            "Each side with transcript needs enough audio for feature extraction"
        )
    energy = sum(a.square().sum() for a in contexts)
    rms = math.sqrt(energy.item() / sum(a.numel() for a in contexts))
    if not (math.isfinite(rms) and rms > 0):
        raise ValueError("The surrounding audio is silent or invalid")
    gain = max(1.0, target_rms / rms)

    def features(audio, text):
        if not text:
            return waveform.new_empty((0, config.n_mels), device=device)
        audio = torchaudio.functional.resample(audio * gain, sample_rate, rate)
        return (
            feature_extractor.extract(audio, sampling_rate=rate).to(device) * feat_scale
        )

    left, right = features(prefix, parts[0]), features(suffix, parts[2])
    texts = [t for t in (parts[0], replacement, parts[2]) if t]
    tokens = tokenizer.texts_to_token_ids(texts)
    frames = math.ceil(count * rate / (sample_rate * hop))
    if len(tokens) != len(texts) or not all(tokens):
        raise ValueError("Failed to tokenize the replacement or context")
    if not parts[0]:
        tokens = [[], *tokens]
    elif not parts[2]:
        tokens = [*tokens, []]
    if len(tokens[1]) > frames:
        raise ValueError("Replacement too long. Check text and --edit-duration")
    middle = model.sample_edit(
        tokens,
        left,
        right,
        frames,
        num_step=num_step,
        guidance_scale=guidance_scale,
        t_shift=t_shift,
    )

    # Centered iSTFT produces (frames - 1) hops. At EOF repeat the last
    # predicted frame for Vocos only, so the last hop is fully reconstructed.
    tail = right if right.size(0) else middle[-1:]
    mel = torch.cat([left, middle, tail]).T.unsqueeze(0) / feat_scale
    decoded = vocoder.decode(mel).cpu()
    offset = left.size(0) * hop
    patch = decoded[:, offset : offset + frames * hop] / gain
    patch = torchaudio.functional.resample(patch, rate, sample_rate)[:, :count].clone()
    if patch.size(1) != count or not torch.isfinite(patch).all():
        raise ValueError("Vocoder produced invalid or insufficient audio")

    # Crossfade inside the edit. At file boundaries fade to/from silence.
    fade = min(sample_index(0.005), (stop - begin) // 2, count // 2)
    if fade:
        weight = torch.linspace(0, 1, fade)
        first = waveform[:, begin : begin + fade] if begin else waveform.new_zeros(fade)
        last = (
            waveform[:, stop - fade : stop]
            if stop < waveform.size(1)
            else waveform.new_zeros(fade)
        )
        patch[:, :fade] = torch.lerp(first, patch[:, :fade], weight)
        patch[:, -fade:] = torch.lerp(last, patch[:, -fade:], weight.flip(0))
    return torch.cat([prefix, patch, suffix], dim=1)


def run_edit(args, model, vocoder, tokenizer, feature_extractor, device):
    # Explicit float WAV output avoids quantizing the untouched samples.
    import soundfile as sf

    samples, sr = sf.read(args.prompt_wav, dtype="float32", always_2d=True)
    edited = edit_audio(
        torch.from_numpy(samples.T),
        sr,
        args.prompt_text,
        args.text,
        model=model,
        vocoder=vocoder,
        tokenizer=tokenizer,
        feature_extractor=feature_extractor,
        device=device,
        start=args.edit_start,
        end=args.edit_end,
        duration=args.edit_duration,
        mfa_model_dir=args.mfa_model_dir,
        zipvoice_model_dir=args.model_dir,
        num_step=args.num_step,
        guidance_scale=args.guidance_scale,
        t_shift=args.t_shift,
        target_rms=args.target_rms,
        feat_scale=args.feat_scale,
    )
    sf.write(args.res_wav_path, edited.numpy().T, sr, format="WAV", subtype="FLOAT")
    logging.info("Saved edit to %s", args.res_wav_path)
