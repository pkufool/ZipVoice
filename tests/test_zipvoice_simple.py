import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import torch
from lhotse import CutSet, Recording, SupervisionSegment

from zipvoice.bin import infer_zipvoice_simple as infer
from zipvoice.bin.train_zipvoice import (
    get_parser,
    get_speaker_stats,
    main,
    split_libritts_cuts,
)
from zipvoice.models.modules.solver import DiffusionModel
from zipvoice.models.zipvoice import ZipVoice
from zipvoice.models.zipvoice_simple import ZipVoiceSimple
from zipvoice.tokenizer.tokenizer import SimpleTokenizer
from zipvoice.utils.checkpoint import check_speaker_mapping

RECIPE = Path(__file__).resolve().parents[1] / "egs" / "zipvoice"


@pytest.fixture
def config():
    config = json.loads((RECIPE / "conf/zipvoice_small.json").read_text())
    config["model"].update(
        fm_decoder_downsampling_factor=[1, 2, 1],
        fm_decoder_num_layers=[1, 1, 1],
        fm_decoder_cnn_module_kernel=[7, 3, 7],
        fm_decoder_dim=32,
        fm_decoder_feedforward_dim=64,
        text_encoder_num_layers=1,
        text_encoder_dim=32,
        text_encoder_feedforward_dim=64,
        time_embed_dim=32,
        text_embed_dim=32,
    )
    return config


@pytest.mark.parametrize("fixed_speakers", [False, True])
def test_data_options_are_independent_of_speaker_mode(fixed_speakers, monkeypatch):
    parser = get_parser(fixed_speakers)
    defaults = parser.parse_args([])
    assert defaults.dataset == "emilia"
    assert defaults.tokenizer == "emilia"
    assert defaults.token_file == "data/tokens_emilia.txt"

    args = parser.parse_args(
        ["--dataset", "libritts", "--tokenizer", "simple", "--token-file", "vocab.txt"]
    )
    assert (args.dataset, args.tokenizer, args.token_file) == (
        "libritts",
        "simple",
        "vocab.txt",
    )
    assert args.train_manifest is None and args.dev_manifest is None

    monkeypatch.setattr(sys, "argv", ["train", "--dataset", "custom"])
    with pytest.raises(SystemExit) as exc:
        main(fixed_speakers)
    assert exc.value.code == 2


def test_loss_and_padding(config):
    model = ZipVoiceSimple(**config["model"]).eval()
    assert model.fm_decoder.in_proj.in_features == 2 * model.feat_dim
    tokens = [[1, 2], [3, 4, 5]]
    lengths = torch.tensor([5, 8])
    condition, mask = model.forward_text_condition(tokens, lengths, 8)
    embed, _ = model.forward_text_embed(tokens)
    torch.testing.assert_close(condition[0, :5], embed[0, [0, 0, 0, 1, 1]])
    assert mask.sum().item() == 3

    features = torch.randn(2, 8, model.feat_dim)
    noise = torch.randn_like(features)
    time = torch.rand(2, 1, 1)
    loss = model(tokens, features, lengths, noise, time)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.embed.weight.grad.abs().sum() > 0
    features[mask] = 100
    torch.testing.assert_close(loss, model(tokens, features, lengths, noise, time))


@pytest.mark.parametrize("guidance_scale", [0.0, 1.0])
def test_sample(config, guidance_scale):
    model = ZipVoiceSimple(**config["model"]).eval()
    features, lengths = model.sample(
        [[1, 2], [3]],
        torch.tensor([9.1, 6.0]),
        speed=2,
        num_step=2,
        guidance_scale=guidance_scale,
    )
    assert lengths.tolist() == [5, 3]
    assert features.shape == (2, 5, model.feat_dim)
    assert torch.isfinite(features).all()
    with pytest.raises(ValueError, match="speed"):
        model.sample([[1]], [3], speed=0)
    with pytest.raises(ValueError, match="at least one token"):
        model.sample([[]], [3])
    with pytest.raises(ValueError, match="one duration"):
        model.sample([[1], [2]], [3])


def test_fixed_speaker_conditioning(config):
    model = ZipVoiceSimple(**config["model"], num_speakers=3).eval()
    tokens = [[1, 2], [1, 2]]
    lengths = torch.tensor([5, 8])
    ids = torch.tensor([2, 0])
    condition, mask = model.forward_text_condition(tokens, lengths, 8, ids)
    assert not condition[mask].any()
    weights = model.speaker_embed.weight
    torch.testing.assert_close(
        condition[0, 0] - condition[1, 0], weights[2] - weights[0]
    )

    features = torch.randn_like(condition)
    args = (tokens, features, lengths, torch.randn_like(features), torch.rand(2, 1, 1))
    loss = model(*args, speaker_ids=ids)
    loss.backward()
    assert torch.isfinite(loss)
    assert weights.grad.abs().sum(dim=1).gt(0).tolist() == [True, False, True]
    torch.testing.assert_close(
        model(*args, speaker_ids=ids, condition_drop_ratio=1.0),
        model(*args, speaker_ids=ids.flip(0), condition_drop_ratio=1.0),
    )

    def sample(speaker_ids):
        torch.manual_seed(0)
        return model.sample(tokens, lengths, num_step=2, speaker_ids=speaker_ids)[0]

    assert not torch.allclose(sample(ids), sample(ids.flip(0)))
    for invalid in (None, ids[:1], ids[:, None]):
        with pytest.raises(ValueError, match="one speaker ID"):
            sample(invalid)


def test_guidance_with_and_without_speech(config):
    model = ZipVoice(**config["model"])
    assert model.fm_decoder.in_proj.in_features == 3 * model.feat_dim

    def velocity(t, xt, text_condition, speech_condition, padding_mask):
        if speech_condition is None:
            return text_condition
        return text_condition + speech_condition

    model.forward_fm_decoder = velocity
    solver = DiffusionModel(model)
    x = torch.ones(1, 3, 1)
    for t in (torch.tensor(0.25), torch.tensor(0.75)):
        # Text-only guidance has the same strength at every step.
        torch.testing.assert_close(solver(t, x, x, None, guidance_scale=1.0), x * 2)
        # Prompted ZipVoice doubles early text guidance and drops later prompts.
        expected = 5 if t < 0.5 else 6
        actual = solver(t, x, x, 2 * x, guidance_scale=1.0)
        torch.testing.assert_close(actual, x * expected)


def test_training_rate_and_validation(tmp_path):
    def cut(name, duration, tokens, speaker="a"):
        path = tmp_path / f"{name}.wav"
        sf.write(path, np.zeros(round(duration * 24000)), 24000)
        cut = Recording.from_file(path).to_cut()
        cut.supervisions.append(
            SupervisionSegment(
                id=name,
                recording_id=name,
                start=0,
                duration=duration,
                speaker=speaker,
                custom={"tokens": tokens},
            )
        )
        return cut

    train = [cut("first", 1.024, [1, 2]), cut("second", 2.048, [1])]
    dev = [cut("dev", 1.024, [1])]
    assert get_speaker_stats(train, dev) == (96, {"a": 96})
    other = cut("other", 1.024, [1, 2], "b")
    with pytest.raises(ValueError, match="absent from training"):
        get_speaker_stats(train, [other])
    with pytest.raises(ValueError, match="unlabeled"):
        get_speaker_stats(train + [cut("missing", 1.0, [1], None)], dev)
    with pytest.raises(ValueError, match="in-vocabulary"):
        get_speaker_stats(train, [cut("unknown", 1.0, [])])
    with pytest.raises(ValueError, match="No train cuts"):
        get_speaker_stats([], dev)

    train_cuts, dev_cuts = split_libritts_cuts(CutSet.from_cuts(train + [other]))
    assert list(train_cuts.ids) == ["first", "other"]
    assert list(dev_cuts.ids) == ["second"]
    assert get_speaker_stats(train_cuts, dev_cuts) == (48, {"a": 48, "b": 48})


def test_long_text_and_unknown_tokens(tmp_path):
    vocab = tmp_path / "tokens.txt"
    vocab.write_text("_\t0\na\t1\nb\t2\n")
    tokenizer = SimpleTokenizer(vocab)

    class Model:
        def sample(self, tokens, durations, **kwargs):
            assert max(map(len, tokens)) <= 3
            assert kwargs["speaker_ids"].tolist() == [2] * len(tokens)
            features = torch.tensor([seq[0] for seq in tokens])[:, None, None] / 10
            return features.expand(-1, int(durations.max()), 1), durations.long()

    class Vocoder:
        def decode(self, mel):
            return mel[:, 0, :].repeat_interleave(256, dim=-1)

    def generate(text):
        return infer.generate_sentence(
            text,
            Model(),
            Vocoder(),
            tokenizer,
            frames_per_token=30,
            speaker_id=2,
            max_duration=1.0,
            feat_scale=1.0,
        )

    wav = generate("aaabb")
    assert wav[0, 0].item() == pytest.approx(0.1)
    assert wav[0, -1].item() == pytest.approx(0.2)
    with pytest.raises(ValueError, match="vocabulary"):
        generate("xyz")


@pytest.mark.parametrize("multi_speaker", [False, True])
def test_recipe_and_inference(tmp_path, config, monkeypatch, capsys, multi_speaker):
    raw = tmp_path / "raw"
    raw.mkdir()
    for split, text in [("train", "aa b"), ("dev", "ba")]:
        path = raw / f"{split}.wav"
        sf.write(path, np.zeros(24576), 24000)  # 96 frames
        row = f"{split}\t{text}\t{path}"
        if multi_speaker:
            row += "\treader"
            if split == "train":
                other = raw / "other.wav"
                sf.write(other, np.zeros(49152), 24000)
                row += f"\nother\tab\t{other}\t0\t1.024\t0019"
        (raw / f"simple_{split}.tsv").write_text(row + "\n")
    model_config = tmp_path / "tiny.json"
    model_config.write_text(json.dumps(config))
    exp = tmp_path / "exp"
    subprocess.run(
        [
            "bash",
            "run_simple.sh",
            "--data-dir",
            str(tmp_path),
            "--exp-dir",
            str(exp),
            "--model-config",
            str(model_config),
            "--nj",
            "1",
            "--num-workers",
            "0",
            "--num-iters",
            "3",
            "--save-every-n",
            "1",
            "--average-period",
            "1",
        ],
        cwd=RECIPE,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PATH": f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}",
        },
        check=True,
    )
    metadata = json.loads((exp / "model.json").read_text())["inference"]
    assert metadata["frames_per_token"] == (32 if multi_speaker else 24)
    assert metadata["tokenizer"] == "simple"
    assert not (exp / "checkpoint-4.pt").exists()
    assert not list(exp.glob("epoch-*.pt"))

    class DummyVocoder(torch.nn.Module):
        def decode(self, mel):
            return mel.mean(1).repeat_interleave(256, dim=1)

    monkeypatch.setattr(infer, "get_vocoder", lambda path: DummyVocoder())
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    output = tmp_path / "audio"
    test_list = tmp_path / "test.tsv"
    cli = [
        "infer_zipvoice_simple",
        "--model-dir",
        str(exp),
        "--checkpoint-name",
        "iter-3-avg-2.pt",
    ]
    mapping = {"0019": 0, "reader": 1} if multi_speaker else {}
    checkpoint = torch.load(exp / cli[-1], map_location="cpu", weights_only=True)
    assert checkpoint["speaker_to_id"] == metadata["speaker_to_id"] == mapping
    if multi_speaker:
        assert metadata["frames_per_token_by_speaker"] == {"reader": 24, "0019": 48}
        with pytest.raises(ValueError, match="speaker IDs"):
            check_speaker_mapping(checkpoint, {"0019": 1, "reader": 0})
        monkeypatch.setattr(sys, "argv", cli + ["--list-speakers"])
        infer.main()
        assert capsys.readouterr().out.splitlines() == ["0019", "reader"]
        for extra in ([], ["--speaker-id", "unknown"]):
            monkeypatch.setattr(sys, "argv", cli + ["--text", "a"] + extra)
            with pytest.raises(SystemExit) as exc:
                infer.main()
            assert exc.value.code == 2
        test_list.write_text("one\ta\ntwo\tbb\t0019\n")
        cli.extend(["--speaker-id", "reader"])
    else:
        test_list.write_text("one\ta\ntwo\tbb\n")
    monkeypatch.setattr(
        sys,
        "argv",
        cli
        + [
            "--test-list",
            str(test_list),
            "--res-dir",
            str(output),
            "--speed",
            "2",
        ],
    )
    infer.main()
    assert sf.info(output / "one.wav").samplerate == 24000
    assert sf.info(output / "one.wav").frames == 12 * 256
    expected_frames = 48 if multi_speaker else 24
    assert sf.info(output / "two.wav").frames == expected_frames * 256
