"""Run with python -m unittest discover -s tests. No checkpoints required."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from zipvoice.models.zipvoice import ZipVoice
from zipvoice.utils.edit import (
    aligned_times,
    edit_audio,
    find_mfa_model_dir,
    is_edit_request,
    split_transcript,
)
from zipvoice.utils.feature import VocosFbank


def alignment(labels):
    intervals = [
        SimpleNamespace(text=word, start=i / 10, end=(i + 1) / 10)
        for i, word in enumerate(labels)
    ]
    return SimpleNamespace(tiers=[SimpleNamespace(name="words", intervals=intervals)])


class EditTest(unittest.TestCase):
    def test_braces_trigger_automatic_edit(self):
        parser = Mock()
        parser.error.side_effect = ValueError
        args = SimpleNamespace(
            edit_start=None,
            edit_end=None,
            edit_duration=None,
            mfa_model_dir=None,
            test_list=None,
            raw_evaluation=False,
            remove_long_sil=False,
            speed=1,
            prompt_wav="sample.wav",
            prompt_text="a b c",
            text="d",
        )
        self.assertFalse(is_edit_request(parser, args))
        for text in ("{a} b c", "a {b} c", "a b {c}."):
            args.prompt_text = text
            self.assertTrue(is_edit_request(parser, args))
        for text in ("a {b c", "a b} c", "{a b c}"):
            args.prompt_text = text
            with self.assertRaises(ValueError):
                is_edit_request(parser, args)

    @patch.dict(os.environ, {"ZIPVOICE_MFA_MODEL_DIR": ""})
    def test_mfa_discovery(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = root / "zipvoice"
            model.mkdir()
            en = root / "english-mfa-v3.1.0"
            zh = model / "zh-aishell3-pinyin"
            for folder in [en, zh]:
                folder.mkdir()
                (folder / "meta.json").touch()
                (folder / "lexicon.txt").touch()
            self.assertEqual(find_mfa_model_dir("a {b}", model), en)
            self.assertEqual(find_mfa_model_dir("{我}喜欢", model), zh)
            with patch("pathlib.Path.cwd", return_value=root):
                self.assertEqual(find_mfa_model_dir("a {b}"), en)
                with self.assertRaises(FileNotFoundError):
                    find_mfa_model_dir("{我}喜欢")
            os.environ["ZIPVOICE_MFA_MODEL_DIR"] = str(root / "custom")
            self.assertEqual(find_mfa_model_dir("a {b}", model), root / "custom")

    def test_alignment(self):
        parts = split_transcript("Run, run {run home} now!")
        result = alignment(["run", "run", "", "run", "", "home", "now"])
        self.assertEqual(aligned_times(parts, result), (0.3, 0.6))
        parts = split_transcript("我爱{北京}。你呢？")
        self.assertEqual(aligned_times(parts, alignment("我爱北京你呢")), (0.2, 0.4))
        for text in ["one {tw}o three", "one {four} three"]:
            with self.assertRaises(ValueError):
                aligned_times(
                    split_transcript(text), alignment(["one", "two", "three"])
                )
        with self.assertRaises(ValueError):
            aligned_times(parts, SimpleNamespace(tiers=[]))

    def test_first_and_last_words_with_pauses(self):
        result = alignment(["", "one", "two", "three", ""])
        first = split_transcript("  {one two} three.")
        last = split_transcript("one {two three}.")
        self.assertEqual(first[0], "")
        self.assertEqual(last[2], "")
        self.assertEqual(aligned_times(first, result), (0.1, 0.3))
        self.assertEqual(aligned_times(last, result), (0.2, 0.4))
        self.assertEqual(
            aligned_times(split_transcript("北京{你好}。"), alignment("北京你好")),
            (0.2, 0.4),
        )

    def test_invalid_marks(self):
        for text in ["a b c", "{a b}", " {a b}.", "a {!}", "a {} b", "a {b} {c} d"]:
            with self.assertRaises(ValueError):
                split_transcript(text)

    def test_decoder_sees_both_sides_and_only_new_tokens(self):
        model = Mock()
        model.forward_text_embed.return_value = (torch.arange(6).view(1, 6, 1), None)
        model.solver.sample.return_value = torch.arange(12).view(1, 12, 1)
        output = ZipVoice.sample_edit(
            model, [[7, 8], [9], [10, 11]], torch.ones(3, 1), torch.full((5, 1), 2.0), 4
        )
        model.forward_text_embed.assert_called_once_with([[7, 8, 9, 10, 11]])
        conditions = model.solver.sample.call_args.kwargs
        self.assertEqual(
            conditions["speech_condition"].flatten().tolist(),
            [1] * 3 + [0] * 4 + [2] * 5,
        )
        self.assertEqual(
            conditions["text_condition"].flatten().tolist(),
            [0, 0, 1] + [2] * 4 + [3, 3, 3, 4, 4],
        )
        self.assertFalse(conditions["padding_mask"].any())
        self.assertEqual(output.flatten().tolist(), [3, 4, 5, 6])

    def test_one_sided_decoder(self):
        model = Mock()
        model.forward_text_embed.return_value = (torch.arange(4).view(1, 4, 1), None)
        model.solver.sample.side_effect = lambda **kw: kw["text_condition"]
        empty, prompt = torch.empty(0, 1), torch.ones(3, 1)
        first = ZipVoice.sample_edit(model, [[], [1, 2], [3]], empty, prompt, 4)
        model.forward_text_embed.assert_called_with([[1, 2, 3]])
        self.assertEqual(first.flatten().tolist(), [0, 0, 1, 1])
        speech = model.solver.sample.call_args.kwargs["speech_condition"]
        self.assertEqual(speech.flatten().tolist(), [0] * 4 + [1] * 3)

        last = ZipVoice.sample_edit(model, [[1], [2, 3], []], prompt, empty, 4)
        self.assertEqual(last.flatten().tolist(), [1, 1, 2, 2])
        speech = model.solver.sample.call_args.kwargs["speech_condition"]
        self.assertEqual(speech.flatten().tolist(), [1] * 3 + [0] * 4)
        with self.assertRaises(ValueError):
            ZipVoice.sample_edit(model, [[], [1], []], empty, empty, 4)
        with self.assertRaises(ValueError):
            ZipVoice.sample_edit(model, [[], [1, 2], [3]], prompt, prompt, 4)

    @unittest.skipUnless(importlib.util.find_spec("onnxruntime"), "Optional ONNX")
    def test_onnx_edit(self):
        from zipvoice.bin.infer_zipvoice_onnx import OnnxModel

        model = Mock()
        model.run_text_encoder.return_value = torch.arange(5).view(1, 5, 1).float()
        model.run_fm_decoder.side_effect = lambda **kw: kw["text_condition"] - kw["x"]
        output = OnnxModel.sample_edit(
            model,
            [[1, 2], [3, 4], [5]],
            torch.ones(3, 1),
            torch.full((2, 1), 7.0),
            5,
            num_step=1,
        )
        tail, head, length, speed = model.run_text_encoder.call_args.args
        self.assertEqual(head.tolist(), [[1, 2]])
        self.assertEqual(tail.tolist(), [[3, 4, 5]])
        self.assertEqual((length.item(), speed.item()), (2, 1.0))
        speech = model.run_fm_decoder.call_args.kwargs["speech_condition"]
        self.assertEqual(speech.flatten().tolist(), [1] * 3 + [0] * 5 + [7] * 2)
        torch.testing.assert_close(
            output.flatten(), torch.tensor([2.0, 2.0, 2.0, 3.0, 3.0])
        )

        for tokens, left, right in [
            ([[], [1, 2], [3, 4, 5]], torch.empty(0, 1), torch.ones(4, 1)),
            ([[1, 2], [3, 4, 5], []], torch.ones(4, 1), torch.empty(0, 1)),
        ]:
            output = OnnxModel.sample_edit(model, tokens, left, right, 6, num_step=1)
            tail, head, length, _ = model.run_text_encoder.call_args.args
            self.assertEqual(head.tolist(), [[1, 2]])
            self.assertEqual(tail.tolist(), [[3, 4, 5]])
            self.assertEqual(length.item(), 2)
            self.assertEqual(output.shape, (6, 1))
            speech = model.run_fm_decoder.call_args.kwargs["speech_condition"]
            expected = torch.cat([left, torch.zeros(6, 1), right])
            torch.testing.assert_close(speech[0], expected)

    def test_one_sided_audio_and_centered_vocoder(self):
        model, tokenizer, vocoder = Mock(), Mock(), Mock()
        model.sample_edit.side_effect = lambda ids, left, right, n, **kw: left.new_ones(
            n, 100
        )
        tokenizer.texts_to_token_ids.side_effect = lambda texts: [[1] for _ in texts]
        # Centered iSTFT yields one fewer hop than the mel frame count.
        vocoder.decode.side_effect = (
            lambda mel: mel[:, 0, :-1].repeat_interleave(256, dim=1) / 100
        )
        waveform = torch.full((1, 16000), 0.2)
        args = dict(
            model=model,
            tokenizer=tokenizer,
            vocoder=vocoder,
            feature_extractor=VocosFbank(),
            device=torch.device("cpu"),
        )
        for times in [dict(end=0.25), dict(start=0, end=0.25)]:
            first = edit_audio(waveform, 16000, "{a} b", "d", **times, **args)
            tokenizer.texts_to_token_ids.assert_called_with(["d", " b"])
            ids, left, right, _ = model.sample_edit.call_args.args
            self.assertEqual(ids, [[], [1], [1]])
            self.assertEqual(left.shape, (0, 100))
            self.assertGreater(right.size(0), 0)
            self.assertEqual(first[0, 0], 0)
            self.assertTrue(torch.equal(first[:, 4000:], waveform[:, 4000:]))
        for times in [dict(start=0.75), dict(start=0.75, end=1)]:
            last = edit_audio(
                waveform, 16000, "a {b}.", "d", duration=0.327, **times, **args
            )
            tokenizer.texts_to_token_ids.assert_called_with(["a ", "d."])
            ids, left, right, _ = model.sample_edit.call_args.args
            self.assertEqual(ids, [[1], [1], []])
            self.assertGreater(left.size(0), 0)
            self.assertEqual(right.shape, (0, 100))
            self.assertEqual(last[0, -1], 0)
            self.assertEqual(last.size(1), 12000 + 5232)
            self.assertTrue(torch.equal(last[:, :12000], waveform[:, :12000]))

        with patch("zipvoice.utils.edit.align_span", return_value=(0.75, 1.005)):
            last = edit_audio(
                waveform, 16000, "a {b}.", "d?", mfa_model_dir="model", **args
            )
            self.assertEqual(last.size(), waveform.size())
            tokenizer.texts_to_token_ids.assert_called_with(["a ", "d?"])
        with patch.dict(os.environ, {"ZIPVOICE_MFA_MODEL_DIR": "model"}), patch(
            "zipvoice.utils.edit.align_span", return_value=(0.005, 0.25)
        ) as align:
            first = edit_audio(waveform, 16000, "{a} b", "d", **args)
            self.assertEqual(align.call_args.args[-1], Path("model"))
            self.assertTrue(torch.equal(first[:, :80], waveform[:, :80]))
            self.assertEqual(model.sample_edit.call_args.args[1].shape, (0, 100))

    def test_preserve_samples_at_source_rate(self):
        model, tokenizer, vocoder = Mock(), Mock(), Mock()
        model.sample_edit.side_effect = lambda ids, left, right, n, **kw: left.new_ones(
            n, 100
        )
        tokenizer.texts_to_token_ids.return_value = [[1], [2], [3]]
        vocoder.decode.side_effect = (
            lambda mel: mel[:, 0].repeat_interleave(256, dim=1) / 100
        )
        waveform = torch.full((1, 16000), 0.2)
        waveform[:, 4000:8000] = -0.4
        args = dict(
            model=model,
            tokenizer=tokenizer,
            vocoder=vocoder,
            feature_extractor=VocosFbank(),
            device=torch.device("cpu"),
        )

        for duration, count in [(None, 4000), (0.327, 5232)]:
            result = edit_audio(
                waveform,
                16000,
                "a {b} c",
                "d",
                start=0.25,
                end=0.5,
                duration=duration,
                **args
            )
            tokenizer.texts_to_token_ids.assert_called_with(["a ", "d", " c"])
            self.assertEqual(result.size(1), 12000 + count)
            self.assertTrue(torch.equal(result[:, :4000], waveform[:, :4000]))
            self.assertTrue(torch.equal(result[:, 4000 + count :], waveform[:, 8000:]))
            self.assertAlmostEqual(result[0, 5000].item(), 0.1, places=3)
            waveform[:, 4000:8000] = 0.9

        # Neither the old speech nor the requested duration changes the prompts.
        first, second = model.sample_edit.call_args_list
        for i in (1, 2):
            self.assertTrue(torch.equal(first.args[i], second.args[i]))

        for start, end in [(0, 0.5), (0.2, 1), (0.5, 0.4), (0.2, float("nan"))]:
            with self.assertRaises(ValueError):
                edit_audio(
                    waveform, 16000, "a {b} c", "d", start=start, end=end, **args
                )
