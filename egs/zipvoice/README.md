# ZipVoice Recipe

This recipe contains the following examples:

- Training ZipVoice on Emilia from scratch, see [run_emilia.sh](run_emilia.sh)
- Training ZipVoice on LibriTTS from scratch, see [run_libritts.sh](run_libritts.sh).
- Training ZipVoice on custom datasets (any language) from scratch, see [run_custom.sh](run_custom.sh).
- Training a single-speaker model for text-only synthesis, see [run_single.sh](run_single.sh).
- Fine-tuning pre-trained ZipVoice on custom datasets (any language), see [run_finetune.sh](run_finetune.sh).
- Evaluate TTS models with objective metrics reported in ZipVoice paper, see [run_eval.sh](run_eval.sh).

> **NOTE:**  [run_emilia.sh](run_emilia.sh) is the most complete example, which covers: data preparation, ZipVoice trainnig, ZipVoice-Distill training, onnx export, and inference with all PyTorch and ONNX models.

>  **NOTE:** For evaluation, first install packages from [../../requirements_eval.txt](../../requirements_eval.txt)
> 
> `pip install -r ../../requirements_eval.txt`

## Single-speaker training

Follow the [installation instructions](../../README.md#installation), then run
the commands below from `egs/zipvoice`. Use recordings of **one speaker** and
hold out separate utterances for validation.

Create `data/raw/single_train.tsv` and `data/raw/single_dev.tsv` without headers.
Use one row per utterance with a unique ID, transcript and audio path separated
by tabs. For a segment of a longer file, append the start and end times in seconds.

```text
utt001	Hello there.	/audio/001.wav
utt002	How are you?	/audio/session.wav	2.5	4.8
```

```bash
bash run_single.sh
```

Stages 1–3 prepare 24 kHz features, tokenize both splits and build the vocabulary
from training text. Stage 4 trains [ZipVoice Small](conf/zipvoice_small.json)
for 60,000 updates on one GPU. Stage 5 averages the last two checkpoint intervals.
The recipe uses characters by default. For English or Chinese phonemes, pass
`--tokenizer emilia`. For other languages, try `--tokenizer espeak --lang de`
with the appropriate language code. Pass `--token-file path/to/tokens.txt`
to reuse an existing vocabulary and preserve its token IDs.

Both training commands accept the same data options. `--dataset` selects the
manifest layout, `--tokenizer` converts text to tokens, and `--token-file` maps
those tokens to IDs. The TSV recipe explicitly uses `--dataset custom` with
`--train-manifest` and `--dev-manifest`. For a single-speaker subset in the
Emilia or LibriTTS layout, use `train_zipvoice_single` with the corresponding
`--dataset` and `--manifest-dir`. Choose a vocabulary that covers the tokens
in your data and use the same mapping for inference.

- The recipe keeps clips between 1 and 25 seconds. Adjust `--min-len` and `--max-len` as needed.
- Reduce `--max-duration` if a batch exceeds GPU memory. Set `--world-size` for multiple GPUs.
- Use `--stop-stage 3` to prepare data only and `--stage 4` to train from prepared data.
  Reuse the same tokenizer and language options. Use a fresh `--data-dir` and
  `--exp-dir` when changing datasets because preparation reuses existing manifests.

For a quick pipeline check, run three updates in a separate experiment directory.
This produces `exp/smoke/iter-3-avg-2.pt`. Use a full training run to assess speech quality.

```bash
bash run_single.sh --exp-dir exp/smoke --nj 1 --num-workers 0 \
    --num-iters 3 --save-every-n 1 --average-period 1
```

### Synthesize without a prompt

```bash
PYTHONPATH=../.. python3 -m zipvoice.bin.infer_zipvoice_single \
    --model-dir exp/zipvoice_single \
    --checkpoint-name iter-60000-avg-2.pt \
    --text "Hello there." --res-wav-path hello.wav
```

For batch synthesis, replace `--text` and `--res-wav-path` with
`--test-list test.tsv --res-dir results`. Each row contains an output name
(without `.wav`), a tab and the text. Vocos downloads on first use, or pass
`--vocoder-path` with a local Vocos directory.

Keep `model.json` and `tokens.txt` with the checkpoint. The trainer saves the
tokenizer, feature scale and mean frames per token in `model.json`. Inference
estimates duration from that mean and the number of tokens. Use `--speed 1.1`
for faster speech or `--frames-per-token` to override the estimate. Regular
zero-shot ZipVoice checkpoints use a different decoder and cannot be used here.
