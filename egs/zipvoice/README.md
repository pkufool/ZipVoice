# ZipVoice Recipe

This recipe contains the following examples:

- Training ZipVoice on Emilia from scratch, see [run_emilia.sh](run_emilia.sh)
- Training ZipVoice on LibriTTS from scratch, see [run_libritts.sh](run_libritts.sh).
- Training ZipVoice on custom datasets (any language) from scratch, see [run_custom.sh](run_custom.sh).
- Training [ZipVoice Simple](#zipvoice-simple) for one or more known speakers.
- Fine-tuning pre-trained ZipVoice on custom datasets (any language), see [run_finetune.sh](run_finetune.sh).
- Evaluate TTS models with objective metrics reported in ZipVoice paper, see [run_eval.sh](run_eval.sh).

> **NOTE:**  [run_emilia.sh](run_emilia.sh) is the most complete example, which covers: data preparation, ZipVoice trainnig, ZipVoice-Distill training, onnx export, and inference with all PyTorch and ONNX models.

>  **NOTE:** For evaluation, first install packages from [../../requirements_eval.txt](../../requirements_eval.txt)
> 
> `pip install -r ../../requirements_eval.txt`

## ZipVoice Simple

ZipVoice Simple synthesizes speech without a reference recording. It learns a
speaker embedding for each training voice in a multi-speaker dataset. With
one voice, you can omit speaker IDs throughout. For zero-shot voice cloning,
use the regular ZipVoice recipes above.

Follow the [installation instructions](../../README.md#installation) and run
these commands from `egs/zipvoice`.

### LibriTTS

```bash
export PYTHONPATH="../../${PYTHONPATH:+:$PYTHONPATH}"
bash local/prepare_libritts.sh  # Skip if features and vocabulary are ready.
python3 -m zipvoice.bin.train_zipvoice_simple \
    --dataset libritts --manifest-dir data/fbank \
    --tokenizer simple --token-file data/tokens_libritts.txt \
    --num-epochs 60 --valid-by-epoch 1 --exp-dir exp/simple_libritts
python3 -m zipvoice.bin.generate_averaged_model \
    --model-name zipvoice_simple --exp-dir exp/simple_libritts --epoch 60 --avg 10
```

The trainer reads speaker IDs from the Lhotse supervisions. Since `dev-clean`
has different speakers, it holds out the second eligible utterance of each
speaker in the shuffled training manifest. Speakers with only one usable
utterance stay in training. For your own split, use `--dataset custom` with
`--train-manifest` and `--dev-manifest`. Every validation speaker must occur in
training after duration filtering.

### Custom recordings

Create `data/raw/simple_train.tsv` and `data/raw/simple_dev.tsv` without headers.
Use a unique utterance ID, transcript and audio path, separated by tabs. For
a segment, add start and end times in seconds. Append the speaker ID as the
last column on every row for multi-speaker data. Hold out separate recordings
for validation.

```text
utt001	Hello there.	/audio/001.wav	alice
utt002	How are you?	/audio/session.wav	2.5	4.8	bob
```

```bash
bash run_simple.sh
```

Stages 1–3 prepare 24 kHz features, tokenize both splits and build a training
vocabulary. Stage 4 trains [ZipVoice Small](conf/zipvoice_small.json) for
60,000 updates. Stage 5 produces `exp/zipvoice_simple/iter-60000-avg-2.pt`.

- The default tokenizer uses characters. For English or Chinese phonemes, pass
  `--tokenizer emilia`. For other languages, try `--tokenizer espeak --lang de`
  with the appropriate language code. Use `--token-file` to reuse a vocabulary.
- Adjust `--min-len` and `--max-len` to change the 1–25 second clip range. Reduce
  `--max-duration` for smaller batches or set `--world-size` for multiple GPUs.
- Use `--stop-stage 3` to prepare data and `--stage 4` to train from prepared data.
  Use fresh `--data-dir` and `--exp-dir` paths when changing datasets.

For a quick pipeline check, run three updates in a separate experiment directory.

```bash
bash run_simple.sh --exp-dir exp/smoke --nj 1 --num-workers 0 \
    --num-iters 3 --save-every-n 1 --average-period 1
```

### Synthesize without a prompt

Use the original training speaker label from `--list-speakers`. With one voice,
omit `--speaker-id`. For LibriTTS, use `exp/simple_libritts` and `epoch-60-avg-10.pt`.

```bash
export PYTHONPATH="../../${PYTHONPATH:+:$PYTHONPATH}"
python3 -m zipvoice.bin.infer_zipvoice_simple --model-dir exp/zipvoice_simple --list-speakers
python3 -m zipvoice.bin.infer_zipvoice_simple \
    --model-dir exp/zipvoice_simple --checkpoint-name iter-60000-avg-2.pt \
    --speaker-id alice --text "Hello there." --res-wav-path hello.wav
```

For batch synthesis, replace `--text` and `--res-wav-path` with
`--test-list test.tsv --res-dir results`. Supply an output name (without `.wav`)
and text per row, separated by a tab. An optional third column selects a
speaker for that row and overrides `--speaker-id`.

Keep `model.json` and `tokens.txt` with the checkpoint. The model config records
the speaker mapping and each speaker's mean frames per token. Use `--speed 1.1`
for faster speech or `--frames-per-token` to override the estimate. Vocos
downloads on first use, or pass `--vocoder-path` for a local copy.
