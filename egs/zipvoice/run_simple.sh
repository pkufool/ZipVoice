#!/usr/bin/env bash
# Train a prompt-free ZipVoice model for a fixed set of speakers.
set -euo pipefail

export PYTHONPATH="../../${PYTHONPATH:+:$PYTHONPATH}"
stage=1
stop_stage=5
data_dir=data
exp_dir=exp/zipvoice_simple
model_config=conf/zipvoice_small.json
tokenizer=simple
token_file=
lang=en-us
nj=4
world_size=1
num_workers=4
max_duration=200
min_len=1
max_len=25
num_iters=60000
lr_hours=2500
save_every_n=5000
average_period=200
avg=2

help_message="Usage: bash run_simple.sh [--stage 1] [--stop-stage 5] [--tokenizer simple]
Read simple_train.tsv and simple_dev.tsv in <data-dir>/raw.
Use tab-separated ID, text, WAV path, optional start/end times and optional speaker ID.
Pass --token-file PATH to reuse a vocabulary instead of building one.
Stages: 1 manifests, 2 features, 3 tokens, 4 training, 5 averaging."
. ./utils/parse_options.sh

manifests=$data_dir/manifests
fbank=$data_dir/fbank
tokenized=$data_dir/simple/$tokenizer-$lang

if (( stage <= 1 && stop_stage >= 1 )); then
    for split in train dev; do
        python3 -m zipvoice.bin.prepare_dataset \
            --tsv-path "$data_dir/raw/simple_$split.tsv" \
            --prefix simple --subset "$split" --output-dir "$manifests" \
            --num-jobs "$nj"
    done
fi

if (( stage <= 2 && stop_stage >= 2 )); then
    for split in train dev; do
        python3 -m zipvoice.bin.compute_fbank \
            --source-dir "$manifests" --dest-dir "$fbank" \
            --dataset simple --subset "$split" --num-jobs "$nj"
    done
fi

if (( stage <= 3 && stop_stage >= 3 )); then
    prepare_split() {
        local split=$1
        shift
        python3 local/prepare_tokens_custom.py \
            --source "$fbank/simple_cuts_$split.jsonl.gz" \
            --dest "$tokenized/$split.jsonl.gz" \
            --tokenizer "$tokenizer" --lang "$lang" "$@"
    }
    if [[ -n $token_file ]]; then
        prepare_split train
    else
        prepare_split train --tokens "$tokenized/tokens.txt"
    fi
    prepare_split dev
fi

if (( stage <= 4 && stop_stage >= 4 )); then
    python3 -m zipvoice.bin.train_zipvoice_simple \
        --world-size "$world_size" --num-workers "$num_workers" \
        --num-iters "$num_iters" --lr-hours "$lr_hours" \
        --max-duration "$max_duration" --min-len "$min_len" --max-len "$max_len" \
        --save-every-n "$save_every_n" --average-period "$average_period" \
        --model-config "$model_config" --exp-dir "$exp_dir" \
        --tokenizer "$tokenizer" --lang "$lang" \
        --token-file "${token_file:-$tokenized/tokens.txt}" \
        --dataset custom \
        --train-manifest "$tokenized/train.jsonl.gz" \
        --dev-manifest "$tokenized/dev.jsonl.gz"
fi

if (( stage <= 5 && stop_stage >= 5 )); then
    python3 -m zipvoice.bin.generate_averaged_model \
        --model-name zipvoice_simple --exp-dir "$exp_dir" \
        --iter "$num_iters" --avg "$avg"
fi
