"""
This file reads the texts in given manifest and save the new cuts with phoneme tokens.
"""

import argparse
import glob
import logging
from concurrent.futures import ProcessPoolExecutor as Pool
from pathlib import Path

from lhotse import load_manifest_lazy

from zipvoice.tokenizer.tokenizer import add_tokens


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--source",
        type=str,
        help="The source manifest file.",
    )

    parser.add_argument(
        "--dest",
        type=str,
        help="The destination manifest file.",
    )

    return parser.parse_args()


def prepare_tokens(input_file: Path, output_file: Path):
    logging.info(f"Processing {output_file}")
    if output_file.is_file():
        logging.info(f"{output_file} exists, skipping.")
        return

    def _prepare_cut(cut):
        # Each cut only contains one supervision
        assert len(cut.supervisions) == 1, (len(cut.supervisions), cut)
        if hasattr(cut.supervisions[0], "normalized_text"):
            cut.supervisions[0].text = cut.supervisions[0].normalized_text
        return cut

    try:
        cut_set = load_manifest_lazy(input_file)
        cut_set = cut_set.map(_prepare_cut)
        cut_set = add_tokens(cut_set=cut_set, tokenizer="emilia")
        cut_set.to_file(output_file)
    except Exception as e:
        logging.error(f"Manifest {input_file} failed with error: {e}")
        raise


if __name__ == "__main__":
    formatter = "%(asctime)s %(levelname)s [%(filename)s:%(lineno)d] %(message)s"
    logging.basicConfig(format=formatter, level=logging.INFO, force=True)

    args = get_args()
    input_file = Path(args.source)
    output_file = Path(args.dest)
    prepare_tokens(input_file, output_file)

    logging.info("Processing done.")
