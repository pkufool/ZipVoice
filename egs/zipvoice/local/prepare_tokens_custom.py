import argparse
import logging
from pathlib import Path
from typing import Optional

from lhotse import load_manifest_lazy

from zipvoice.tokenizer.tokenizer import get_tokenizer


def prepare_tokens(
    input_file: Path,
    output_file: Path,
    tokenizer: str = "emilia",
    lang: str = "en-us",
    token_file: Optional[Path] = None,
):
    """Tokenize one split and optionally write the training vocabulary."""
    if output_file.is_file():
        logging.info(f"Reusing {output_file}")
        cuts = load_manifest_lazy(output_file)
    else:
        encoder = get_tokenizer(tokenizer, lang=lang)

        def tokenize(cut):
            if len(cut.supervisions) != 1:
                raise ValueError(f"Expected one transcript for cut {cut.id}")
            sup = cut.supervisions[0]
            sup.text = getattr(sup, "normalized_text", None) or sup.text
            sup.tokens = encoder.texts_to_tokens([sup.text])[0]
            if not sup.tokens:
                raise ValueError(f"Empty token sequence for cut {cut.id}")
            return cut

        cuts = load_manifest_lazy(input_file).map(tokenize).to_eager()
        output_file.parent.mkdir(parents=True, exist_ok=True)
        cuts.to_file(output_file)

    if token_file is not None:
        vocab = {token for cut in cuts for token in cut.supervisions[0].tokens}
        vocab.discard("_")
        if not vocab:
            raise ValueError(f"No tokens found in {input_file}")
        token_file.parent.mkdir(parents=True, exist_ok=True)
        with token_file.open("w", encoding="utf-8") as f:
            for index, token in enumerate(["_"] + sorted(vocab)):
                f.write(f"{token}\t{index}\n")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    parser = argparse.ArgumentParser(description=prepare_tokens.__doc__)
    parser.add_argument(
        "--source", type=Path, required=True, help="Input cut manifest."
    )
    parser.add_argument("--dest", type=Path, required=True, help="Tokenized manifest.")
    parser.add_argument(
        "--tokenizer",
        choices=["simple", "emilia", "espeak", "libritts"],
        default="emilia",
    )
    parser.add_argument("--lang", default="en-us", help="Language for espeak.")
    parser.add_argument(
        "--tokens", type=Path, help="Write tokens.txt for the training split."
    )
    args = parser.parse_args()
    prepare_tokens(args.source, args.dest, args.tokenizer, args.lang, args.tokens)
