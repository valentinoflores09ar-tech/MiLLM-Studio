"""Entrenador de tokenizador Byte-Level BPE propio (16.384 tokens, español + código)."""

import argparse
from typing import List

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]


def train_bpe_tokenizer(
    input_files: List[str],
    output_path: str,
    vocab_size: int = 16384,
    min_frequency: int = 2,
):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train(input_files, trainer=trainer)
    tok.save(output_path)

    for idx, sp in enumerate(SPECIAL_TOKENS):
        assert tok.token_to_id(sp) == idx, f"Error en ID especial {sp}"
    assert tok.get_vocab_size() == vocab_size, f"Vocab inesperado: {tok.get_vocab_size()}"
    return tok


def main(argv=None):
    parser = argparse.ArgumentParser(description="Entrena tokenizador Byte-Level BPE propio.")
    parser.add_argument("--inputs", nargs="+", required=True, help="Archivos UTF-8 de entrenamiento")
    parser.add_argument("--output", required=True, help="Ruta de salida tokenizer.json")
    parser.add_argument("--vocab_size", type=int, default=16384)
    parser.add_argument("--min_frequency", type=int, default=2)
    args, _ = parser.parse_known_args(argv)

    tok = train_bpe_tokenizer(args.inputs, args.output, args.vocab_size, args.min_frequency)
    print(f"Tokenizador guardado en {args.output} ({tok.get_vocab_size():,} tokens)", flush=True)


if __name__ == "__main__":
    main()
