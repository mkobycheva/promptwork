"""Compatibility entry point for the common local Gaussian scoring pipeline."""
from promptwork import SentenceTransformerEmbedder
from promptwork.loaders.__main__ import (CONFIGS, CachingEmbedder, sha256_file,
    version, select_rows, select_dialogues, gaussian_main)


def main():
    """Delegate while preserving the existing replaceable embedder boundary."""
    gaussian_main(embedder_class=SentenceTransformerEmbedder)


if __name__ == '__main__':
    main()
