"""Compatibility entry point for pinned WildChat preparation."""
from promptwork.loaders.wildchat import (REVISION, sha256_file, language_labels,
    shard_patterns, sampled, filter_rows, build_manifest, output_path,
    existing_output, prepare_files, main)

if __name__ == '__main__':
    main()
