"""Prepare only WildFeedback's curated context histories; no preference answers."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from .wildchat import sha256_file
from ..hindsight.interactions import extract_interactions

REPO = 'microsoft/WildFeedback'
SOURCE_REVISION = '8b1a3e530b949d6aacfad6ba8912e209a05bc846'
REVISION = '33d02fbd1fca43c7192de3dbcc6ac67522b7c9bc'
FILE = 'wildfeedback/train/0000.parquet'


def output_path(out_dir):
    return Path(out_dir) / f'wildfeedback_curated_{REVISION[:8]}.jsonl'


def prepare_file(path, out_dir='data/wildfeedback_curated', force=False):
    """Stream the conversations column, apply fixed filters, write hash-sorted JSONL."""
    import pyarrow.parquet as pq
    path, output = Path(path), output_path(out_dir)
    manifest_path = output.with_suffix('.manifest.json')
    if not force and (output.exists() or manifest_path.exists()):
        raise FileExistsError('Curated output exists; use --force')
    checksum = sha256_file(path)
    print(f'Curated input: {path.stat().st_size} bytes; sha256={checksum}')
    counts = Counter()
    kept = {}
    for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=['conversations']):
        for raw in batch.column(0).to_pylist():
            counts['rows_scanned'] += 1
            turns = [{'role': {'human':'user','gpt':'assistant'}[m['from']], 'content': m['value']}
                     for m in (raw or []) if m.get('from') in ('human','gpt')
                     and isinstance(m.get('value'), str) and m['value'].strip()]
            counts['after_cleaning'] += 1
            if len(turns) < 3:
                continue
            counts['after_min_messages'] += 1
            if sum(len(t['content']) for t in turns) > 100000:
                continue
            counts['after_total_characters'] += 1
            if any(t['role'] == 'assistant' and len(t['content']) > 4096 for t in turns):
                continue
            counts['after_assistant_characters'] += 1
            canonical = json.dumps([(t['role'],t['content']) for t in turns],
                                   ensure_ascii=False, separators=(',', ':'))
            identifier = hashlib.sha256(canonical.encode()).hexdigest()[:32]
            conversation = {'id':identifier,'source':'wildfeedback-curated','language':'English','turns':turns}
            n = len(extract_interactions([conversation]))
            if not n:
                continue
            counts['after_interaction_filter'] += 1
            if identifier in kept:
                counts['duplicate_contexts'] += 1
                continue
            kept[identifier] = {'conversation_hash':identifier,'language':'English',
                                'turns':turns,'source':'wildfeedback-curated'}
            counts['interactions_written'] += n
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w', encoding='utf-8', newline='\n') as target:
        for identifier in sorted(kept):
            target.write(json.dumps(kept[identifier], ensure_ascii=False)+'\n')
    stages = ['rows_scanned','after_cleaning','after_min_messages','after_total_characters',
              'after_assistant_characters','after_interaction_filter','duplicate_contexts','interactions_written']
    manifest = {'repo':REPO,'source_revision':SOURCE_REVISION,'revision':REVISION,
                'input_file':FILE,'input_size_bytes':path.stat().st_size,'input_sha256':checksum,
                'counts':{k:counts[k] for k in stages},'dialogues_written':len(kept),
                'filters':{'min_messages':3,'max_total_characters':100000,'max_assistant_characters':4096,
                           'requires_hindsight_interaction':True},'output_sha256':sha256_file(output)}
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(f'Curated: loaded={counts["rows_scanned"]} written={len(kept)} interactions={counts["interactions_written"]}')
    return output, manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir',default='data/wildfeedback_curated')
    parser.add_argument('--force',action='store_true')
    args = parser.parse_args(argv)
    output = output_path(args.out_dir)
    if not args.force and (output.exists() or output.with_suffix('.manifest.json').exists()):
        raise FileExistsError('Curated output exists; use --force')
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(REPO,FILE,repo_type='dataset',revision=REVISION)
    prepare_file(path,args.out_dir,args.force)
