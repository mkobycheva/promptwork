"""Two-pass per-language sampling; only IDs/languages/counts survive pass one."""
from collections import Counter
import random
from .reader import read_jsonl


def select_metadata(rows, languages='all', n_per_language=25, top_languages=5,
                    seed=42, min_turns=4, max_turns=20):
    """Return compact selected records in the historical sample order."""
    counts = Counter(row['language'] for row in rows)
    if languages.strip().casefold() == 'all':
        used = sorted(counts, key=lambda label: (-counts[label], label))[:top_languages]
    else:
        requested = {label.strip().casefold() for label in languages.split(',') if label.strip()}
        used = sorted(label for label in counts if label.casefold() in requested)
    selected = []
    for language in used:
        candidates = sorted((row for row in rows if row['language'] == language and
                             min_turns <= row['n_turns'] <= max_turns), key=lambda row: row['id'])
        if len(candidates) < n_per_language:
            print(f'{language}: only {len(candidates)} eligible dialogues; taking all (requested {n_per_language})')
            chosen = candidates
        else:
            chosen = random.Random(f'{seed}:{language}').sample(candidates, n_per_language)
        selected.extend(chosen)
    return selected, used


def select_dialogues(path, languages='all', n_per_language=25, top_languages=5,
                     seed=42, min_turns=4, max_turns=20):
    """Return (iterator, languages); pass two retains at most the selected texts."""
    metadata, seen = [], set()
    for row in read_jsonl(path):
        if row['id'] in seen:
            raise ValueError(f'{path}: Duplicate conversation_hash: {row["id"]}')
        seen.add(row['id'])
        metadata.append({'id': row['id'], 'language': row['language'], 'n_turns': len(row['turns'])})
    chosen, used = select_metadata(metadata, languages, n_per_language, top_languages,
                                    seed, min_turns, max_turns)
    ids = {row['id'] for row in chosen}
    def selected():
        found = {row['id']: row for row in read_jsonl(path) if row['id'] in ids}
        for row in chosen:
            yield found[row['id']]
    return selected(), used


def select_rows(rows, languages='all', n_per_language=25, top_languages=5,
                seed=42, min_turns=4, max_turns=20):
    """Compatibility adapter for existing callers holding legacy records."""
    metadata = [{'id': r['conversation_hash'], 'language': r['language'], 'n_turns': len(r['turns'])} for r in rows]
    chosen, used = select_metadata(metadata, languages, n_per_language, top_languages, seed, min_turns, max_turns)
    lookup = {r['conversation_hash']: r for r in rows}
    return [lookup[r['id']] for r in chosen], used

def select_for_observer(path, language, n, seed, min_turns=4, max_turns=20, max_chars=300):
    """Reuse the Gaussian runner's per-language sorted, seeded sample rule.

    One explicitly selected language per combined run; scan all rows before
    sampling. Candidate eligibility is applied before the shared sampler.
    """
    import sys
    from collections import Counter
    from ..observer import candidates_for_messages
    from .reader import read_jsonl
    if not language or language.strip().casefold() == 'all' or ',' in language:
        raise ValueError('Combined runs require one explicit --language; run languages separately')
    metadata, seen, counts = [], set(), Counter()
    for row in read_jsonl(path):
        if row['id'] in seen:
            raise ValueError(f'Duplicate conversation_hash: {row["id"]}')
        seen.add(row['id'])
        counts['scanned'] += 1
        if row['language'].casefold() != language.strip().casefold():
            continue
        counts['language_matched'] += 1
        if not min_turns <= len(row['turns']) <= max_turns:
            counts['message_filter_rejected'] += 1
            continue
        candidates, target = candidates_for_messages(row['turns'], max_chars)
        if len(candidates) < 2 or not any(t['role'] == 'user' for t in row['turns']):
            counts['candidate_filter_rejected'] += 1
            continue
        metadata.append({'id': row['id'], 'language': row['language'], 'n_turns': len(row['turns'])})
    chosen, used = select_metadata(metadata, language, n, 1, seed, 0, sys.maxsize)
    ids = {row['id'] for row in chosen}
    found = {row['id']: row for row in read_jsonl(path) if row['id'] in ids}
    counts['eligible'] = len(metadata)
    counts['selected'] = len(chosen)
    result = []
    for item in chosen:
        row = found[item['id']]
        candidates, target = candidates_for_messages(row['turns'], max_chars)
        result.append({'id': row['id'], 'language': row['language'], 'source': row['source'], 'messages': row['turns'],
                       'candidates': candidates, 'z': target, 'target_source': 'final_assistant_proxy'})
    return result, dict(counts), used

