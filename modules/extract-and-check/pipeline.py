"""Extract facts with one model, then keep those a second model supports. Needs one CUDA GPU.

python3 -B pipeline.py EXTRACTOR CHECKER PASSAGES OUT --extractor-adapter DIR --checker-adapter DIR [DIR ...]

1. The extractor answers four times per passage: once plainly and three times sampled.
2. Equal facts are counted: a fact has one vote per answer that holds it.
3. The checker scores every fact. Several adapters are averaged.
4. A fixed rule on score and votes decides, and repeated facts are joined.
"""
import argparse
import math
from pathlib import Path
import subprocess
import sys

MODULES = Path(__file__).resolve().parents[1]
SAMPLE = MODULES / 'ontology-extraction/extractor/sample.py'
CHECK = MODULES / 'fact-checker/answers.py'
sys.path.insert(0, str(CHECK.parent))
from matching import alike, same
from questions import load, save

ANSWERS = 4
# Keep a fact when score + weight * votes >= cutoff. The score is the log-odds of Yes over No.
# Chosen on training ontologies for four answers and the 14B checker. Another setup needs its own values.
RULES = {'main': (.25, -.5), 'strict': (1., 4.5)}


def collect(passages, sampled):
    """Checker questions, their values, and the votes. Upper and lower case count as equal."""
    by_id, cases, items = {row['id']: row for row in sampled}, [], []
    for passage in passages:
        row, found = by_id[passage['id']], {}
        answers = [row['greedy'], *row['samples']]
        if len(answers) != ANSWERS:
            raise ValueError(f'The rules need {ANSWERS} answers per passage, not {len(answers)}')
        for number, answer in enumerate(answers):
            for fact in answer['facts']:
                key = fact['p'], fact['s'].lower(), fact['o'].lower()
                found.setdefault(key, (fact, set()))[1].add(number)
        for fact, votes in found.values():
            key = f'f{len(cases):05d}'
            cases.append({'id': key, 'passage': passage['id'], 'property': fact['p'], 'subject': fact['s'],
                          'schema': passage['schema'][fact['p']], 'text': passage['text']})
            items.append({'id': key, 'value': fact['o'], 'votes': len(votes)})
    return cases, items


def decide(cases, items, runs, rule='main'):
    """Kept facts per passage, best first. Of two matching facts only the better one stays."""
    weight, cutoff = RULES[rule]
    scores = [{row['id']: row['score'] for row in run} for run in runs]
    rated = []
    for case, item in zip(cases, items):
        score = sum(run[item['id']] for run in scores) / len(scores)
        if not math.isfinite(score):
            raise ValueError(f'The checker gave no usable score for {item["id"]}')
        rated.append((score + weight * item['votes'], score, case, item))
    kept = {}
    for total, score, case, item in sorted(rated, key=lambda row: -row[0]):
        if total < cutoff:
            break
        facts = kept.setdefault(case['passage'], [])
        if not any(fact['p'] == case['property'] and alike(fact['s'], case['subject'])
                   and same(fact['o'], item['value']) for fact in facts):
            facts.append({'s': case['subject'], 'p': case['property'], 'o': item['value'],
                          'votes': item['votes'], 'score': round(score, 3)})
    return kept


def run(script, *args):
    """A new process per model, so that the GPU memory is free again afterwards."""
    subprocess.run([sys.executable, '-B', str(script), *map(str, args)], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('extractor')
    parser.add_argument('checker')
    parser.add_argument('passages', type=Path)
    parser.add_argument('out', type=Path, help='new folder for the facts and the steps before them')
    parser.add_argument('--extractor-adapter', required=True)
    parser.add_argument('--checker-adapter', required=True, nargs='+')
    parser.add_argument('--rule', choices=RULES, default='main')
    args = parser.parse_args()
    # Only these fields go on, so labels in the input never reach a model.
    passages = [{key: row[key] for key in ('id', 'text', 'schema')} for row in load(args.passages)]
    if len({row['id'] for row in passages}) != len(passages):
        parser.error('Passage ids must be unique')
    args.out.mkdir(parents=True)
    given, sampled, asked, listed = (args.out / f'{name}.jsonl' for name in ('input', 'answers', 'cases', 'items'))
    save(given, passages)
    run(SAMPLE, args.extractor, given, sampled, '--adapter', args.extractor_adapter, '--n', ANSWERS - 1)
    answers = load(sampled)
    failed = sum(all(answer['error'] is not None for answer in [row['greedy'], *row['samples']]) for row in answers)
    if failed and failed == len(answers):
        raise SystemExit('The extractor gave no valid answer for any passage')
    if failed:
        print('Warning: no valid answer for', failed, 'of', len(answers), 'passages; they get no facts', file=sys.stderr)
    cases, items = collect(passages, answers)
    save(asked, cases)
    save(listed, items)
    runs = []
    for number, adapter in enumerate(args.checker_adapter if items else []):
        checked = args.out / f'checked.{number}.jsonl'
        run(CHECK, 'check', args.checker, asked, listed, checked, '--adapter', adapter)
        runs.append(load(checked))
    kept = decide(cases, items, runs, args.rule) if items else {}
    save(args.out / 'facts.jsonl', [{'id': row['id'], 'facts': kept.get(row['id'], [])} for row in passages])
    print(len(items), 'possible facts,', sum(map(len, kept.values())), 'kept with the', args.rule, 'rule')


if __name__ == '__main__':
    main()
