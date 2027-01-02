"""Prepare Text2KGBench model inputs and score outputs with the original evaluator."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import evaluate

REVISION = '50a3d255371b8817cdff70fd88459ac82b339cfe'
EVALUATOR = '78a0f7ffed4fb7324ef3ed359cd9024dd38efe7b3f6629d167206d54017ae8d2'
DATASETS = {'dbpedia_webnlg': (19, 2014), 'wikidata_tekgen': (10, 4062)}
BASELINES = ('Vicuna-13B', 'Alpaca-LoRA-13B')


def write_rows(path, rows):
    with path.open('x', encoding='utf-8') as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False)+'\n')


def schema(ontology):
    """Preserve each relation signature, including multiple ranges with the same label."""
    concepts = {c['qid']: c['label'] for c in ontology['concepts']}

    def typename(key):
        name = concepts.get(key, key) or 'Thing'
        return {'number': 'decimal', 'Date': 'date', 'Year': 'integer'}.get(name, name)

    result, labels = {}, {}
    for i, rel in enumerate(ontology['relations'], 1):
        key = 'p'+str(i)
        name = rel['label']
        labels[key] = name.replace(' ', '_')
        definition = re.sub(r'(?<=[a-z])(?=[A-Z])', ' ', name.replace('_', ' '))
        result[key] = dict(definition=definition, domain=typename(rel['domain']), range=typename(rel['range']))
    return result, labels


def dataset(root):
    """Read test and ontology data only. Keep the labels out of the inference artifact."""
    cases, mapping = {}, {}
    for path in sorted((root / 'ontologies').glob('*_ontology.json')):
        name = path.name.removesuffix('_ontology.json')
        if not re.fullmatch(r'[0-9]+_[a-zA-Z0-9_]+', name):
            raise ValueError('Unexpected ontology filename')
        properties, labels = schema(json.loads(path.read_text(encoding='utf-8')))
        inputs = evaluate.load(root / 'test' / f'ont_{name}_test.jsonl')
        if cases.keys() & inputs.keys():
            raise ValueError('Case ID reused across ontologies')
        for key, row in inputs.items():
            cases[key] = dict(id=key, text=row['sent'], schema=properties)
        mapping[name] = (list(inputs), labels)
    if (len(mapping), len(cases)) != DATASETS[root.name]:
        raise ValueError('Unexpected split size. Check the upstream revision.')
    return cases, mapping


def validate_key(root, cases, mapping):
    counts = Counter()
    for name, (ids, labels) in mapping.items():
        key = evaluate.load(root / 'ground_truth' / f'ont_{name}_ground_truth.jsonl')
        if set(ids) != key.keys() or any(key[i]['sent'] != cases[i]['text'] for i in ids):
            raise ValueError('Reference split does not match test inputs')
        for row in key.values():
            counts['empty_cases'] += int(not row['triples'])
            for triple in row['triples']:
                counts['gold_triples'] += 1
                counts['outside_schema'] += int(triple['rel'].replace(' ', '_') not in labels.values())
    return dict(counts)


def convert(ids, labels, predictions):
    for key in ids:
        row = predictions[key]
        evaluate.triples(row)
        if row.get('status', 'ok') not in ('ok', 'error', 'abstain'):
            raise ValueError('Unknown or incomplete prediction status')
        if row.get('error') is not None or row.get('status', 'ok') != 'ok':
            if row['facts']:
                raise ValueError('Failed extraction or abstention contains predictions')
        triples = [[f['s'], labels[f['p']], f['o']] for f in row['facts']]
        yield dict(id=key, triples=triples)


def submit(root, out, mapping, cases, baseline, run):
    counts = Counter()
    if not baseline:
        inputs = evaluate.load(run / 'input.jsonl')
        if inputs != cases:
            raise ValueError('Saved extractor inputs differ from benchmark')
        predictions = evaluate.load(run / 'facts.jsonl')
        if predictions.keys() != cases.keys():
            raise ValueError('Incorrect submission coverage')
        counts['failed_cases'] = sum(
            row.get('error') is not None or row.get('status') == 'error'
            for row in predictions.values()
        )
    for name, (ids, labels) in mapping.items():
        if baseline:
            directory = root / 'baselines' / baseline / 'llm_responses'
            file, = directory.glob('*'+name+'_*jsonl')
            rows = [evaluate.parse(line) for line in file.read_text(encoding='utf-8').split("\n") if line.strip()]
            actual = {r['id'] for r in rows}
            counts['missing'] += len(set(ids)-actual)
            counts['extra'] += len(actual-set(ids))
            counts['duplicate'] += len(rows)-len(actual)
        else:
            rows = convert(ids, labels, predictions)
        write_rows(out / f'{name}.jsonl', rows)
    return dict(counts)


def weights(names, historical):
    order = sorted(names, key=lambda x: int(x.split('_')[0]))
    # Both original WebNLG baseline config files list 1_university twice.
    if historical:
        if order[0] != "1_university":
            raise ValueError("Historical weighting only applies to WebNLG")
        order.insert(0, order[0])
    return order


def official(source, root, out, mapping, historical=False):
    evaluator = source / 'src/evaluation/run_eval.py'
    if hashlib.sha256(evaluator.read_bytes()).hexdigest() != EVALUATOR:
        raise ValueError('Unexpected upstream evaluator version')
    inputs = out
    if historical:
        out = out / 'published'
        out.mkdir()
    order = weights(mapping, historical)
    config = dict(onto_list=order, avg_out_file=str(out/'averages.jsonl'), path_patterns={
        'sys': str(inputs/'$$onto$$.jsonl'),
        'gt': str(root/'ground_truth/ont_$$onto$$_ground_truth.jsonl'),
        'onto': str(root/'ontologies/$$onto$$_ontology.json'),
        'output': str(out/'$$onto$$_metrics.jsonl')})
    path = out / 'config.json'
    path.write_text(json.dumps(config), encoding='utf-8')
    subprocess.run([sys.executable, '-I', '-B', str(evaluator), '--eval_config_path', str(path)],
                   cwd=out, check=True, stdout=subprocess.DEVNULL)
    rows = (out/'averages.jsonl').read_text(encoding='utf-8').rstrip("\n").split("\n")
    result = json.loads(rows[-1])
    if result['id'] != 'global' or len(rows) != len(order)+1:
        raise ValueError('Unexpected evaluator output')
    return {k: v for k,v in result.items() if k.startswith('avg_')}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='Pinned upstream checkout')
    parser.add_argument('out', type=Path, help='Fresh local directory')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare', action='store_true')
    mode.add_argument('--baseline', choices=BASELINES)
    mode.add_argument('--pipeline', type=Path, help='One directory per split with input.jsonl and facts.jsonl')
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for name in DATASETS:
        root = args.source.resolve() / 'data' / name
        cases, mapping = dataset(root)
        summary = dict(revision=REVISION, dataset=name, cases=len(cases), ontologies=len(mapping),
                       input_sha256=evaluate.fingerprint(cases))
        if args.prepare:
            write_rows(args.out / (name+'.jsonl'), cases.values())
        else:
            out = args.out.resolve() / name
            out.mkdir()
            summary.update(validate_key(root, cases, mapping))
            summary.update(submit(root, out, mapping, cases, args.baseline,
                                  args.pipeline/name if args.pipeline else None))
            summary['equal_ontology'] = official(args.source.resolve(), root, out, mapping)
            summary['published_config'] = (official(args.source.resolve(), root, out, mapping, True)
                                           if name == 'dbpedia_webnlg' else summary['equal_ontology'])
            summary['system'] = args.baseline or 'Submitted predictions'
        print(json.dumps(summary), flush=True)
        (args.out/(name+'.summary.json')).write_text(json.dumps(summary, indent=2)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
