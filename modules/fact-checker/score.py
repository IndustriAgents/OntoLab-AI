"""Score checked answers with relaxed precision, recall and F1.

python3 -B score.py ANSWERS CHECKED
The cut-off for each ontology is chosen on the other ontologies only.
"""
import argparse

from matching import same
from questions import load

CUTOFFS = [i / 2 for i in range(-4, 49)]


def hits(values, label):
    left, count = list(label), 0
    for value in values:
        match = next((answer for answer in left if same(value, answer)), None)
        if match is not None:
            left.remove(match)
            count += 1
    return count


def accept(rows, cutoff):
    """Answers above the cut-off, best first, without near-duplicates."""
    kept = []
    for row in sorted(rows, key=lambda row: -row['score']):
        if row['score'] > cutoff and not any(same(row['value'], value) for value in kept):
            kept.append(row['value'])
    return kept


def f1(count):
    return 200 * count[0] / max(1, count[1] + count[2])


def evaluate(answers, checked):
    """Return percentages and the cut-off used for each ontology."""
    rows = {answer['id']: [] for answer in answers}
    for row in checked:
        rows[row['id']].append(row)
    families = sorted({answer['family'] for answer in answers})
    if len(families) < 2:
        raise ValueError('At least two ontologies are needed to choose a cut-off')
    counts = {}
    for cutoff in CUTOFFS:
        counts[cutoff] = {family: [0, 0, 0] for family in families}
        for answer in answers:
            values = accept(rows[answer['id']], cutoff)
            count = counts[cutoff][answer['family']]
            for i, n in enumerate((hits(values, answer['label']), len(values), len(answer['label']))):
                count[i] += n

    def total(cutoff, names):
        return [sum(column) for column in zip(*(counts[cutoff][name] for name in names))]

    chosen = {family: max(CUTOFFS, key=lambda cutoff: f1(total(cutoff, [f for f in families if f != family])))
              for family in families}
    correct, given, expected = [sum(column) for column in zip(*(counts[chosen[f]][f] for f in families))]
    return {'precision': 100 * correct / max(1, given), 'recall': 100 * correct / max(1, expected),
            'f1': f1([correct, given, expected]), 'cutoffs': chosen}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('answers')
    parser.add_argument('checked')
    args = parser.parse_args()
    result = evaluate(load(args.answers), load(args.checked))
    print('  '.join(f'{name} {result[name]:.1f}' for name in ('precision', 'recall', 'f1')))
