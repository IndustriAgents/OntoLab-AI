"""List possible answers with the base model, then score each one with the checker.

python3 -B answers.py list MODEL CASES OUT
python3 -B answers.py check MODEL CASES LISTS OUT [--adapter DIR]
"""
import argparse
from functools import partial
import json
import re

import model
from questions import check_chat, list_chat, load, save


def parse(reply):
    """Read a JSON list. A list that was cut off still gives its complete items."""
    try:
        items = json.loads(reply[reply.index('['):reply.rindex(']') + 1])
    except ValueError:
        items = re.findall(r'"((?:[^"\\\n]|\\.)+)"', reply)
    return [str(item).strip() for item in items if isinstance(item, (str, int, float))]


def list_answers(cases, ask):
    """Keep items that occur in the passage, once each, and never the subject itself."""
    out = []
    # The reply starts inside the first item, because an empty list was the model's easy way out.
    for case, reply in zip(cases, ask([list_chat(case) for case in cases], tokens=160, begin='["')):
        text, seen = case['text'].lower(), {case['subject'].lower()}
        for value in parse(reply):
            if value and len(value) <= 150 and value.lower() in text and value.lower() not in seen:
                seen.add(value.lower())
                out.append({'id': case['id'], 'value': value})
    return out


def check_answers(cases, items, ask):
    by_id = {case['id']: case for case in cases}
    scores = ask([check_chat(by_id[item['id']], item['value']) for item in items], batch=32, scores=True)
    return [{**item, 'score': score} for item, score in zip(items, scores)]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('list', 'check'):
        command = commands.add_parser(name)
        command.add_argument('model')
        command.add_argument('cases')
        if name == 'check':
            command.add_argument('lists')
            command.add_argument('--adapter')
        command.add_argument('out')
    args = parser.parse_args()
    cases = load(args.cases)
    ask = partial(model.ask, *model.start(args.model, getattr(args, 'adapter', None)))
    rows = list_answers(cases, ask) if args.command == 'list' else check_answers(cases, load(args.lists), ask)
    save(args.out, rows)
    print(len(cases), 'questions,', len(rows), 'possible answers')


if __name__ == '__main__':
    main()
