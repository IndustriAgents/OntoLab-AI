"""Training groups: one right answer and three wrong ones, made by rule from labelled passages.

value     all three wrong questions change the value
question  two change the value and one changes the property
Both arms share the right question and the first two wrong ones.
A fact missing from the labels can become a wrong example here, so review the labels first.
"""
import random
import re

from matching import same
from questions import definition

STOP = set("""a an the of in on at by for from to with and or but nor as is are was were be been being that which who
whom whose this these those it its their his her our we they he she i you not no than then there here when where while
during after before between into onto over under through across among within without against about via per can could may
might must shall should will would has have had do does did also both either neither such more most less least very
using used use based however thus therefore if because so how what all any each some other new show shows showed shown
found find including include includes""".split())


def phrases(text):
    """Phrases between function words, with their beginnings and endings."""
    found = set()
    for segment in re.split(r'[,;:()\[\]"“”]|\.\s|\.$|\s[–—-]\s', text):
        run = []
        for word in segment.split() + ['the']:
            if word.lower() not in STOP:
                run.append(word)
                continue
            found.update(' '.join(run[i:]) for i in range(max(0, len(run) - 4), len(run)))
            found.update(' '.join(run[:i]) for i in range(1, min(len(run), 4)))
            run = []
        if 0 < len(segment.split()) <= 6:
            found.add(segment.strip())
    return {phrase for phrase in found if re.search(r'[A-Za-z0-9]', phrase)}


def build(passages, arm):
    """Return groups of four (case, value, label), the right one first."""
    if arm not in ('value', 'question'):
        raise ValueError(f'Unknown arm: {arm}')
    out = []
    for passage in passages:
        rng = random.Random(passage['id'])
        facts, schema = passage['facts'], passage['schema']
        names = sorted({fact[role] for fact in facts for role in 'so'})
        pool = sorted(p for p in phrases(passage['text']) if p[0].isalnum() and len(p) <= 80)
        for subject, prop in sorted({(fact['s'], fact['p']) for fact in facts}):
            right = sorted({fact['o'] for fact in facts if fact['s'] == subject and fact['p'] == prop})

            def usable(value):
                return not same(value, subject) and not any(same(value, answer) for answer in right)

            wrong = [value for value in pool if usable(value)]
            named = [value for value in names if usable(value)]
            for answer in right:
                # A property is wrong only if the labels give neither this value nor its reverse for it.
                others = [key for key in schema
                          if definition(schema[key]) != definition(schema[prop]) and not any(
                              fact['p'] == key and ((fact['s'] == subject and same(fact['o'], answer))
                                                    or (fact['o'] == subject and same(fact['s'], answer)))
                              for fact in facts)]
                if not others or len(wrong) < 3:
                    continue
                values = rng.sample(wrong, 3)
                if named:
                    first = rng.choice(named)
                    values = [first] + [value for value in values if value != first][:2]
                near = [key for key in others if schema[key]['domain'] == schema[prop]['domain']] or others
                other = rng.choice(near)

                def case(key):
                    return {'family': passage['family'], 'property': key, 'schema': schema[key],
                            'subject': subject, 'text': passage['text']}

                last = (case(prop), values[2], 0) if arm == 'value' else (case(other), answer, 0)
                out.append([(case(prop), answer, 1), (case(prop), values[0], 0), (case(prop), values[1], 0), last])
    return out
