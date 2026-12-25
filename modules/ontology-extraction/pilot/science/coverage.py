"""Measure legacy mention ceilings. No model or evaluation labels are used."""
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'rhf'))
from data import mentions, read
from natural import propose


def coverage(rows):
    counts=Counter()
    for x in rows:
        counts['passages']+=1
        counts['facts']+=len(x['facts'])
        counts['over_four_endpoints']+=int(len({v for f in x['facts'] for v in (f['s'],f['o'])})>4)
        for label, fn in [('single',mentions),('multi',propose)]:
            candidates=set(fn(x['text']))
            counts[label]+=sum(f['s'] in candidates and f['o'] in candidates for f in x['facts'])
    return counts


if __name__=='__main__':
    print(json.dumps(coverage(read(Path(sys.argv[1]))),indent=2))
