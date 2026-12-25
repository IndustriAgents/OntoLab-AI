"""Reserve new validation and test documents before training. Never use these as supervision."""
from collections import Counter
import json
from pathlib import Path
import re
import sys
from choose import ngrams
from exclusions import check, lines, normalized
from prepare import dump

DEV = ('social_graphs','rail_operations','pasture','paleoclimate','trade_flows')
TEST = ('library_science','wireless_transmission','birdsong','traffic_ports',
        'reef_fossils','marine_molluscs','language_structure','tourism_systems')


def reserve(root,meta):
    screen=root/'screen'
    seen=list(lines(root/'sources.jsonl'))+list(lines(root/'spare.jsonl'))
    registry={x['doi']:x for f in meta.glob('*.json') for x in json.loads(f.read_text()) if 'doi' in x}
    ids={x['source'] for x in seen}
    titles={normalized(x['title']) for x in seen}
    windows=set().union(*(ngrams(x['text'],8) for x in seen))
    abstract_windows=[ngrams(x['abstract'],4) for x in seen]
    candidates=list(zip(lines(screen/'reserve-pool.jsonl'),
                        (screen/'reserve-matches').read_text().splitlines(),strict=True))
    for split,families,quota in [('validation',DEV,15),('test',TEST,12)]:
        rows=[]
        for fam in families:
            count=0
            for x,result in sorted(candidates,key=lambda pair:pair[0]['id']):
                source=x['source']
                if x['family']!=fam or source in ids or normalized(x['title']) in titles:
                    continue
                rec=registry.get(source,{})
                if (rec.get('license') not in ('cc by','cc0') or rec.get('isOpenAccess')!='Y'
                    or rec.get('commentCorrectionList')
                    or 'research-article' not in rec.get('pubTypeList',{}).get('pubType',[])
                    or re.search('retract|corrected|expression of concern',str(rec.get('pubTypeList','')),re.I)):
                    continue
                if re.search(r'\b(?:human subjects|anonym\w*|identifia\w*|cancer|diagnosis|employees?|student\w*|'
                             r'patient\w*|driver behavior|facial|trauma|confidential|football players|volunteers?|'
                             r'privacy|identity|interview\w*|attack\w*|encryption|exploits?|weapons?|'
                             r'individual records|personal data|questionnaire\w*|sensitive data|\w*infection\w*)\b',
                             x['abstract']+' '+x['title'],re.I):
                    continue
                hits,peak=result.split()
                small=ngrams(x['text'],8)
                big=ngrams(x['abstract'],4)
                if (int(hits) or float(peak)>=.60 or not small.isdisjoint(windows)
                    or any(len(big & z)>=.25*min(len(big),len(z)) for z in abstract_windows)):
                    continue
                ids.add(source)
                titles.add(normalized(x['title']))
                windows.update(small)
                abstract_windows.append(big)
                rows.append(dict(x,split=split,license=rec['license'],pmcid=rec.get('pmcid'),
                                 max_overlap=float(peak)))
                count+=1
                if count==quota:
                    break
            check(count==quota,f'{fam}: only {count} qualifying rows')
        print(split,Counter(x['family'] for x in rows))
        dump(root/(split+'-reserved.jsonl'),rows)


if __name__=='__main__':
    reserve(*map(Path,sys.argv[1:]))
