"""Balance usable passages across topics. No labels or prediction scores enter selection."""
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from exclusions import check, lines, normalized
from prepare import dump
from schema import TOPICS, schema


def ngrams(text,n):
    words=normalized(text).split()
    return {tuple(words[i:i+n]) for i in range(len(words)-n+1)}


def select(screen,metadata,limit=500):
    info={x['doi']:x for f in metadata.glob('*.json') for x in json.loads(f.read_text()) if 'doi' in x}
    reasons=Counter()
    groups=defaultdict(list)
    for row,raw in zip(lines(screen/'pool.jsonl'),(screen/'matches').read_text().splitlines(),strict=True):
        name=row['family']
        if name not in TOPICS or name=='habitat_connectivity':
            continue
        hits,peak=raw.split()
        record=info.get(row['source'],{})
        if int(hits) or float(peak)>=.60:
            reasons['reference_overlap']+=1
            continue
        if (record.get('license') not in ('cc by','cc0') or record.get('isOpenAccess')!='Y'
            or 'research-article' not in record.get('pubTypeList',{}).get('pubType',[])
            or record.get('commentCorrectionList') or re.search('retract|corrected|expression of concern',
               str(record.get('pubTypeList','')),re.I)):
            reasons['metadata_or_notice']+=1
            continue
        if re.search(r'\b(?:farmer\w*|passenger\w*|retina\w*|physician\w*|breast|embryo\w*|injured|'
                     r'faci\w* recognition|face inversion|tumor\w*|gene\w* expression|participants?|students?|'
                     r'vaccine\w*|crop disease|firearm\w*|elderly|covid|personal data|interview\w*|'
                     r'human subjects?|questionnaire\w*|respondents?|insecticide\w*|Bacillus|'
                     r'rodenticide\w*|fish passage|terror\w*|literature review|bibliometric\w*|'
                     r'oil flooding|oil recovery|water flooding|carbon capture|path planning|'
                     r'undergraduate\w*|brain|gender|education|women|survey respondents?|malignant|'
                     r'power grids?|electric vehicles?|employee\w*|stock investment\w*|power system\w*|microgrid\w*|user data|sensitive data|internet of things|human behavior|IoT|covid|passengers?|food security|sports scheduling|therap\w*|medical|fuzzy encryption)\b',
                     row['title']+' '+row['abstract'], re.I):
            reasons['scope']+=1
            continue
        if re.search(r'\b(?:Fig\.|i\.e\.|e\.g\.|Mr\.|Dr\.|et al\.)$',row['text']) or '@' in row['text']:
            continue
        groups[name].append(dict(row,license=record['license'],pmcid=record.get('pmcid'),
                                 max_overlap=float(peak),schema=schema(name)))
    for group in groups.values():
        group.sort(key=lambda x:x['id'],reverse=True)
    ids,titles,seen,phrases=set(),set(),[],set()
    selected=[]
    while len(selected)<limit:
        before=len(selected)
        for family in sorted(groups):
            while groups[family]:
                row=groups[family].pop()
                title=normalized(row['title'])
                eight=ngrams(row['text'],8)
                four=ngrams(row['abstract'],4)
                if (row['id'] in ids or title in titles or not phrases.isdisjoint(eight)
                    or any(len(four & prev) >= .25*min(len(four),len(prev)) for prev in seen)):
                    reasons['within_set']+=1
                    continue
                ids.add(row['id'])
                titles.add(title)
                phrases.update(eight)
                seen.append(four)
                selected.append(row)
                break
            if len(selected)==limit:
                break
        check(len(selected)>before,'insufficient eligible documents')
    print(Counter(r['family'] for r in selected),reasons)
    return sorted(selected,key=lambda x:(x['family'],x['id'])), reasons


if __name__=='__main__':
    root,meta=map(Path,sys.argv[1:])
    rows,reasons=select(root/'screen',meta)
    dump(root/'sources.jsonl',rows)
    (root/'selection.json').write_text(json.dumps(reasons,indent=2))
