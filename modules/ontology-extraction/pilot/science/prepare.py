"""Form a deterministic candidate pool from PLOS API responses before labeling."""
import hashlib
import html
import json
import random
import re
import sys
import unicodedata
from pathlib import Path

from exclusions import check, normalized, sha

EXCLUDE = re.compile(
    r'\b(?:retract\w*|correction|protocol|editorial|meta.analysis|systematic review|scoping review|'
    r'benchmark\w*|docred|text2kgbench|scier|semeval|fewrel|tacred|wikidata|wikipedia|'
    r'wind turbines?|traffic flow|coral reefs?|soil erosion|microplastics?|lithium.ion|dinosaur\w*|'
    r'landslide\w*|rice yield|reinforced concrete|wastewater|intrusion detection|glacier\w*|wildfires?|'
    r'groundwater|honey ?bee\w*|neolithic|sharks?|mobile robots?|urban heat island|'
    r'bats?|seagrass\w*|volcan\w*|photovoltaic\w*|orchids?|cetacean\w*|seismic\w*|peatlands?|'
    r'penguins?|additive manufacturing|butterfl\w*|anurans?|spiders?|bird migration|drought indices|'
    r'snow cover|evapotranspiration|ocean circulation|asphalt|bridge monitoring|'
    r'beetles?|crabs?|lizards?|catfish|ice cores?|radio telescopes?|textile dyes?|karst caves?|'
    r'acoustic waveguides?|ceramic glazes?|lunar|vacuum chambers?|'
    r'cancer\w*|surg\w*|tumou?r\w*|lesions?|therap\w*|trauma\w*|cardio\w*|ultrasound|retinal|brain|coronavirus|wounds?|injur\w*|orthop\w*|stem cells?|CT image\w*|prevalence|pneum\w*|anatom\w*|viral|AIDS|HIV|antibiot\w*|ligament|MRI|diabet\w*|endoscop\w*|immun\w*|human face|livelihood\w*|menopaus\w*|household\w*|households?|survey data|mental|personal data|rice|pollinat\w*|'
    r'health\w*|hospital\w*|patients?|medical\w*|disease\w*|clinical\w*|mortality|blood|child\w*|'
    r'participants?|respondents?|questionnaires?|interviews?|volunteers?|surveys? of households|'
    r'covid\w*|pandemic|deaths?|bacteri\w*|viru\w*|pathogen\w*|toxin\w*|infect\w*|'
    r'genes?|genetic\w*|genom\w*|dna|rna|microb\w*|enzyme\w*|protein\w*|pesticides?|'
    r'explos\w*|blasting|weapons?|cyber\w*|crypt\w*|malware|face recognition|facial\w*)\b',re.I)


def clean(s):
    s = re.sub(r'<[^>]+>', '', html.unescape(s))
    return ' '.join(unicodedata.normalize('NFC',re.sub('[\u00ad\u200b-\u200f\ufeff]', '',s)).split())


def passage(text,doi):
    # Split complete sentences, then sample a contiguous block, preserving its exact text.
    spans = list(re.finditer(r'.+?[.?!](?= [A-Z(\d]|$)',text))
    blocks = []
    for i,first in enumerate(spans):
        for last in spans[i+1:i+3]:
            start,end = first.start(),last.end()
            while text[start].isspace():
                start += 1
            snippet = text[start:end]
            if not 42<=len(snippet.split())<=100:
                continue
            if re.search(r'(?:\b(?:et al|e\.g|i\.e|Fig|vs|Dr)|\b[A-Z])\.$',snippet):
                continue
            if not re.match(r'[A-Z(\d]',snippet) or snippet.count('(')!=snippet.count(')'):
                continue
            blocks.append((start,end))
    if not blocks:
        return None
    return random.Random(doi+'-v1').choice(blocks)


def generate(folder,screen,topics='topics.json'):
    manifest = json.loads((screen/'registry.json').read_text())
    check(sha(screen/'reference.txt')==manifest['reference'],'reference changed')
    items = []
    for name in json.loads(Path(__file__).with_name(topics).read_text()):
        path = folder/(name+'.json')
        if not path.exists():
            continue
        for doc in json.loads(path.read_text())['docs']:
            doi = doc['id'].lower()
            title = clean(doc['title'])
            raw = doc.get('abstract') or []
            abstract = clean(' '.join(raw) if isinstance(raw,list) else raw)
            if (not re.fullmatch(r'10\.1371/journal\.pone\.\d+',doi) or doi in manifest['ids']
                or normalized(title) in manifest['titles'] or not doc.get('author')
                or doc.get('article_type') != 'Research Article'
                or EXCLUDE.search(title+' '+abstract) or re.search(r'[<>@]|https?://|\ufffd',abstract)
                or len(abstract.split()) < 80):
                continue
            bounds = passage(abstract,doi)
            if not bounds:
                continue
            i,j = bounds
            items.append(dict(family=name,source=doi,title=title,authors=doc['author'],
                date=doc['publication_date'][:10],text=abstract[i:j],abstract=abstract,start=i,end=j,
                id=hashlib.sha256(doi.encode()).hexdigest()[:16]))
    return items


def dump(path,rows):
    with path.open('w') as f:
        for row in rows:
            print(json.dumps(row,ensure_ascii=False),file=f)


if __name__=='__main__':
    from collections import Counter
    source,screen=map(Path,sys.argv[1:])
    rows=generate(source,screen)
    dump(screen/'pool.jsonl',rows)
    (screen/'pool.txt').write_text(''.join(normalized(row['text'])+'\n' for row in rows))
    print(len(rows),Counter(row['family'] for row in rows))
