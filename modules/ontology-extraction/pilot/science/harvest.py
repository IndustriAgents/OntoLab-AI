"""Retrieve only public PLOS ONE bibliographic metadata and abstracts, one page per topic."""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path


def harvest(folder, topics):
    folder.mkdir(exist_ok=True)
    for name, phrases in json.loads(Path(__file__).with_name(topics).read_text()).items():
        dest = folder / (name+'.json')
        if dest.exists():
            continue
        terms = ' OR '.join(f'title:"{s}"' for s in phrases)
        params = dict(q=f'({terms}) AND article_type:"Research Article" AND journal_key:PLoSONE AND '
                        'publication_date:[2019-01-01T00:00:00Z TO 2025-12-31T23:59:59Z]',
                      rows=100, sort='publication_date desc,id asc',
                      fl='id,title,abstract,publication_date,article_type,author')
        for attempt in range(4):
            time.sleep(6.2 + 5*attempt)
            try:
                url = 'https://api.plos.org/search?'+urllib.parse.urlencode(params)
                with urllib.request.urlopen(url,timeout=45) as f:
                    data = json.load(f)['response']
                print(name,data['numFound'],len(data['docs']),flush=True)
                dest.write_text(json.dumps(dict(params=params,docs=data['docs']),ensure_ascii=False))
                break
            except Exception as e:
                print(name, str(e)[:100],flush=True)


if __name__ == '__main__':
    harvest(Path(sys.argv[1]), sys.argv[2] if len(sys.argv)>2 else 'topics.json')
