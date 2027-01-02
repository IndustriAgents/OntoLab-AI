"""Find public KG extraction work. Keep unreviewed sources outside the score catalog."""
import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import tempfile
from urllib.parse import urlencode, urlsplit
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

from build import check_url, load_catalog, render

TERMS = ('knowledge graph extraction', 'ontology-guided knowledge graph',
         'knowledge graph construction', 'text2kgbench', 'open information extraction')
RELEVANT = re.compile(r'text2kg|kggen|kgbench|open information extraction|'
                      r'(knowledge graph|\bkg\b|ontology|triples?).{0,55}(extract(?:ion|ing|ed|s)?\b|construct|generat|from text)|'
                      r'(extract(?:ion|ing|ed|s)?\b|construct|generat|text to).{0,55}(knowledge graph|\bkg\b|ontolog|triples?)', re.I)


def feeds(boards):
    query = ' OR '.join(f'"{term}"' for term in TERMS)
    yield 'arXiv', 'https://export.arxiv.org/api/query?' + urlencode({
        'search_query': ' OR '.join(f'ti:"{t}"' for t in TERMS),
        'sortBy': 'lastUpdatedDate', 'sortOrder': 'descending', 'max_results': 50})
    yield 'OpenAlex', 'https://api.openalex.org/works?' + urlencode({
        'filter': 'title.search:' + query, 'sort': 'publication_date:desc',
        'select': 'id,title,doi,publication_date', 'per_page': 50})
    yield 'Crossref', 'https://api.crossref.org/works?' + urlencode({
        'query.title': 'knowledge graph extraction', 'sort': 'relevance',
        'filter': 'from-index-date:' + (datetime.now(timezone.utc).date() - timedelta(days=30)).isoformat(),
        'order': 'desc', 'rows': 100, 'select': 'DOI,title,published'})
    for topic in ('knowledge-graph-extraction', 'text2kg', 'ontology-guided', 'open-information-extraction'):
        yield 'GitHub', 'https://api.github.com/search/repositories?' + urlencode({
            'q': topic + ' in:name,description,topics', 'sort': 'updated', 'per_page': 20})
    repos = set()
    for b in boards:
        for link in (b.get('code', ''), b.get('url', '')):
            parsed = urlsplit(link)
            if parsed.hostname == 'github.com' and b['scope'] != 'Internal':
                repos.add('/'.join(parsed.path.strip('/').split('/')[:2]))
    for repo in sorted(repos):
        yield repo, 'https://api.github.com/repos/' + repo + '/commits?per_page=1'


def records(source, body):
    if source == 'arXiv':
        root = ET.fromstring(body)
        for entry in root.findall('{*}entry'):
            url = entry.findtext('{*}id').replace('http://', 'https://')
            if not url.startswith('https://arxiv.org/abs/'):
                raise ValueError('arXiv API error')
            yield entry.findtext('{*}title'), url, entry.findtext('{*}updated')
        return
    data = json.loads(body)
    if source == 'OpenAlex':
        for row in data['results']:
            yield row['title'], row['doi'] or row['id'], row['publication_date']
    elif source == 'Crossref':
        for row in data['message']['items']:
            if row.get('title'):
                parts = row.get('published', {}).get('date-parts', [[]])[0]
                yield row['title'][0], 'https://doi.org/' + row['DOI'], '-'.join(map(str, parts))
    elif source == 'GitHub':
        for row in data['items']:
            yield row['full_name'] + ' — ' + (row.get('description') or ''), row['html_url'], row['pushed_at']
    else:
        row = data[0]
        yield source + ' — ' + row['commit']['message'].splitlines()[0], row['html_url'], row['commit']['committer']['date']


def ingest(queue, source, body, now):
    for title, url, version in records(source, body):
        title = ' '.join((title or '').split())
        if not title or not url:
            continue
        if source in ('arXiv', 'Crossref', 'OpenAlex') and not RELEVANT.search(title.replace('-', ' ')):
            continue
        check_url(url)
        key = url.casefold() if url.startswith(('https://doi.org/', 'https://github.com/')) else url
        if key in queue and (source != 'GitHub' or queue[key]['version'] == version):
            continue
        queue[key] = dict(source=source, title=title[:250], url=url, version=version, seen=now)


def save(path, text):
    with tempfile.NamedTemporaryFile('w', encoding='utf-8', dir=path.parent, delete=False) as f:
        f.write(text)
    Path(f.name).replace(path)


def scan(folder):
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / 'sources.json'
    queue = json.loads(state.read_text(encoding='utf-8')) if state.exists() else {}
    for row in queue.values():
        check_url(row['url'])
    before = queue.copy()
    catalog = load_catalog()
    now = datetime.now(timezone.utc).isoformat(timespec='seconds')
    failures = []
    for source, url in feeds(catalog['boards']):
        try:
            request = Request(url, headers={'User-Agent': 'OntoLab-KG-Literature/1.0'})
            with urlopen(request, timeout=18) as response:
                ingest(queue, source, response.read(), now)
        except (OSError, ValueError, KeyError, TypeError, IndexError, ET.ParseError) as exc:
            failures.append(source + ' (' + str(getattr(exc, 'code', type(exc).__name__)) + ')')
    changed = sum(row != before.get(k) for k, row in queue.items())
    catalog['discovery'] = dict(time=now, failures=failures, changed=changed,
                                items=sorted(queue.values(), key=lambda r: r['seen'], reverse=True))
    html = render(catalog)
    save(state, json.dumps(queue, indent=2, ensure_ascii=False) + '\n')
    save(folder / 'leaderboard.html', html)
    print(f'{changed} new or changed sources, {len(queue)} tracked. Failed feeds: {failures}')
    return bool(failures)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path.home() / '.local/share/ontolab-kg-watch')
    raise SystemExit(int(scan(parser.parse_args().output)))
