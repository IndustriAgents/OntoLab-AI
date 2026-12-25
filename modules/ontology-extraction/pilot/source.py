"""Prepare 60 public PLOS abstracts for human annotation.

Usage: python source.py OUTDIR

OUTDIR is typically private storage. It must be outside this script's directory and
any Git checkout containing it. Inside a separate checkout, it must be Git-ignored.

Reads families.json from beside this script. Writes natural.jsonl (annotation
inputs, no facts) and credits.json (provenance). Valid API pages are cached in
OUTDIR/cache, so rerunning an unfinished run resumes. If a family is too sparse, add
phrases to its "queries" or relax "settings". natural.jsonl is written last and marks
a finished run, which is never overwritten: use a new OUTDIR, or delete natural.jsonl
to rebuild both outputs from the cache. Record license/retraction review decisions in
a separate file.
"""
import argparse
import hashlib
import html
import http.client
import json
import re
import subprocess
import sys
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
API = "https://api.plos.org/search"
LICENSE_URL = "https://journals.plos.org/plosone/s/licenses-and-copyright"
FIELDS = "id,title,abstract,publication_date,article_type,author"
PER_FAMILY = 3
SPLITS = {"explore": 10, "confirm": 10}
LITERALS = {"integer", "decimal", "date", "string"}

DOI = re.compile(r"10\.1371/journal\.[a-z]+\.\d+")
INLINE_TAG = re.compile(
    r"</?(?:a|b|i|u|em|strong|italic|bold|sub|sup|span|xref|ext-link|named-content)(?:\s[^<>]*)?/?>", re.I)
BLOCK_TAG = re.compile(r"</?(?:p|br|div|sec|title|h[1-6]|li|ul|ol)(?:\s[^<>]*)?/?>", re.I)
LEFTOVER = re.compile(r"</?[a-z][^<>]*>|\\[a-z]+\{|\$\$|\ufffd", re.I)
INVISIBLE = re.compile("[\u00ad\u200b-\u200f\u2060\ufeff]")
EMAIL = re.compile(r"\S+@\S+\.\w+")
NOTICE = re.compile(r"\W*(?:retract|correction|expression of concern|withdrawn)", re.I)


class PilotError(Exception):
    """An error whose message is safe to print."""


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_atomic(path, text):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8", newline="\n")
    temporary.replace(path)


def is_checkout(path):
    return (path / ".git").exists()  # a directory, or a file in worktrees and submodules


def check_outdir(outdir):
    """Reject a resolved OUTDIR in the script's checkout, or unignored in another one."""
    if any(outdir.is_relative_to(p) for p in [HERE, *filter(is_checkout, HERE.parents)]):
        raise PilotError("OUTDIR must be outside the script's directory and Git checkout")
    root = next(filter(is_checkout, [outdir, *outdir.parents]), None)
    if root is None:
        return
    for name in ("natural.jsonl", "credits.json", "cache/page.json"):
        command = ["git", "-C", str(root), "check-ignore", "-q", str(outdir / name)]
        try:
            ignored = subprocess.run(command, stderr=subprocess.DEVNULL).returncode == 0
        except OSError:
            raise PilotError("OUTDIR is in a Git checkout, but git could not be run to check it") from None
        if not ignored:
            raise PilotError("OUTDIR is in another Git checkout and is not confirmed as ignored there")


def check_config(config):
    def need(condition, message):
        if not condition:
            raise PilotError(f"families.json: {message}")

    families = config["families"]
    need(len({f["family"] for f in families}) == len(families), "family names must be unique")
    need(Counter(f["split"] for f in families) == SPLITS, "need ten explore and ten confirm families")
    phrases = [q.casefold() for f in families for q in f["queries"]]
    need(len(set(phrases)) == len(phrases), "query phrases must be unique")
    need(all(re.fullmatch(r"[\w .-]+", q) for q in phrases), "query phrases must be plain words")
    signatures = set()
    for f in families:
        name, schema = f["family"], f["schema"]
        need(re.fullmatch(r"[a-z_]+", name), "family names must be lowercase words")
        need(f["queries"], f"{name} needs a query")
        need(3 <= len(schema) <= 5, f"{name} needs 3-5 properties")
        for key, prop in schema.items():
            need(re.fullmatch(r"p\d+", key), f"{name} has a bad property key")
            need(set(prop) == {"definition", "domain", "range"}, f"{name}.{key} has wrong fields")
            need(prop["definition"].strip(), f"{name}.{key} has no definition")
            need(re.fullmatch(r"[A-Z]\w+", prop["domain"]), f"{name}.{key} has a bad domain")
            need(prop["range"] in LITERALS or re.fullmatch(r"[A-Z]\w+", prop["range"]),
                 f"{name}.{key} has a bad range")
        signatures.add(tuple(sorted((p["domain"], p["range"]) for p in schema.values())))
    need(len(signatures) == len(families), "schemas must be unique")


def build_params(phrase, page, settings):
    params = {
        "q": f'title:"{phrase}" AND article_type:"Research Article" AND publication_date:'
             f'[{settings["date_from"]}T00:00:00Z TO {settings["date_to"]}T00:00:00Z]',
        "fl": FIELDS,
        "rows": settings["rows"],
        "start": page * settings["rows"],
    }
    if settings["sort"]:
        params["sort"] = settings["sort"]
    return params


def valid_docs(docs):
    if not isinstance(docs, list) or not all(isinstance(d, dict) for d in docs):
        raise ValueError("unexpected response shape")
    return docs


def fetch(family, params, cache, settings):
    """Return one result page, from cache when a valid copy exists."""
    key = digest(json.dumps(params, sort_keys=True))[:16]
    path = cache / f"{family}-{key}.json"
    try:
        page = json.loads(path.read_text(encoding="utf-8"))
        if page["params"] == params and page["retrieved_at"] and valid_docs(page["docs"]):
            return page
    except (OSError, ValueError, KeyError, TypeError):
        pass  # missing or damaged cache: fetch again

    request = urllib.request.Request(
        f"{API}?{urllib.parse.urlencode(params)}", headers={"User-Agent": "abstract-pilot/0.1"})
    for attempt in range(settings["attempts"]):
        time.sleep(2 ** attempt)  # at most one request per second, then back off
        try:
            with urllib.request.urlopen(request, timeout=settings["timeout"]) as response:
                docs = valid_docs(json.load(response)["response"]["docs"])
            break
        except urllib.error.HTTPError as error:
            if error.code != 429 and error.code < 500:
                raise PilotError(f"{family}: API rejected the query (HTTP {error.code})") from None
        except (OSError, http.client.HTTPException, ValueError, KeyError, TypeError):
            pass  # network failure or malformed response: retry
    else:
        raise PilotError(f"{family}: API unavailable; rerun later to resume")

    page = {"params": params, "docs": docs,
            "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    if docs:
        write_atomic(path, json.dumps(page, ensure_ascii=False, indent=1))
    return page


def clean(value):
    text = BLOCK_TAG.sub(" ", html.unescape(value))
    text = INVISIBLE.sub("", INLINE_TAG.sub("", text))
    return " ".join(unicodedata.normalize("NFC", text).split())


def as_list(value):
    return [str(v) for v in value] if isinstance(value, list) else [str(value)] if value else []


def parse(doc):
    raw = "\n".join(as_list(doc.get("abstract")))
    text = clean(raw)
    words = re.findall(r"\w+", text.casefold())
    return {
        "doi": str(doc.get("id", "")),
        "title": clean(str(doc.get("title", ""))),
        "authors": [clean(a) for a in as_list(doc.get("author"))],
        "date": str(doc.get("publication_date", ""))[:10],
        "article_type": doc.get("article_type"),
        "raw": raw,
        "text": text,
        "shingles": {tuple(words[i:i + 4]) for i in range(len(words) - 3)},
    }


def is_duplicate(record, seen, limit):
    for other in seen:
        if record["doi"] == other["doi"] or record["title"].casefold() == other["title"].casefold():
            return True
        a, b = record["shingles"], other["shingles"]
        if len(a & b) >= limit * max(1, min(len(a), len(b))):
            return True
    return False


def reject_reason(record, seen, other_phrases, settings):
    title, text = record["title"], record["text"]
    sensitive = r"\b(?:" + "|".join(settings["reject_terms"]) + r")\b"
    if not DOI.fullmatch(record["doi"]) or record["article_type"] != "Research Article":
        return "not a full research article"
    if not settings["date_from"] <= record["date"] < settings["date_to"]:
        return "date"
    if not title or not record["authors"]:
        return "missing credits"
    if NOTICE.match(title):
        return "notice or retraction"
    if not settings["min_words"] <= len(text.split()) <= settings["max_words"]:
        return "abstract length"
    if text[-1] not in ".!?)]\"\u201d":
        return "possibly truncated"
    if LEFTOVER.search(text) or EMAIL.search(text):
        return "markup or email"
    if re.search(sensitive, f"{title} {text}", re.I):
        return "human-subject or clinical term"
    if any(phrase in title.casefold() for phrase in other_phrases):
        return "overlaps another family"
    if is_duplicate(record, seen, settings["near_duplicate"]):
        return "duplicate"
    return None


def select(family, other_phrases, seen, cache, settings):
    """Take the first PER_FAMILY acceptable articles, trying queries in order."""
    chosen, reasons = [], Counter()
    for phrase in family["queries"]:
        for number in range(settings["max_pages"]):
            params = build_params(phrase, number, settings)
            page = fetch(family["family"], params, cache, settings)
            records = sorted(map(parse, page["docs"]), key=lambda r: (r["date"], r["doi"]), reverse=True)
            for record in records:
                reason = reject_reason(record, seen, other_phrases, settings)
                if reason:
                    reasons[reason] += 1
                    continue
                seen.append(record)
                chosen.append((record, page))
                if len(chosen) == PER_FAMILY:
                    return chosen, reasons
            if len(page["docs"]) < settings["rows"]:
                break
    return chosen, reasons


def make_item(family, record):
    return {
        "id": digest("abstract-pilot:" + record["doi"])[:16],
        "family": family["family"],
        "split": family["split"],
        "text": record["text"],
        "schema": family["schema"],
        "source": record["doi"],
    }


def make_credit(item, record, page):
    return {
        "id": item["id"],
        "family": item["family"],
        "split": item["split"],
        "title": record["title"],
        "authors": record["authors"],
        "doi": record["doi"],
        "doi_url": f"https://doi.org/{record['doi']}",
        "publication_date": record["date"],
        "article_type": record["article_type"],
        "source_query": page["params"]["q"],
        "source_request": f"{API}?{urllib.parse.urlencode(page['params'])}",
        "retrieved_at": page["retrieved_at"],
        "source_abstract_sha256": digest(record["raw"]),
        "text_sha256": digest(record["text"]),
        "changes": "Markup and invisible characters removed; Unicode and whitespace normalized.",
        "license_policy_url": LICENSE_URL,
        "article_license_review": "PENDING",
        "retraction_review": "PENDING",
        "release_approved": False,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare PLOS abstracts for human annotation.")
    parser.add_argument("outdir", metavar="OUTDIR")
    outdir = Path(parser.parse_args().outdir).resolve()
    check_outdir(outdir)
    if (outdir / "natural.jsonl").exists():
        raise PilotError("OUTDIR already holds a finished run; use a new OUTDIR, "
                         "or delete its natural.jsonl to rebuild from the cache")

    config_text = (HERE / "families.json").read_text(encoding="utf-8")
    config = json.loads(config_text)
    check_config(config)
    settings, families = config["settings"], config["families"]
    cache = outdir / "cache"
    cache.mkdir(parents=True, exist_ok=True)

    items, credits, seen, sparse = [], [], [], []
    for family in families:
        others = [q.casefold() for f in families if f is not family for q in f["queries"]]
        chosen, reasons = select(family, others, seen, cache, settings)
        print(f"{family['family']}: {len(chosen)}/{PER_FAMILY}", flush=True)
        if len(chosen) < PER_FAMILY:
            sparse.append(family["family"])
            print(f"  rejected: {dict(sorted(reasons.items()))}")
        for record, page in chosen:
            item = make_item(family, record)
            items.append(item)
            credits.append(make_credit(item, record, page))
    if sparse:
        raise PilotError(f"too few abstracts for {', '.join(sparse)}; "
                         "adjust families.json and rerun (final outputs not updated)")

    expected = PER_FAMILY * sum(SPLITS.values())
    if len(items) != expected or len({i["id"] for i in items}) != expected:
        raise PilotError(f"expected {expected} unique items")

    natural = "".join(json.dumps(i, ensure_ascii=False) + "\n" for i in items)
    provenance = {
        "status": "LOCAL PILOT ONLY. Review each article's license and retraction status before release.",
        "license_policy_url": LICENSE_URL,
        "natural_jsonl_sha256": digest(natural),
        "families_json_sha256": digest(config_text),
        "items": credits,
    }
    write_atomic(outdir / "credits.json", json.dumps(provenance, ensure_ascii=False, indent=2) + "\n")
    write_atomic(outdir / "natural.jsonl", natural)
    print(f"Wrote {len(items)} items and their credits.")


if __name__ == "__main__":
    try:
        main()
    except PilotError as error:
        sys.exit(f"Error: {error}")
    except KeyboardInterrupt:
        sys.exit("Interrupted; rerun to resume.")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, re.error) as error:
        # Raw messages may contain local paths, so print only the error type.
        sys.exit(f"Error: {type(error).__name__}; check families.json and OUTDIR")
