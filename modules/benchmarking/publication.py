"""Static, printable companion to the searchable leaderboard. No remote assets."""
from hashlib import sha256
from html import escape
import json


def e(value):
    return escape(str(value))


def link(url, label):
    return f'<a href="{e(url)}" target="_blank" rel="noopener noreferrer">{e(label)} ↗</a>'


def number(value):
    return f"{value:.2f}" if isinstance(value, (int, float)) else e(value)


def table(b, start=0, stop=None):
    rows = list(b["rows"])
    if not b.get("unranked"):
        rows.sort(key=lambda r: -r["score"])
    extras = list(dict.fromkeys(k for r in rows for k in r if k not in ("model", "method", "score", "url")))
    headers = "".join(f"<th>{e(k)}</th>" for k in extras)
    headings = f"<th>#</th><th>System</th>{headers}<th>{e(b['metric'])}</th>"
    lines = []
    rank = None
    single_method = len({r["method"] for r in rows}) == 1
    for i, row in enumerate(rows):
        if i == 0 or row["score"] != rows[i-1]["score"]:
            rank = i + 1
        if i < start or (stop is not None and i >= stop):
            continue
        score = row["score"]
        name = link(row["url"], row["model"]) if row.get("url") else e(row["model"])
        if not single_method and row["method"] != row["model"]:
            name += f'<span>{e(row["method"])}</span>'
        cells = "".join(f'<td>{number(row.get(k, "—"))}</td>' for k in extras)
        bar = f'<i style="width:{score}%"></i>'
        lines.append(f'<tr><td>{"—" if b.get("unranked") else rank}</td><td>{name}</td>'
                     f'{cells}<td class="points">{number(score)}{bar}</td></tr>')
    method = " · " + e(rows[0]["method"]) if single_method else ""
    return (f'<div class="paper-table"><table><thead><tr>{headings}</tr></thead>'
            f'<tbody>{"".join(lines)}</tbody></table></div>'
            f'<div class="cite">{e(b["scope"])}{method} · {len(rows)} results</div>')


def group(b, start=0, stop=None):
    source = e(b["source"]) if b.get("evaluation") else link(b["url"], b["source"])
    if b.get("code"):
        source += " &nbsp; " + link(b["code"], "KGGen code" if b["id"] == "mine" else "Code")
    heading = f'<h3>{e(b["title"])}</h3>' if stop is None else ""
    return (f'<section class="study"><div class="cite">{source}</div>{heading}'
            f'<p>{e(b["context"])}</p>{table(b, start, stop)}<p class="take">{e(b["action"])}</p></section>')


def report(data):
    groups = {b["id"]: b for b in data["boards"] if not b.get("evaluation")}
    local = [b for b in data["boards"] if b.get("evaluation")]
    reviewed = e(data["reviewed"])
    pages = []
    digest = sha256(json.dumps(list(groups.values()), sort_keys=True).encode()).hexdigest()[:12]

    def page(tag, title, body, cls=""):
        pages.append((tag, title, body, cls))

    for b in local:
        if b.get("protocol") != "Text2KGBench":
            page("Local evaluation", "Strategy comparison", group(b) + """
<h3>How to read this run</h3>
<p>The first run in the plan is the baseline. Δ measures the macro F1 difference in percentage points. The interval uses the same resampled families on both sides. An interval that includes zero is inconclusive.</p>
<p>The report describes the saved predictions. It cannot verify training exposure, runtime or the identity of the checkpoint. Consult the run manifest before drawing conclusions.</p>""")
            continue
        for start in range(0, len(b["rows"]), 16):
            end = min(start + 16, len(b["rows"]))
            span = f' · {start+1}–{end}' if len(b["rows"]) > 16 else ""
            page("Text2KGBench", b["title"] + span, group(b, start, end) + """
<p>WebNLG and TekGen contribute equally to mean F1. The full WebNLG split counts University twice, following the original evaluator. The pilot weights ontologies equally within each dataset.</p>
<p>The benchmark excludes relations absent from each sentence’s reference. Unfiltered F1 keeps all predictions. Formatting variants share the same generations.</p>""", "night")

    contrasts = [
        ("redoc", ("Gemini 2.5 Flash preview 05-20", "Few-shot prompt"),
         ("Gemini 2.5 Flash preview 05-20", "GrOWL-RAG"), "Ontology retrieval with supplied entities",
         "Retrieval increased recall while precision fell. If typed mentions come from an earlier model, measure its errors too."),
        ("mine", ("GPT-5.4-mini", "LMKG · fold"), ("GPT-5.4-mini", "LMKG · enrich"),
         "Combining document and chunk extraction",
         "Enrich recovered more annotated facts. Judge unsupported edges separately before choosing the larger graph."),
        ("edc", ("GPT-4", "EDC"), ("GPT-4", "EDC+R"), "Refining an open extraction",
         "The additional refinement round improved exact F1. Include retrieval and mapping when comparing inference cost."),
        ("lettria-extended", ("Qwen3-8B", "augmented"), ("Qwen3-4B", "augmented"),
         "A smaller model on the same augmented task",
         "The small gap is descriptive. These numbers alone cannot establish that the smaller model generalizes better."),
    ]
    findings = []
    for key, first, second, heading, note in contrasts:
        if key not in groups:
            continue
        b = groups[key]
        lookup = {(r["model"], r["method"]): r["score"] for r in b["rows"]}
        if first not in lookup or second not in lookup:
            continue
        a, z = lookup[first], lookup[second]
        names = first[1]+" → "+second[1] if first[0] == second[0] else first[0]+" → "+second[0]
        findings.append(f'<section class="finding"><div class="cite">{link(b["url"], b["source"])}'
                        f' · {e(b["metric"])}</div><b>{e(heading)}</b> · {e(names)}'
                        f'<div class="gain">{number(a)} → {number(z)} &nbsp; ({z-a:+.2f} pp)</div>'
                        f'<p>{e(note)}</p></section>')
    if findings:
        page("Key comparisons", "What changes the result?",
             '<p class="intro">Each pair comes from one study. Differences are percentage points within that task. The scales measure different outcomes.</p>' + "".join(findings))
    page("Reading guide", "Choose a method for your documents", """
<p class="intro">Start with what the system receives. A model given typed entities solves a smaller task than one reading raw pages. That distinction changes which baseline is fair.</p>
<div class="route"><b>01</b><div><h3>Known ontology</h3>
<p>Give the extractor the text and definitions of the permitted properties. Compare full-schema prompting with retrieval of relevant ontology fragments. For long documents, track the evidence for every fact through chunking and merging.</p>
<em>Measure directed triple F1, evidence support and invalid properties.</em></div></div>
<div class="route"><b>02</b><div><h3>No supplied ontology</h3>
<p>Extract mentions and relations in the document’s own language. Resolve aliases before combining repeated statements. Compare how many source facts survive and whether merging collapses distinct entities.</p>
<em>Measure fact recovery and independently judge a sample of assertions.</em></div></div>
<div class="route"><b>03</b><div><h3>Extract first, map later</h3>
<p>Save the open graph before linking its predicates to a target ontology. Preserve unmatched but supported facts for review. Count facts lost in mapping and include the cost of the mapper.</p>
<em>Report both discovery quality and final target-schema F1.</em></div></div>
<p class="callout">For an OntoLab comparison, use the same documents across all three approaches. Compare native open graphs separately from the mapped graphs. Exact target labels alone cannot measure open discovery.</p>
""")
    page("Scoring protocol", "What earns a match?", """
<p class="intro">OntoLab exact v1 compares a set of directed triples per case. The subject, relation and object must all match as strings. Each distinct prediction can earn one match.</p>
<h3>A worked example</h3>
<p>The key says that Solven built pump P4. A system returns the correct fact twice and also invents an installation site.</p>
<div class="example"><div>Reference</div><code>P4 → maker → Solven</code>
<div>Prediction 1</div><code>P4 → maker → Solven &nbsp; ✓</code>
<div>Prediction 2</div><code>P4 → maker → Solven &nbsp; duplicate</code>
<div>Prediction 3</div><code>P4 → site → North &nbsp; extra</code></div>
<div class="stats"><div><b>50.00</b>Precision</div><div><b>100.00</b>Recall</div><div><b>66.67</b>Case F1</div></div>
<p>One true positive, one false positive and no misses. Each duplicate is recorded once in the duplicate count and adds no match. Unknown properties remain in the prediction set. Reversing the relation, changing a sign or dropping a unit changes the literal match.</p>
<h3>Aggregation</h3>
<p><b>Micro F1</b> pools all cases. Compute 2TP / (2TP + FP + FN). Precision is TP / (TP + FP) and recall is TP / (TP + FN). Undefined ratios are zero.</p>
<p><b>Macro F1</b> computes pooled F1 in each reference family that contains a positive fact and averages those scores equally. All empty cases still count toward pooled totals. Report false positives on negative cases when interpreting precision.</p>
<p class="callout">A supported fact missing from the key is a benchmark false positive. Audit disagreements with reviewers blinded to system identity before interpreting them as hallucinations.</p>
""")
    page("Study design", "A fair comparison", """
<p class="intro">A shared test split makes a comparison possible. Evidence about generalization also depends on supervision, compute and how the labels were created.</p>
<h3>Freeze the benchmark</h3>
<p>Separate entire source documents, templates and near-duplicates across splits. Hold out ontology families for transfer claims. Have two independent annotators label the test facts and adjudicate disagreements. Freeze the reference before inference.</p>
<h3>Specify what each system can use</h3>
<p>Record the model and adapter revisions, prompt, examples, schema access, mapping rules, decoding, seed and token budget. Tune voting and checker thresholds only on development families. Collect GPU time, calls, latency and memory separately.</p>
<h3>Account for every case</h3>
<p>Missing, extra and duplicate IDs invalidate a run. A valid empty list can be correct on a negative case. Timeouts and errors receive no correct-empty credit and suppress ranking for the comparison. A malformed record is rejected.</p>
<h3>Quantify uncertainty</h3>
<p>The local evaluator draws 2,000 bootstrap samples of the positive families with replacement, using seed 0. Paired 95% percentile intervals compare each run against the first. With one family the interval is unavailable. A few families or training seeds give weak evidence of generalization.</p>
<h3>Separate kinds of evidence</h3>
<p>Reported numbers come from papers or repositories. Rescoring needs the original predictions. Reproduction requires fresh inference under the declared protocol. A local score is evidence about submitted outputs only.</p>
<p class="callout">Retain input and prediction digests, code revision and score files. Review aggregation risks and redistribution rights before releasing even a small set of results.</p>
""")
    def add(tag, title, keys, note="", cls=""):
        chosen = [groups.pop(k) for k in keys if k in groups]
        if chosen:
            page(tag, title, "".join(map(group, chosen)) + note, cls)

    add("Document evidence", "With ontology guidance", ["redoc", "climate"], cls="compact")
    add("Document evidence", "Without a supplied schema", ["mine", "kggen"], cls="compact")
    add("Mapping", "From open facts to a schema", ["edc"], """
<h3>What refinement changes</h3>
<p>The paper compares extraction followed by definition and canonicalization with one additional refinement round. Compare rows with the same open extractor. The model name does not describe the cost of the entire pipeline.</p>
<p class="callout">WebNLG appears again in other studies. Their splits, preprocessing and match criteria differ. A shared dataset name does not establish a common ranking.</p>""")
    for suffix, title in (("dbpedia_webnlg", "WebNLG"), ("wikidata_tekgen", "TekGen")):
        add("Sentence extraction", title+" across protocols",
            [prefix+"-"+suffix for prefix in ("original", "lmkg", "fork")], cls="compact triples")
    for key, title in (("prompt", "One-shot prompts"), ("classic", "Fine-tuned models"), ("extended", "Augmented training")):
        add("LettrIA", title, ["lettria-"+key], cls="compact dense" if key == "prompt" else "compact")
    add("Development history", "The earlier OntoLab experiment", ["history"], """
<h3>Limits of the original evaluation</h3>
<p>The development set was consulted repeatedly. Models helped construct the key, in part from predictions by the evaluated systems. The reported numbers use a relaxed word-overlap rule and averages across five extractors.</p>
<p>Archived Main used four extraction answers and recorded checker scores. The archived Text2KGBench prototype used one pass and canonical labels. OntoLab KG Extractor v1.0 copies source mentions.</p>
<p class="callout">For a publication claim, evaluate v1.0 and its baselines on an untouched reference with independent annotations. Keep the historical comparison in the development record.</p>""")
    for b in groups.values():
        page(b["scope"], b["title"], group(b))
    sources = []
    seen = set()
    for b in data["boards"]:
        if b.get("evaluation") or b["url"] in seen:
            continue
        seen.add(b["url"])
        sources.append(f'<div class="source-note">{link(b["url"], b["source"].split(" · ")[0] if not b["source"].startswith("Original") else "Text2KGBench")}'
                       f'<p>{e(b["url"].split("#")[0])}</p></div>')
    for start in range(0, len(sources), 9):
        page("Sources and scope", "Source register", """
<p>Selected studies cover document extraction, sentence benchmarks and graph recovery. This is a curated sample. It excludes unresolved score versions and makes no claim to a complete literature search.</p>
<p>The source links in each table identify the underlying comparison. Some MINE-1 baselines are cited secondhand by LMKG. Model names in the GitHub groups link to archived metric files.</p>
""" + "".join(sources[start:start+9]) + f"""
<p class="callout">Suggested citation · IndustriAgents, OntoLab-AI, Knowledge graph extraction benchmark report, edition 01. Catalog {digest}, reviewed {reviewed}. Cite original experiments when using their results.</p>""")
    count = sum(len(b["rows"]) for b in data["boards"] if not b.get("evaluation"))
    total = len(data["boards"])-len(local)
    toc = "".join(f'<a href="#p{i}"><span>{e(title)}</span><b>{i:02}</b></a>'
                  for i, (_, title, _, _) in enumerate(pages, 2))
    note = "This edition contains fictional demo predictions." if local and local[0]["scope"] == "Demo" else (
        "Local results come from submitted predictions." if local else "This edition covers reported results only.")
    cover = f"""
<div class="hero"><div class="kicker">Benchmark report &nbsp; / &nbsp; Edition 01</div>
<h1>Knowledge graph<br>extraction</h1>
<p>How models turn documents into facts, with and without a supplied ontology</p></div>
<div class="stats"><div><b>{count}</b>Reported results</div><div><b>{total}</b>Comparison groups</div><div><b>3</b>Extraction approaches</div></div>
<p>{note} Tables use a 0–100 scale. Rankings apply within each group. The source links identify the reported experiments. No external run has been independently reproduced here.</p>
<h3>Contents</h3><div class="toc">{toc}</div>
<p class="cite">Literature reviewed {reviewed} &nbsp; · &nbsp; Catalog {digest} &nbsp; · &nbsp; OntoLab exact v1</p>"""
    pages.insert(0, ("Research series", "", cover, "cover"))
    sheets = []
    for i, (tag, title, body, cls) in enumerate(pages, 1):
        heading = f"<h2>{e(title)}</h2>" if title else ""
        sheets.append(f'<section class="sheet {cls}" id="p{i}">'
                      f'<div class="folio"><a href="#p1">◈ OntoLab</a><span>{e(tag)}</span></div>'
                      f'{heading}{body}<div class="foot">OntoLab-AI &nbsp; / &nbsp; KG extraction'
                      f'<span>{i:02} &nbsp; / &nbsp; {len(pages):02}</span></div></section>')
    return "".join(sheets)
