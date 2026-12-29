"""Show the prompts made from the fictional examples. No model is loaded."""
import sys

from groups import build
from questions import cases, check_chat, list_chat, load, save

passages = load('examples/passages.jsonl')
public, _ = cases(passages)
rows = [{'step': 'list', 'id': case['id'], 'chat': list_chat(case)} for case in public]
rows += [{'step': 'check', 'label': label, 'chat': check_chat(case, value)}
         for group in build(passages, 'value') for case, value, label in group]
save(sys.argv[1], rows)
print(len(public), 'questions and', len(rows) - len(public), 'training checks from', len(passages), 'fictional passages')
