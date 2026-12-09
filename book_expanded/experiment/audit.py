"""Audit the book's chapters against the Muller formula and the Wikipedia AI-writing signs."""
import json
import pathlib
import re
import sys

root = pathlib.Path(sys.argv[1])
main = (root/'main.tex').read_text()
order = re.findall(r'\\input\{((?:chapters|additions)/[^}]+)\}', main)
CAST = r'Naledi|Tom\\?\'?a?s|Tomás|Grace|Pieter|the chair\b|chair\'s|Thursday committee'
SIGNS = {
 'ai_vocab': r'\b(crucial|pivotal|robust|landscape|tapestry|testament|underscore[sd]?|highlight(s|ed|ing)?|showcas\w*|foster\w*|delve\w*|intricate|interplay|vibrant|enduring|garner\w*|meticulous\w*|boasts?|leverag\w*|multifaceted|seamless\w*|notably|Additionally)\b',
 'no_copula': r'\b(serves as|stands as|functions as|acts as|represents a)\b',
 'neg_parallel': r'\b(not only\b.{0,80}\bbut|rather than|not just\b)',
 'ing_tail': r', (highlighting|underscoring|emphasizing|reflecting|ensuring|contributing to|fostering|showcasing|making it)\b',
 'hedge': r'(does not by itself establish|should be treated as|should not be confused|based on available|it is important to note|it is worth noting|plays? a (key|crucial|vital|central) role)',
 'summary': r'\b(In summary|In conclusion|Overall,|To sum up)\b',
 'emdash': r'---|—',
 'weasel': r'\b(experts|observers|critics|scholars) (argue|note|say|have)',
}
def strip(t):
    t = re.sub(r'(?m)%.*$', '', t)
    t = re.sub(r'\\begin\{(tikzpicture|lstlisting|table|figure|equation|align\*?)\}.*?\\end\{\1\}', ' ', t, flags=re.S)
    return t
def expand(path, seen=()):
    t = (root/(path+'.tex')).read_text()
    return re.sub(r'\\input\{(additions/[^}]+)\}', lambda m: expand(m.group(1)), t)
out = []
for path in order:
    if not path.startswith('chapters') and path != 'additions/failures':
        continue
    raw = expand(path)
    t = strip(raw)
    title = re.search(r'\\chapter\*?\{([^}]*)\}', t)
    words = len(re.findall(r'[A-Za-z]+', t))
    paras = [p for p in re.split(r'\n\s*\n', t) if len(re.findall(r'[A-Za-z]+', p)) > 25]
    cast = [bool(re.search(CAST, p)) for p in paras]
    run = best = 0
    for c in cast:
        run = 0 if c else run + 1
        best = max(best, run)
    body = t[title.end():] if title else t
    first = ' '.join(re.sub(r'\\[a-z]+\*?(\[[^]]*\])?(\{[^}]*\})?', ' ', p) for p in [x for x in re.split(r'\n\s*\n', body) if len(x.split())>20][:2])
    secs = re.findall(r'\\section\*?\{([^}]*)\}', t)
    q = [s for s in re.findall(r'[^.?!]*\?', ' '.join(paras[:6])) if len(s.split())>5]
    rec = dict(file=path, title=title.group(1) if title else path, words=words, paragraphs=len(paras),
               cast_paragraphs=sum(cast), longest_run_without_story=best,
               has_answer_section=any(s.lower().startswith('the answer') for s in secs),
               early_question=q[0].strip()[:200] if q else None,
               opening=re.sub(r'\s+', ' ', first)[:420],
               last_section=secs[-2] if len(secs) > 1 and secs[-1] == 'Proofs' else (secs[-1] if secs else None))
    for k, pat in SIGNS.items():
        rec[k] = len(re.findall(pat, t, flags=re.I if k not in ('ai_vocab',) else 0))
    rec['signs_per_1000'] = round(sum(rec[k] for k in SIGNS) / max(words, 1) * 1000, 2)
    out.append(rec)
json.dump(out, open('/home/claude/audit/audit.json', 'w'), indent=1)
for r in out:
    print(f"{r['file'][9:30]:22s} w={r['words']:5d} cast={r['cast_paragraphs']:3d}/{r['paragraphs']:3d} run={r['longest_run_without_story']:3d} ans={int(r['has_answer_section'])} q={'y' if r['early_question'] else 'n'} vocab={r['ai_vocab']:2d} rather={r['neg_parallel']:2d} cop={r['no_copula']:2d} ing={r['ing_tail']:2d} hedge={r['hedge']:2d} dash={r['emdash']:2d} /1k={r['signs_per_1000']}")
