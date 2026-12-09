# Audit against the Muller formula and the Wikipedia list of AI-writing signs (10 December 2026)

Chapter 1 says that each explanatory chapter follows Muller et al. (2008): it names the reader's belief, breaks it with a fact, asks one question, alternates the argument with people in the published record or at the Bank, and closes by answering the question. This audit checks every chapter against the six steps. It also checks the prose against the Wikipedia list of AI-writing signs. Counts come from `experiment/audit.py`, a text scan, and every flagged passage was then read by hand.

## Steps 1 to 3: the belief, the breaking fact and the question

The openings of all 19 original chapters, the conclusion and Appendices C–E follow steps 1 to 3. Each states a belief in its strongest form, breaks it with a measured fact, and asks one question. Examples: 0.466, 0.064 and 0.023 for one file (Chapter 3); a 0.52 chance of release at the boundary (Chapter 4); a 0.744 risk inside a 10-anonymous release (Chapter 11).

The failure chapter, Chapter 20, did not follow the steps. It opened with a scene and had no belief, no question and no answer. It now opens with the belief that a failure after a correct process means someone erred. The study in §13.8 breaks it: 2,370 of 25,000 unsafe approvals occurred with no error anywhere. The chapter then asks one question, keeps Grace's scene, and ends with "The answer", which names three kinds of failure and the remedy for each.

## Step 5: alternating the argument with people

The measure is the longest run of substantial paragraphs, outside the proofs and practice boxes, that never mentions the Bank's cast.

| Chapter | Before | After | Change |
|---|---|---|---|
| 3 | 23 | 15 | Naledi finds both measures in the archive under one heading |
| 6 | 22 | 18 | The chair asks how long the registered audit takes |
| 9 | 21 | 13 | Tomás's pooled event; Naledi's co-member question |
| 10 | 25 | 13 | Naledi runs the noisy counts; Grace raises the published protocol |
| 12 | 19 | 17 | The chair asks whether the gap is a simulation artefact |
| 13 | 19 | 13 | The chair's question opens §13.8; Naledi reads the sensitivity curve |
| 14 | 23 | 10 | The department's question to Naledi; Grace's question about new sources |
| 4 | 16 | 16 | The chair's question added to the loss section |

Each beat adds no number and no claim of evidence. The cast is fictional, and the reader's guide says so.

## Step 6: closing with the answer

Every original chapter ends by answering its question, sometimes under a title other than "The answer". Three chapters had material added after the answer, which broke the close:
- **Chapter 4:** "What an upper bound buys in units of harm" now comes before "The decision the chair signed".
- **Chapter 10:** the material on disagreeing checks, adapting adversaries and the equilibrium is now a section placed before "Two regimes in one record", and that answer now includes the adapting-adversary rule.
- **Chapter 17:** the incident and replay worksheets now come before the checklist, and the answer paragraph covers them.

The answers of Chapters 9, 13, 15, 16 and 19 now include results added since the draft: the co-membership law, the committee study, the fresh-register failure of the uniqueness check, and the learning rule. Two stale statements were corrected. Chapter 15 said the protocol had "no comparative evidence yet", and Chapter 16 said "No such comparison has been run". Both now name the simulated comparison and the field study that has not been run.

## AI-writing signs

The scan covered:
- the listed vocabulary (crucial, pivotal, robust, highlight, showcase, landscape, tapestry, underscore, foster, Additionally, notably, and others);
- copula avoidance ("serves as", "stands as");
- negative parallelisms ("not only … but", "rather than");
- trailing "-ing" analyses;
- hedging disclaimers;
- summary openers;
- em dashes;
- vague attributions.

Across all chapters the rate is 0 to 0.4 per thousand words. Chapter 17 reaches 1.3 only because its table uses `---` as an empty-cell marker. Reading the hits by hand left two real cases, both in added sections, and both were fixed: "the crucial evidence" (Appendix G) and "robust floor", an undefined term, in §10.9.3. The other hits are defined technical terms ("robust gate", "robust risk", `robustness_table.py`).

The Wikipedia page warns against treating its signs as the problem itself. The underlying problems it names are unsupported significance claims, superficial analysis, vague attribution and claims that sources do not support. The number checks in the repository cover the last of these: every printed figure traces to a stored result or a script. The other three were not found in the passages read.

## Not changed

- **Proofs and practice boxes:** they follow the formula by design, coming after the answer.
- **Appendices A, B, F and G:** reference material, not explanatory chapters.
- **Long technical runs that remain (12 to 18 paragraphs):** these sit inside single derivations, where a break would interrupt a proof sketch.
