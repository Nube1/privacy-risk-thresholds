# Review status for the corrected expanded manuscript

The page map in review_response.csv covers the 16 consolidated book issues. A page reference identifies where the author responds. The dispositions below distinguish a completed manuscript change, a result demonstrated under assumptions, and a question requiring new evidence. Numbers in the CSV are PDF pages.

## Consolidated book issues and supplied notes (§§1–49)

| Issue | Disposition |
|---|---|
| G1 | Decision definition, evidence gate and discretionary action specified. The worked record tests whether the reader can distinguish eligibility from authorisation. |
| G2 | Scope documented. The synthetic and public examples do not validate a confidential institutional release. The prospective paired shadow study is specified and remains unperformed. |
| G3 | Expected-loss implication proved under a fixed severity and stated design. The manuscript distinguishes the loss budget from statistical error. |
| G4 | Composition derived under nested events, with a counterexample for pooled information. No general dependence model fitted to a real register. |
| G5 | Four decision policies compared on paired synthetic requests and checked against analytic probabilities. Human auditability, institutional deliberation and field outcomes remain unmeasured. |
| G6 | Frameworks connected to separate promises; separate binding requirements can each block release. No hierarchy is claimed for every product. |
| G7 | Three reader routes provided. Research material retained in Appendices C–E; the detailed stress and planning work remains there, with its decision implications in the main text. |
| G8 | Failure chapter and log completed. One failure is measured in simulation; the pooling and valuation cases are constructed examples. |
| G9 | Release authority, affected parties, limited mandates, small-team review and escalation described. These institutional conditions have to be checked locally. |
| G10 | Four kinds of evidence distinguished and applied to a reviewer’s decision. |
| G11 | Loss units, subgroup limits and contested valuations explained. Stakeholder-specific losses have not been elicited in a real institution. |
| G12 | A held-out challenge was evaluated in simulation. Strategic coverage outside the tested scenario family remains open. |
| G13 | Exposure history, review expiry and early reopening triggers distinguished. Dates and authorities remain institution-specific. |
| G14 | Record reconstruction, amendment and a recalculation exercise provided. Independent readers have not been evaluated. |
| G15 | Post-release worksheet, responsibility and resumption conditions specified. No live response exercise is reported. |
| G16 | Versioned changes, fresh confirmation and reassessment of exposed products specified. No field evidence on long-term learning is claimed. |

The original gap analysis, its institutional extension and its constructive programme overlap. Some implementation choices differ from the suggested table of contents. The composition law sits in Chapter 9, the failure cases in Chapter 20, and the literature review in Appendix G. The full protocol simulation uses risk strata with known laws. It tests the statistical choice under a controlled budget; it does not simulate organisational pressure or measure legal compliance. The Chapter 5 power calculation gives explicit results for selected dependence patterns. It does not give an empirical power curve for the full operating menu. The figure manifests identify the historical source snapshot; they are not a unique executable run identifier for every historical number.

## Earlier book and repository reviews

The source review, REVISIONS.md and OPEN_ITEMS.md refer to several dates. Later recorded fixes supersede older statements. The expanded text describes all nine governance elements, gives the strict-mode qualification, and distinguishes a missing entry from a missing software field. Hard-coded locations in the two Appendix A software tables were still wrong in the 312-page edition; the corrected edition uses manuscript cross-references. Appendix G now supplies the requested selective literature review. The full historical bibliography has not been independently checked entry by entry. The older proposal to split the model-proposal chapter was not adopted. Moving the research chapters and supplying a reader guide was the structural change made here.

The eight numbered paper, documentation and output discrepancies carried forward by the historical reproduction notes were rechecked on 9 December 2026 against the cited commit (5b5320dc, branch peer-review-revisions). Each is now corrected in its own source. The changes form one commit, `reruns/companion-discrepancy-fixes.patch`. The repository test suite passes on it, and so do both number checks run in CI: 223 of 223 run values in the long form and 60 of 60 quoted decimals in the JPC article.

| Item | Checked against | Correction made |
|---|---|---|
| 2 | `experiments.py` plans | The long form and `main.tex` now say that three releases each drop one key component and that the fourth coarsens experience to ten-year bands. |
| 3 | `artifacts-real/neural_comparison.json` | 11 of 12 state-bootstrap intervals exclude zero. The neural appendix and Chapter 14 now say so. They also explain why the comparison still carries no weight: an unconverged baseline, nine states per split and overlapping splits. |
| 7 | `results.json` measures.journalist | The dispersion range now includes 0.59 at π = 0.5. |
| 8 | `results.json` evaluation | CLAIMS_EVIDENCE now uses the current values: ablation 0.081 to 0.025 (match rate), shift calibration gap 0.003 to 0.073, and differencing 0.45, 0.65 and 0.65. The older 0.003, 0.61 and 1.00 are attributed to the earlier register. |
| 10 | `expected_length_bound`, `chain_audit.json` | 720 and 43,247 hold at the stored risks 0.0913 and 0.11619. Rounded inputs give 704 and 39,221. The worked example and the JPC article print the unrounded risks and call the figures upper bounds for an idealised bet. |
| 11 | `sequential.monitoring_study` | 1.05 is now described as a ratio of mean upper bounds. The code keeps `width_ratio` for compatibility and adds `upper_bound_ratio`. |
| 12 | `credit.differencing_risk` | 0.65 is now described as a mean of per-cell posteriors. |
| 13 | `programme_robustness.py`, `robustness_table.py` | `robustness.json` and the table script carry a provenance entry separating the two subgroup floors (different draws, different start levels). |

Still open on the companion side: the IFC submission files in `submissions/` (docx and pdf) are frozen copies and were not regenerated. The long form cites `goodfellow2016` without a bibliography entry, a fault that predates these corrections. The patch has to be applied and pushed by the author. Nothing was pushed to GitHub.

## Reruns that changed the book (9 December 2026)

- Chapter 12: the reading-precision paragraph now uses the release that the chapter's pipeline chose. The census rates are 0.540, 0.443 and 0.357, where the archive printed 0.371, 0.271 and 0.186 for an older release (puma/10, k = 5). The archived counts reproduce exactly at the older release. The mortgage figures are unchanged.
- Chapter 15 and Appendix A: the first prespecified test of the uniqueness check, on three fresh registers, failed every time. Errors at the design fraction were 0.341, 0.382 and 0.303, all conservative. The calibration and mean-cell tests passed. An earlier session reported that this check failed only once. That report could not be reproduced with the cited code, and the book reports the rerun above. See `reruns/`.

## Internal disciplinary reviews and paper rounds

The repository also contains a six-perspective public-data review and multiple rounds on the JPC article and IFC long form. These are internal review records. Existing paper responses document earlier fixes. This manuscript revision does not certify closure of every referee comment about those submissions. The round-four record retains, among others, exact group-sequential boundaries, alternative targeting and release policies, a borrower-level continual-observation comparison, a production registry, and broader central-bank evidence. The chain audit in the earlier paper used one register. The new three-register committee simulation has a different design and does not retrospectively extend that audit.

For sign-off, the book’s formal definitions, synthetic findings and operational procedures can be checked in this copy. Claims of field benefit require institutional data and independent evaluation. Paper-specific numerical discrepancies require changes and checks in the relevant manuscripts and outputs.

## The six "last mile" reviews (10 December 2026)

The six reviews of the corrected edition were written from its table of contents. Each recommendation was checked against the text before anything was changed. Where the book already did what a review asked, the text was made easier to find. Where a proposed formula contradicted the book's own results, the underlying concern was met in a correct form.

| Recommendation | Finding in the text | Change made |
|---|---|---|
| Composition law $P(E_L)=1-F(\min_i p_i)$ as the keystone (§9.5.1) | Section 9.5 already derived this law. It equals $\max_i R_i$, so it is not computable "pooled" risk. Proposition 9.3 shows that no function of the per-release risks bounds the pooled risk, and the Census pooled attack reached 0.709 against a union bound of 0.381. Adopting the law as the governing rule would understate the pooled risk and reverse the chapter's main result. | Section 9.5 now names three events: the pooled event, the union of single-release successes and the threshold special case. It gives each event's law and a rule for which event governs. It separates candidate-set intersection from "every release succeeds", and per-target risk from "at least one member of T". |
| Scoring criterion for the committee study | Scores were reported but not stated as such. | Section 13.8 now lists unsafe approval and unnecessary withholding (both scored against the held-out evaluator), calibration for the audited estimand and expected disclosure per request. It states that no weighting is claimed and that the truth is known only by design. |
| Falsification condition for the field study | The study was specified without refuting results. | Section 21.8 now has five registered results that would count against the claim: no gain in reconstruction, checks that never bind, cost beyond the registered limit, displacement, and decisions made elsewhere. It also says that a lower wrong-release rate cannot be tested without ground truth. The review's calibration and adequacy failures in the field are therefore not offered as tests. |
| Strategic-adversary rule; "no translation exists" between the regimes | Proposition 10.2 already translates the two regimes: every attack's success is at most $e^\varepsilon\kappa+\delta$. The formal guarantee still needs the baseline κ, so it is not "unconditional on any adversary". | New Section 10.9.2 separates two moves. A new procedure is bounded by the ceiling. New auxiliary information is covered by neither regime. It gives triggers to reopen a decision, and Chapter 21 now points to it. |
| Framework primacy rule | The book's position is that both promises bind where made, not frequentist primacy. | Section 10.9.1 now says so explicitly. |
| Institutional preconditions | Scattered across Sections 7.4, 8.6 and 16.6. | Section 16.6 now opens with four conditions and how they depend on one another, and the Chapter 17 starting declarations record them. The review's "single risk appetite" became "one principal or a recorded procedure for resolving disagreement", in line with Section 8.6. |
| Definition signposting | The definition already sat in §1.7 "The answer in brief", not §1.3. The review's tuple ⟨A, θ̂, U, τ, w, h, σ⟩ is not the book's $D=(R,\mathcal A,T,E,\Pi,h,s,a)$. | Section 1.7 is retitled "The answer in brief: what a release decision is" and opens by naming the definition as the formal core. The reader's guide says the same. |
| Interaction of the two clocks | Partly present. | Section 7.8.1 now names the uncovered exposure interval between a signature's expiry and the next decision. |
| Minimum evidence set for replay | Present as a list of fields. | Section 16.6 now calls that list the minimum for replay. |
| Formal meta-learning update rule | Not adopted. Section 19.7 deliberately routes changes in tolerance and valuation to renewed authority, not an automatic parameter update. A formula would undo that. | None. |
| Joint composition law and strategic equilibrium | These are research problems; Sections 21.2, 21.3 and 21.7 already state them. | None. |

## Learning rule, joint composition law and equilibrium (10 December 2026)

Following the author's instruction, the three items earlier left as research problems are now in the book as stated and proved results. Each was checked numerically before being written in. `experiment/last_mile.py` regenerates every number, writing `experiment/last_mile.json` and two table bodies. It runs against the repository at 5b5320dc with wooldridge 0.5.0.

| Item | Where | What it establishes | What stays open |
|---|---|---|---|
| Joint composition law | §9.6, Proposition 9.6, Table 9.1 | For exact-key candidate-set attacks, pooled risk = E[1/(1+S)], where S is the number of co-members of the target. It gives Bonferroni and nested envelopes from the marginal counts, a Jensen bound from mean co-membership, and a binomial form under independence. On the Census composition the law reproduces the pooled 0.709; the marginals allow 0.228 to 0.792, and independence gives 0.792. In the nine-loan example, independence predicts 0.783 against an exact 1. | Noisy readings: the law then needs the joint distribution of likelihood ratios across vintages (§21.2). |
| Strategic-adversary equilibrium | §10.9.3, Proposition 10.7, Table 10.1 | In a leader–follower game with a value per success and costs per attempt, every best response lies in the gain set. The floors are ordered: equilibrium ≤ gain set ≤ all-paying. On the stored chain-audit risks, the equilibrium floor drops to 40 at costs of 0.04 and 0.10 while the robust floor stays at 100; the margin between the two best attacks is 0.011 of V. | The values and costs are illustrative and unmeasured. Repeated games with learning or pooling adversaries are not characterised. Insiders are outside the game (§21.3). |
| Learning rule | §19.8, Proposition 19.7 | Versioned state with three update steps: U1 expands the declared set and defines the set of decisions to reassess; U2 updates the transition law by a frame-sampled conjugate update that plans but does not certify; U3 proposes a tolerance that takes effect only once the authority signs. False certification across all versions is at most α under a spending sequence fixed in advance. | Coverage outside the declared set, which U1 can only shrink over time. |

The U2 numbers (31 gains in 2,000 histories) and the cost grid in Table 10.1 are illustrative and are labelled as such. All the other numbers come from stored results or from exact calculations.
