# Reruns of 9 December 2026

Code: Nube1/privacy-risk-thresholds at 5b5320dc (branch peer-review-revisions), with wooldridge 0.5.0.
The public-file hashes match those recorded in artifacts-real/replication.json.

- fresh_register_checks.json: configs/paper.json rerun with seeds 20261209, 20261210 and 20261211,
  chosen before any result was seen. The checks were the calibration gap (band 0.03), the mean-cell
  error (1.5 cells) and the uniqueness relative error at the 5 per cent design fraction (limit 0.30).
  The paper seed is included as a reproduction check and gives 0.131, 0.205, 0.077, 0.248 and 0.156.
  The uniqueness check fails on all three fresh registers. Chapter 15 reports this result.
- ch12_sensitivity_current_policy.json: the reading-precision loop of scripts/realdata_replication.py
  at the release the current pipeline chooses (state, puma/100, education/4, experience/10, k_min = 1).
  The archived replication.json used puma/10 and k_min = 5. Its counts (1112, 814, 558) reproduce
  exactly at that setting. Chapter 12 reports this rerun.
- The companion corrections (commit 8ae11ce on this branch): the eight carried paper and documentation corrections, as one commit
  on 5b5320dc. The repository tests pass, and both number checks run in CI pass.
- experiment/last_mile.py (10 December 2026): numbers for the co-membership law (Section 9.6), the gain-set equilibrium (Section 10.9.3) and the learning rule (Section 19.8). Run it with the repository's src on PYTHONPATH and the repository root as its argument.
