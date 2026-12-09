# Governing Disclosure Risk — expanded author manuscript

Private working copy, 9 December 2026 (second correction pass). Build main.tex with latexmk -pdf main.tex from this directory using a standard TeX Live installation. All graphics are local. The reference source is Nube1/privacy-risk-thresholds at commit 5b5320dc11f6e6738f5844d3bbe53a89c901dfe0. The attached November PDF has SHA-256 5f98eaa9314eb82ce14dc380bb3d68c96d67bf013ad97c81e32af3b071e33e51.

The experiment directory contains parameters, runnable Python, results in CSV, and the TeX table bodies used in the new comparison. Run python experiment/compare.py with NumPy and SciPy. Package versions appear in experiment/versions.txt. All trials are synthetic. The generator validates simulated probabilities against exact binomial calculations. The figure manifest identifies inherited graphics. The full historical pipeline is available at the cited commit.

The study excludes confidential-register validation and human-reader evaluation. The prospective paired study is specified in the conclusion. Historical reproduction notes refer to their dated snapshots.

Review correction. The literature synthesis is Appendix G. Appendix A uses the current chapter and appendix locations for the software tables. See review_status.md for the dispositions of the book issues, the eight historical companion discrepancies, and the limits of the paper-review sign-off. See review_response.csv for PDF pages.


Second correction pass. The eight carried companion discrepancies are corrected in reruns/companion-discrepancy-fixes.patch, which applies to commit 5b5320dc. Chapter 12 now reports the reading-precision rerun at the chosen release. Chapter 15 now reports that the uniqueness check failed on three fresh registers. See reruns/README.md.
