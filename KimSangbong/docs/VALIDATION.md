# Submission validation

**ALICE-M1-NOTEBOOK-SUBMISSION-20261209-v1** · December 9, 2026 KST · Windows x64 laptop · Python 3.14.0 · CPU

The submission wraps the existing frozen launcher sequence and retains the existing executable. The validation below tests packaging and compatibility. Archived scientific results remain attributed to their original experiments.

## Clean notebook runs

`01_Inference.ipynb`, `02_Analysis.ipynb` and `03_Visualization.ipynb` each ran start to finish in a fresh Jupyter kernel. The notebooks retain their executed outputs. Analysis and visualization ran from saved evidence in their own kernels. Visualization wrote 22 individual figures as PNG at 300 DPI and SVG.

The smoke test exercised a single CSV, recursive directory and nested ZIP, including duplicate basenames, Unicode filenames, both supported schemas, both domain routes, unreadable CSV and ZIP content, OS metadata, unrelated files and unsafe archive members. ZIP bytes remained unchanged. The score fields matched exactly between the ZIP, directory and singleton invocations in this fixture. Notebook inference passed with outbound Python socket calls blocked in the smoke test. Jupyter uses a local loopback connection between its driver and each kernel.

## Full 91-episode replay

The replay verified SHA-256 for both original source archives and their 91 episode members before staging. Notebook 01 executed over the native inputs in a fresh kernel. The test ran an isolated copy of the one-file executable on the native, second-schema and reflected variants and compared the results with the notebook or its shared frozen engine. The executable was run in a directory containing the binary alone. All variants contained the same 91 source episodes.

| Comparison | Categorical differences | Largest decision-score difference | Largest quality-score difference |
| --- | ---: | ---: | ---: |
| Native notebook vs fresh standalone | 0 | $1.11\times10^{-16}$ | 0 |
| Second-schema notebook engine vs fresh standalone | 0 | $1.11\times10^{-16}$ | 0 |
| Reflected notebook engine vs fresh standalone | 0 | $1.11\times10^{-16}$ | 0 |
| Native notebook vs prior archived executable results | 0 | $1.11\times10^{-16}$ | $7.11\times10^{-15}$ |

The compared categories include outcome calls, Real/Sim routes, methods, legacy component counts, arm-recovery flags, motion profiles and reference/quality statuses. Gate probabilities, expert scores, distances and margins also matched at floating-point precision. All 48 reflected Real fixtures exercised guarded arm recovery. The second-schema conversions in this replay exactly matched the native notebook numeric outputs. The fresh standalone comparisons used absolute tolerance $10^{-12}$ and no relative tolerance.

This is a regression replay on the existing development cohort. The archived out-of-fold analysis answers the distinct development transfer question. OS-enforced network isolation of the one-file executable and validation on a second Windows machine were outside the test setup.

[Machine-readable replay receipt](../results/submission_validation.json) · [Frozen release receipt](../results/motion/executable_verification.json) · [Replay commands](../README.md#reproduce-the-validation)
