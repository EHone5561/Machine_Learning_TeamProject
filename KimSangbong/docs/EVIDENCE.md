# Provenance and evidence

The submission packages work completed on December 8, 2026 and validates its new notebook entry on December 9, 2026 KST. No new model or research experiment was run. The upstream historical source reference is `0376d38c6f8186d80424bcf19ec598e5f25f10c0`. The M1 local Git branch has no commits. The manifest identifies the exact shipped file revisions and the prior checked-in revision applies only to its historical source.

| Packaged source | Experiment and role |
| --- | --- |
| `results/inspection/` | **ALICE-M1-TRAJECTORY-INSPECTION-20261208-v1**. Hash-verified development inventory and saved telemetry feature table. |
| `results/classification/` | **SIM-CONTACT-STATE-20261208-v1**. Archived predictions for both pairings and conditional Sim gain intervals. |
| `results/method/` | **M1-FINAL-METHOD-20261208-v1**. Verified metrics, held-out permutation attribution, feature coefficients and reviewed Sim errors. |
| `results/motion/` | **M1-FINAL-CLUSTERING-SCORING-20261208-v1**. Motion profile references, assignments, descriptors, score validation and original executable parity. |
| `results/rotation/` | **SIM-ROTATION-INVERSE-20261208-v1**. Projected video ordinal/angle measurements, held-out rotation metrics and paired loss intervals. |

The representative wrist trajectories are the archived 64-point nominal sagittal paths for the rank-1 within-domain profiles. Their episode keys and canonical active sides come from `representatives.csv` and `episode_assignments.csv`. Their torso-frame coordinates come from the trajectory inspection's `nominal_fk_curves.csv`, filtered to those keys and observed active arms. These are derived wrist coordinates in meters.

The historical clustering work used seed 20261208, 60 subsamples, five held-out shuffles and 499 diagnostic permutations. Its score intervals used 1,000 stratified bootstrap draws. Notebook 02 only loads and summarizes evidence. The original analysis used Python 3.10. The production/verification lock uses Python 3.14 and retains joblib 1.6.0, NumPy 2.5.5, pandas 3.1.2, SciPy 1.18.1 and scikit-learn 1.9.1. Notebook execution adds JupyterLab and nbclient under the same lock. Inference is single-threaded and episode-local.

The notebook launcher imports copied frozen runtime modules. The adapter uses the same Guarded → Centered → motion call sequence as the executable and loads the same three resources from `models/`. The original executable is retained byte for byte. The notebook launcher resolves the local resource directory, checks each hash and runs one trajectory per frozen call for deterministic notebook batch behavior. The remaining runtime source files retain their original bytes.

[Trajectory inspection evidence](https://drive.google.com/drive/folders/17xsIv2xhJfoiebtdJEhPOBn-rLi8_FnO) · [Centered classification evidence](https://drive.google.com/drive/folders/1CfxOt2KNl40jifk0KuOaE9g3pM-tIZw6) · [Final method evidence](https://drive.google.com/drive/folders/1jKY0vLrN75jjSteM0GbvNwalf3U0BSNb) · [Motion and scoring evidence](https://drive.google.com/drive/folders/1OTK9XjtI1kO5ZnKdKGPUJ-C_xip5qTv0) · [Rotation evidence](https://drive.google.com/drive/folders/1GjtWCsYm1rXNsXcbCesXt4DtuPZMrGA3)
