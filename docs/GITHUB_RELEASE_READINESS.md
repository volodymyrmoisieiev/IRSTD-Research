# Release verification · 16 December 2026

See [component licenses](../THIRD_PARTY_NOTICES.md) and the [release inventory](../release/v1.0.0/README.md). The checks below describe the prepublication audit.

## Verification

| Check | Outcome |
|---|---|
| Accepted IRDST results | 172 data rows, SHA-256 `9a838440cc6983efa7e26e8c88b5bfeb5227b4f4e6be764b3deef4eaf7c45fe6` |
| External results | 344 rows, SHA-256 `64c0e5704004b90a830dca1c5843f30755850de8cf848d5dcc5f043490368dde`. Matches full ACCEPTED.json. Smoke excluded. |
| Comparison | All 18 files in the two evaluation folders matched the original accepted run directories byte for byte. Test runtime CSV SHA-256 `3f427cb3be09ac8900fc41e7c468189b4987114fe7d5f346c00b44e2753c3318`. The verifier checks all 24 F1 values against TP, FP and FN, shared thresholds, both FPS columns against test mean latencies, and table and chart coverage. |
| Source | 75 Python files and 45 notebooks compiled without cell execution. Outputs and execution counts empty. 15 original test modules and both runners retained. |
| CPU tests | Isolated Python 3.12.16, offline wheels, GPU hidden. 11 synthetic preprocessing and reporting tests passed. Pillow and Matplotlib/pyparsing deprecation warnings. Direct pins in repro/requirements-offline.txt. |
| Frozen demo | Registry configuration and threshold fingerprints passed. Eight checkpoints, ten aliases. Notebook 27 file and evaluator hashes matched. All 14 support inputs verified against the original ZIP, including the pinned font change below. |
| Installer | Local ZIP (381,482,116 bytes) and all eight source files matched frozen digests, ZIP members and external roster. The loose-file installer verified all eight staged and installed files. Simulated GitHub responses exercised all URLs, reuse and corruption rejection. Redirect policy and size limits passed. Conflicting bytes and traversal/absolute destinations rejected. No deserialization. Live GitHub delivery remains untested. |
| Privacy (prior audit) | Reviewed four aggregate/UI PNGs and metadata. Scanned readable files for personal paths, private links, Drive IDs and common secret patterns. Removed saved approvals and identifiers. Artificial drive-path rejection fixture retained. Pattern scans cannot certify absence of secrets. |
| Notices | Git blob hashes verified for the three upstream license texts. See [review](../THIRD_PARTY_NOTICES.md). |

Run `python -B verify.py` from the export. Run `python -B download_weights.py --check` after installation. All eight checkpoints passed `python -B -m demo.check_weights` using CPU inference on a synthetic 97 × 129 grayscale image with all ten aliases checked. The demo pins 14 portable support files when the original ZIP is absent. Static checkpoint string inspection found Colab benchmark paths and build metadata, retained to preserve original bytes. No training, GPU inference, remote writes, UI smoke or full test discovery were performed. The synthetic tests exercise a limited subset. No claim of numerical replay or complete archival coverage.

## Evidence and portability

- Official run `38d31b8e77ae0b05e711e7e083ec89ea9a5b8b7aeb391e3514f7ff68c74a0125`. External run `f14e353ba8e3a7137fef6992b35f0ed71764fc5a7bafc2d252319de17a2e3e33`. The accepted summary files, runtime, operating points and registry receipts are byte copies. Training epoch tables are extracts. The public provenance file is a derivative with original receipt hashes. Private per-image records, split files, raw shards, spreadsheets and session history stay outside Git.
- The demo reads results/final_test directly. The external package builder reads the accepted configuration under results/cross_dataset. The public root protocol omits private references. For byte-exact packaging obtain the original protocol from the authorized bundle in a separate private workspace and verify SHA-256 `52c364762c32f04f2f18b360a0384013370ed048c333f3754b4c94a64d739f4e`. Do not commit it.
- Notebook 02 now uses IRSTD_FONT or Matplotlib DejaVu Sans. In private archive mode the demo accepts only original code cells or the exact reviewed pair of original and portable code digests. The six original support notebooks and all other frozen inputs remain byte-preserved inside the private ZIP. Model definitions, scoring and thresholds were not edited. Cleaned launchers and protocol are derivatives, unsuitable as byte replacements for signed packages.
- Colab defaults and recorded cloud paths are platform-specific. Set IRSTD_DRIVE_PROJECT and applicable IRSTD_LOCAL_WORK, IRSTD_LOCAL_CACHE, IRSTD_WORK, IRSTD_CACHE, IRSTD_CACHE_COLAB, IRSTD_MOUNT, IRSTD_DRIVE_MOUNT or IRSTD_DRIVE_ROOT where exposed. Notebook 27 retains its original parameter cell. Keep staging beneath the designated VM root. Supply IRSTD_UNET_NOTEBOOK_ID, IRSTD_DNANET_NOTEBOOK_ID and IRSTD_BENCH_NOTEBOOK_ID privately only for authorized integrations.
- Executed notebook 37 was checked against its private receipt. Relative to the original six-cell launcher, the first code cell changed mode, approval and budget. Two extra cells restored missing dependencies and one was empty. The v2 launcher additionally changes staging and execution cells. Neither is advertised as an exact replay. Keep the executed copy private. The original external assets ZIP is separately required under outputs/cross_dataset_evaluation_preparation/colab.

## Full replay limitations

1. Verify authorized processed inputs and package digests against repro/provenance.json. Restore private package fixtures under outputs/full_training_preparation/colab_packaging with the listed relative paths and associated sidecars and candidate notebooks. The two sibling fixtures now resolve inside ignored fixtures/. Missing package tests have explicit skips. Other integration tests still require the documented inputs.
2. For full replication, reconcile private probability shards and backups, and validate the interactive UI and full authorized replay separately. Only aggregate figures and the empty UI were selected. No sample imagery or restricted bundle is included.
