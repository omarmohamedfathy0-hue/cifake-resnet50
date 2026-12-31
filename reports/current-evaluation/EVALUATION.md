# CIFAKE evaluation and split-integrity update

The December 31, 2026 local audit found **378 distinct RGB images shared between the local training and test directories**. The audit covered 100,000 training files and 20,000 test files. No conflicting-label RGB groups were found within either directory.

A deterministic ONNX evaluation selected 100 test images per class. The initial sample scored **196/200 (98.00%)**. Four sampled images matched the local training directory. After excluding that overlap and exact sample duplicates, **192/196 were correct (97.96%; macro F1 0.9796)**. Source image files and model weights were unchanged.

The directory audit does **not** verify that the original checkpoint was trained from that same local training directory. Exact-match removal also does not address all near duplicates or source correlations. These test images have been evaluated before; this is reproduction evidence, not an unseen-source benchmark.

A separate historical full-test checkpoint evaluation recorded **19,586/20,000 (97.93%)**. The full inference run and full original training were **not repeated** in this batch. Keep that historical score separate from the new cleaned sample result. A final dataset split needs documented provenance, overlap remediation and an independent evaluation source.

See [aggregate split audit, confusion matrices and model fingerprint](evaluation.json). Individual image identifiers, images and weights are excluded.
