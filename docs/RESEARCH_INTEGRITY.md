# Experiment provenance

The smoke test uses random images to check execution. Report measured classifier results separately, with the checkpoint hash, dataset split, class order, versions and CPU configuration. The [local run table](../reports/measured_results.md) describes the recorded cohort.

Calibrate quantization on the training split and freeze the model before evaluating held-out data. Record unsupported operators and runtime errors alongside successful runs. Preserve original authorship for adopted models and distinguish training from export, calibration and evaluation.

Keep restricted images and weights out of Git. Share only permitted aggregate outputs, source references and configuration files.
