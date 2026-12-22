# Reporting a CPU inference comparison

Record the CPU model, runtime versions, thread settings, batch sizes, checkpoint hash and validation manifest. Reuse the same classifier, preprocessing and held-out examples. Fit quantization ranges on a disjoint training subset.

Compare top-1 accuracy, prediction agreement, median and p95 latency, throughput, file size and process memory. Keep the number of warm-up and measured runs with the table. Report per-class changes when available.

The [saved run](../reports/measured_results.md) is specific to one evaluation. The synthetic test checks the software path. Preserve the run metadata and model lineage with any performance table.
