# EdgeAI-Lab

Does a smaller quantized classifier also run faster on CPU? The benchmark compares PyTorch FP32, ONNX Runtime FP32 and calibrated QDQ INT8 on the same evaluation images.

## Recorded CPU run

| Backend | Median latency per batch, ms |
| --- | ---: |
| PyTorch FP32 | 11.5613 |
| ONNX FP32 | 1.21995 |
| ONNX INT8 | 2.755 |

[The timing table](reports/measured_results.md) covers 200 samples at batch size one. INT8 reduced file size while taking longer than ONNX FP32 in this run. Hardware, thread configuration and checkpoint provenance limit comparisons across machines. Peak RSS measures the whole process.

## Check the pipeline

```sh
python -m pip install -e ".[dev]"
python -m pytest -q
python -m edgeai smoke-test
```

The lightweight smoke test uses synthetic images. Install `python -m pip install -e ".[full]"` for training, export, model-dependent tests and the dashboard. Use Python 3.12.

## Compare a classifier

Train or import a supported checkpoint, freeze preprocessing and class order, export to ONNX, then calibrate on a training-only subset. Use disjoint evaluation images and record the processor, versions, threads and input hashes. Compare top-1 accuracy, prediction agreement and tail latency alongside size.

[Commands and dashboard](docs/RUNBOOK.md) · [Protocol](docs/EXPERIMENT_PROTOCOL.md) · [Provenance](docs/RESEARCH_INTEGRITY.md) · [Reading the results](docs/RESULTS_GUIDE.md)

## Attribution

[MIT](LICENSE) covers the code. External datasets, model weights and third-party software retain their own terms.
