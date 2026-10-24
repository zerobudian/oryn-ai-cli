# Third-party notices

`budian/openjev06.py` adapts the OpenJev v0.3 prompt contract and the uncached scalar-head inference path from **IamBusy/OpenJev-Vision** (formerly IamBusy/OpenJev), commit `c3daafec4319a23a2c5a5e9b3c7d7da25cb283a3`, under Apache License 2.0. The original license is preserved at `licenses/OpenJev-Apache-2.0.txt`. Modifications: local-only loading, one fixed binary safety question, uncached full candidate evaluation, CPU/CUDA dtype selection, and integration with Budian's bounded deadline gate. No training or model weight modification is performed. Numerical parity and application accuracy require separate validation.

**Mapika/decider**, commit `91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc`, is an optional Apache-2.0 local Python dependency. Its original full source archive is supplied separately; its unmodified top-level license is also preserved at `licenses/decider-Apache-2.0.txt`. Its external `Mapika/decider-0.8b` checkpoint retains its own Apache-2.0 terms and model-card limitations.

The complete **vLLM** source snapshot at `ecd1e12553e66b9a318e7e5259cbe3b5b07f2a77` is supplied without source patches. It retains its Apache-2.0 license and all bundled third-party notices; its unmodified top-level license is also preserved at `licenses/vLLM-Apache-2.0.txt`. Source preservation does not imply the snapshot's CUDA/ROCm/CPU binaries have been built or certified here.

Qwen, decision weights, PEFT, PyTorch and other dependencies retain their original licenses. No model weights are included in Budian's Python wheel.
