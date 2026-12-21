# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

### Changed

### Fixed

## [1.0.0] - 2026-12-22

Initial release of the Nemotron-Labs Cascade-3 30B-A3B single-DGX-Spark TensorFold recipe, scaffolded
from the shared single-Spark TensorFold template.

Adapted from the template for Cascade-3's `nemotron_h` hybrid Mamba-attention MoE: the
`tensorfold-native` `-Dgpu=spark` server build (instead of the dedicated NemoChonk target), a
standard Hugging Face checkpoint validator, plain-decode serving defaults (`DRAFTS=0`; the
checkpoint has no MTP head and no official drafter), sampling defaults matching the NVIDIA model
card (temperature 1.0, top_p 0.95), and a memory fit check for the hybrid layout. The recipe
serves a ModelOpt NVFP4 conversion (`sharpe-nl/Nemotron-Labs-Cascade-3-30B-A3B-NVFP4`, quantized
from `nvidia/Nemotron-Labs-Cascade-3-30B-A3B`) because the pinned native engine does not serve
the official plain-BF16 checkpoint (see the README compatibility note).

### Added

- Nemotron-Labs Cascade-3 30B-A3B single-Spark TensorFold recipe: Docker image plus start/stop/status
  scripts running a dedicated TensorFold CUDA server on one GB10/SM12.1 device.
- Editable `model-config.env` with serving defaults.
- Decode and prefill benchmark report generator and memory fit check.
- Offline model and image preparation workflow with compressed bundles.
- Safe uninstall script that removes only recipe-owned resources.
