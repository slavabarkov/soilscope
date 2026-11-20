<p align="center">
  <img src="https://github.com/user-attachments/assets/36f66372-d4c7-4d95-b26a-d3c3d42139b2" alt="Soil spectroscopy modeling"/>
</p>

Code supporting the experiments from the paper **[From field-scale to large-scale spectral libraries: Tabular foundation models in soil spectroscopy](https://doi.org/10.1016/j.geoderma.2026.118138)**.

This repository provides a framework for benchmarking modern tabular foundation models against established chemometric and machine learning baselines on soil spectroscopy data. Models are evaluated on field-scale and farm-scale digital soil mapping datasets from [LimeSoDa](https://doi.org/10.1016/j.geoderma.2025.117337) and on [OSSL](https://doi.org/10.1371/journal.pone.0296545), a large, nearly global, open-access soil spectral library.

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for Python package management.

```bash
uv sync
```

For the experiments that use TabPFN 3, a one-time license acceptance may be required. Please see [TabPFN: Accessing model weights](https://docs.priorlabs.ai/how-to-access-gated-models) for details.

## Usage

Experiment settings are defined via YAML configuration files. Configuration files can be found in the [config/](config/) folder.

Run evaluation on LimeSoDa:

```bash
uv run python benchmark.py --config config/config_limesoda.yaml
```

Run evaluation on OSSL:

```bash
uv run python benchmark.py --config config/config_ossl.yaml
```

## Citation

```bibtex
@article{barkov2026spectral,
  title    = {From field-scale to large-scale spectral libraries: {Tabular} foundation models in soil spectroscopy},
  author   = {Viacheslav Barkov and Jonas Schmidinger and Robin Gebbers and Martin Atzmueller},
  journal  = {Geoderma},
  volume   = {476},
  year     = {2026},
  pages    = {118138},
  doi      = {10.1016/j.geoderma.2026.118138},
  issn     = {0016-7061},
}
```
