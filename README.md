<p align="center">
  <img src="https://github.com/user-attachments/assets/36f66372-d4c7-4d95-b26a-d3c3d42139b2" alt="Soil spectroscopy modeling"/>
</p>

## Setup

This project uses [uv](https://docs.astral.sh/uv/) for Python package management.

```bash
uv sync
```

## Usage

Run evaluation on LimeSoDa:

```bash
python benchmark.py --config config/config_limesoda.yaml
```

Run evaluation on OSSL:

```bash
python benchmark.py --config config/config_ossl.yaml
```