<div align="center">

# JAX Animal Behavior System (JABS)

## JABS Behavior Classifier

**An open-source platform for standardized mouse behavioral phenotyping.**

[![Python 3.11-3.14](https://img.shields.io/badge/python-3.11--3.14-blue.svg)](https://www.python.org/downloads/)
[![PyPI version](https://img.shields.io/pypi/v/jabs-behavior-classifier.svg)](https://pypi.org/project/jabs-behavior-classifier/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/KumarLabJax/JABS-behavior-classifier/blob/v0.55.0.dev1/LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.7554%2FeLife.107259.3-green.svg)](https://doi.org/10.7554/eLife.107259.3)

[Documentation](https://jabs-tutorial.readthedocs.io/) · [User Guide](https://github.com/KumarLabJax/JABS-behavior-classifier/blob/v0.55.0.dev1/src/jabs/resources/docs/user_guide/overview.md) · [Sample Data](https://doi.org/10.5281/zenodo.16697331) · [Contact Us](mailto:jabs@jax.org)

---

![JABS Screenshot](https://raw.githubusercontent.com/KumarLabJax/JABS-behavior-classifier/v0.55.0.dev1/docs/assets/images/jabs_screenshot.png)

</div>

## Features

- **Interactive GUI** for behavior annotation and classifier training
- **Machine learning-powered** automatic behavior classification
- **XGBoost support** for high-performance classification
- **Command-line tools** for batch processing and HPC integration
- **Singularity containers** for reproducible deployments

## Quick Start

### Installation (Recommended)

```bash
# Using pipx (recommended)
pipx install jabs-behavior-classifier

# OR using uv
uv tool install jabs-behavior-classifier
```

### Run Without Installing

```bash
uvx --from jabs-behavior-classifier jabs
```

### Launch JABS

```bash
jabs              # Launch the GUI
jabs-init --help  # View project initialization options
```

> **Note:** The first launch may take a few minutes to initialize. Subsequent launches will be much faster.

## Installation Options

<details>
<summary><strong>Install from PyPI</strong></summary>

```bash
pip install jabs-behavior-classifier
```

To include optional extras, use bracket notation. For example, to install with NWB export support:

```bash
pip install "jabs-behavior-classifier[nwb]"
```

Available extras:

| Extra | Description                              |
|-------|------------------------------------------|
| `nwb` | NWB export support (`pynwb`, `ndx-pose`, `ndx-multisubjects`, `ndx-jabs`) |
| `sleap` | Conversion of SLEAP tracking to JABS pose files (`sleap-io`) |
| `extra-classifiers` | Additional classifier choices: CatBoost (`catboost`) and LightGBM (`lightgbm`) |

</details>

<details>
<summary><strong>Install from Source</strong></summary>

```bash
# From GitHub
pip install git+https://github.com/KumarLabJax/JABS-behavior-classifier.git

# Specific branch or commit
pip install git+https://github.com/KumarLabJax/JABS-behavior-classifier.git@branch-name

# From local clone
git clone https://github.com/KumarLabJax/JABS-behavior-classifier.git
cd JABS-behavior-classifier
pip install .
```

</details>

<details>
<summary><strong>Virtual Environment Setup</strong></summary>

```bash
python -m venv jabs.venv

# Linux/macOS
source jabs.venv/bin/activate

# Windows
jabs.venv\Scripts\activate.bat

pip install jabs-behavior-classifier
```

</details>

<details>
<summary><strong>macOS: Enable XGBoost</strong></summary>

XGBoost requires the OpenMP library, which doesn't ship with macOS:

```bash
brew install libomp
```

</details>

## Command Line Tools

| Command                | Description                                    |
|------------------------|------------------------------------------------|
| `jabs`                 | Launch the JABS GUI                            |
| `jabs-init`            | Initialize a new project or recompute features |
| `jabs-classify`        | Run a trained classifier                       |
| `jabs-export-training` | Export training data from a project            |
| `jabs-cli`             | Collection of utility commands                 |

Run `<command> --help` for detailed usage information.

## Prerequisites

JABS requires pose files generated from the Kumar Lab's mouse pose estimation neural networks:
- **Single mouse:** [deep-hrnet-mouse](https://github.com/KumarLabJax/deep-hrnet-mouse)
- **Multi-mouse:** Under development — [contact us](mailto:jabs@jax.org) for more information

## Singularity/Apptainer (Linux)

We provide Singularity/Apptainer definition files and SLURM batch scripts for running
JABS on Linux compute clusters. See
[vm/README.md](https://github.com/KumarLabJax/JABS-behavior-classifier/blob/v0.55.0.dev1/vm/README.md)
for build instructions and usage details.

## Project Portability

JABS uses four version numbers to track compatibility:

| Version                | Description                                          |
|------------------------|------------------------------------------------------|
| **Package version**    | Bumped every release                                 |
| **Feature version**    | Bumped when feature values or storage format changes |
| **Classifier version** | Only checked for classifier pickles of old releases   |
| **Prediction version** | Bumped when prediction storage format changes        |

### Artifact Compatibility

| Artifact                    | Portability              | Best For                          |
|-----------------------------|--------------------------|-----------------------------------|
| **Project folders**         | Cross-version compatible | Long-term storage, upgrades       |
| **Exported training data**  | Same JABS version        | Sharing, archiving, HPC workflows |
| **Trained classifiers**     | Same feature version     | Sharing, large-scale predictions  |

<details>
<summary><strong>Detailed Portability Information</strong></summary>

**Project folders** are the most compatible for upgrades. The vast majority of JABS upgrades allow transparent upgrades (e.g., re-generation of features) within the project folder without user interaction. We will provide instructions for changes that are not automatically compatible. Project folders are large but are almost always compatible across JABS versions.

**Exported training data** is compatible across computers but should generally not be considered compatible across JABS package versions. Once we add the appropriate version checks, error messages should be clearer about when and why these aren't compatible across versions. A common use case is to export training data from a project folder, transfer it to an HPC cluster, and then train and run a classifier using the `jabs-classify` command from the same version of JABS that was used to export the training file.

**Trained classifiers** are saved as `.h5` files, by the GUI in the project's `jabs/classifiers` directory or with **File→Export Classifier**, and by `jabs-classify train`. They load fast and work across operating systems, Python versions, library versions and JABS releases, for every classifier type. The two JABS installs must have the same feature version. We use these for large-scale predictions in pipelines—for example, using exported training data to train a classifier that then classifies many videos.

Earlier JABS releases saved classifiers as Python pickles (`.pickle`), which only load with the library versions that wrote them. JABS still reads those; `jabs-cli export-classifier` converts one without retraining.

</details>

## Documentation

- **[ReadTheDocs Tutorial](https://jabs-tutorial.readthedocs.io/)** — Complete user guide and tutorials
- **[User Guide](https://github.com/KumarLabJax/JABS-behavior-classifier/blob/v0.55.0.dev1/src/jabs/resources/docs/user_guide/overview.md)** — Markdown documentation
- **[Sample Data](https://doi.org/10.5281/zenodo.16697331)** — Test datasets for demonstration

## Contributing

Interested in contributing? Check out our:
- [Contributing Guide](https://github.com/KumarLabJax/JABS-behavior-classifier/blob/v0.55.0.dev1/CONTRIBUTING.md)
- [Development Guide](https://github.com/KumarLabJax/JABS-behavior-classifier/blob/v0.55.0.dev1/docs/development/development.md)

## Citation

If you use JABS in your research, please cite:

> Choudhary, A., Geuther, B. Q., Sproule, T. J., Beane, G., Kohar, V., Trapszo, J., & Kumar, V. (2025). JAX Animal Behavior System (JABS): A genetics informed, end-to-end advanced behavioral phenotyping platform for the laboratory mouse. *eLife*, 14:RP107259. https://doi.org/10.7554/eLife.107259.3

## License

Copyright (c) 2023-2026 The Jackson Laboratory.

The JABS Behavior Classifier is released under the [MIT License](LICENSE).

## Acknowledgements

JABS was influenced by JAABA (Janelia Automatic Animal Behavior Annotator) developed by the Branson lab at Janelia Research Campus of the Howard Hughes Medical Institute. We are grateful for their pioneering work in automated behavior classification.

> Kabra, M., Robie, A., Rivera-Alba, M. et al. JAABA: interactive machine learning for automatic annotation of animal behavior. *Nature Methods* 10, 64–67 (2013). https://doi.org/10.1038/nmeth.2281

---

<div align="center">

**[The Jackson Laboratory](https://www.jax.org/)** · [Kumar Lab](https://www.kumarlab.org/)

[jabs@jax.org](mailto:jabs@jax.org)

</div>
