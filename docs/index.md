# MerXen Documentation

MerXen pre-processes, segments, and analyses MERSCOPE and Xenium spatial
transcriptomics datasets. By default, every row is a paired adjacent-section
experiment — one Vizgen MERSCOPE and one 10x Xenium run with the same 300-gene
custom panel — but the workflow can also run MERSCOPE-only or Xenium-only
analyses with the same downstream stages that do not require both platforms.

The pipeline is orchestrated by [Nextflow](https://www.nextflow.io/), with all
scientific logic living in the installable Python package `merxen`.

![MerXen pipeline overview](images/merxen_metro_map.svg)

The two platform lines run the same per-platform stages independently and
converge at alignment; dashed stations are governed by a parameter. See
[Metro map](metro-map.md) for what the diagram does and does not show.

## Who these docs are for

- **Users** running the pipeline on their own data — start at
  [Getting started](getting-started.md), then [Samplesheet format](samplesheet.md)
  and [Running the pipeline](running-the-pipeline.md).
- **Developers** extending or debugging the Python package — start at
  [Pipeline architecture](pipeline.md), then [Python API](python-api.md) and
  [Development workflow](development.md).

## Table of contents

### Usage
- [Getting started](getting-started.md) — install, first run, smoke test.
- [Samplesheet format](samplesheet.md) — CSV schema and examples.
- [Running the pipeline](running-the-pipeline.md) — Nextflow invocation,
  resuming, caching.
- [Configuration](configuration.md) — environment variables, `nextflow.config`
  parameters, and Pydantic config models.
- [Outputs](outputs.md) — directory layout and artifacts produced by each stage.
- [Manual landmark registration](stages/manual-registration.md) — standalone
  prepare, label and register workflows for image pairs, including Zeiss CZI.
- [Cell-type annotation overview](annotation-overview.md) — what the map-first
  annotation does, its outputs, how panels are trusted, and the exact rule
  behind each cell-type level.
- [Filtering cells by confidence](annotation-filtering.md) — choosing the
  cells and label level an analysis trusts from the per-cell statuses, the
  dataset QC columns and the strict view.

### Pipeline stages
- [SpatialData build](stages/spatialdata-build.md)
- [Segmentation](stages/segmentation.md) (Cellpose-SAM + ProSeg)
- [Atera transcript-density input](stages/atera-transcript-density.md) (native-grid third channel before Cellpose)
- [Cellpose HITL model selection](stages/cellpose-hitl.md) (optional model plumbing)
- [Cellpose annotation pilot](hitl/annotation-guide.md) (initial crop correction workflow)
- [Choose and correct HITL crops](hitl/pilot-workflows.md) (automatic or viewer-selected regions)
- [Managed annotation and model training](hitl/managed-annotation-training.md) (viewer editing, transfer and named model reuse)
- [Enrichment](stages/enrichment.md)
- [Image registration](stages/register-images.md) (post-Xenium IF onto the mask grid)
- [Manual landmark registration](stages/manual-registration.md) (standalone workflows, not a stage of `main.nf`)
- [Mask image quantification](stages/mask-image-quantification.md)
- [Allen CCF registration](stages/ccf-registration.md) (mouse atlas regions, coordinates and automatic cortical lines)
- [Cortical depth](stages/cortical-depth.md)
- [QC](stages/qc.md)
- [Mutually exclusive co-expression rate (MECR)](stages/mecr.md)
- [Section alignment](stages/alignment.md)
- [Comparison](stages/comparison.md)
- [Visualization](stages/visualization.md)
- [Spatial gene analysis](stages/spatial-gene-analysis.md)
- [Squidpy clustering](stages/clustering-squidpy.md)
- [Distance from object](stages/distance-from-object.md)
- [MapMyCells](stages/mapmycells.md)
- [GASTON spatial domains](stages/gaston.md)
- [Reference-based annotation](stages/annotation.md) (in development); start
  with the [annotation overview and method](annotation-overview.md) for what
  the annotation does and how each cell type is defined.

### Developer reference
- [Pipeline architecture](pipeline.md) — stage graph and data flow.
- [Metro map](metro-map.md) — regenerating the pipeline overview diagram.
- [Python API overview](python-api.md) — subpackage map with key functions.
- [CLI reference](cli.md) — every `merxen` subcommand.
- [Development workflow](development.md) — testing, linting, contributing.
- [Versioning and releases](versioning.md) — which release you ran, what
  counts as a major, minor or patch change, changelog entries and release steps.
- [Cellpose HITL testing guide](hitl/testing-guide.md) — runtime acceptance and
  the planned custom-model checks.

### Plans
- [10x Atera support](plans/atera-support-plan.md) — reading Atera
  whole-transcriptome bundles in the build stage, and the downstream changes.

## Project files at a glance

| Path | Purpose |
|------|---------|
| [workflows/main.nf](../workflows/main.nf) | Nextflow DSL2 entry point |
| [workflows/nextflow.config](../workflows/nextflow.config) | Nextflow parameters and resource limits |
| [workflows/modules/](../workflows/modules/) | One `.nf` process per pipeline stage |
| [src/merxen/](../src/merxen/) | Installable Python package |
| [src/merxen/config.py](../src/merxen/config.py) | Pydantic config schemas |
| [src/merxen/palette.py](../src/merxen/palette.py) | MerXen brand colours (figures, metro map, badges) |
| [src/merxen/cli/](../src/merxen/cli/) | Click CLI entry points |
| [tests/](../tests/) | pytest test suite, mirrors `src/merxen/` |
| [envs/environment.yml](../envs/environment.yml) | Conda env (Python 3.12 + pip) |
| [envs/environment.alignment.yml](../envs/environment.alignment.yml) | Conda env used by Nextflow `ALIGN` |
| [envs/environment.clustering-gpu.yml](../envs/environment.clustering-gpu.yml) | RAPIDS env used only by clustering compute |
| [envs/environment.mender.yml](../envs/environment.mender.yml) | Pinned CPU environment used only by MENDER compute |
| [containers/](../containers/) | Dockerfiles for the base, clustering-GPU and MENDER images |
| [envs/environment.gaston.yml](../envs/environment.gaston.yml) | Pinned GASTON runtime |
| [containers/Dockerfile.gaston](../containers/Dockerfile.gaston) | CUDA-enabled GASTON image |
| [pyproject.toml](../pyproject.toml) | Dependencies, `merxen` entry point, tool config |
| [.env.example](../.env.example) | Required environment variables |

## Project standards

Contribution rules and code standards live in [AGENTS.md](../AGENTS.md). All
contributors (human and AI) are expected to follow them. [CLAUDE.md](../CLAUDE.md)
imports `AGENTS.md` for Claude Code and adds only Claude-specific notes.
