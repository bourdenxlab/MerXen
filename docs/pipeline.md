# Pipeline architecture

MerXen is a Nextflow DSL2 pipeline that drives Python stages through a single
CLI. Each Nextflow process calls one `merxen <subcommand>` with a JSON config
emitted by the workflow, and stages hand zarrs and masks to each other through
channels.

## Stage graph

![MerXen pipeline overview](images/merxen_metro_map.svg)

The metro map is the orientation view; it omits the segmentation fan-out,
per-row multiplicity, and single-platform mode. See [Metro map](metro-map.md)
for the full list of simplifications. The graph below is the precise version.

```
┌───────────────────────┐
│ samplesheet.csv (row) │
└──────────┬────────────┘
           │ flatMap → row-level active platform inputs
           │ (analysis_mode paired|merscope|xenium)
           ▼
  ┌─────────────────┐
  │ BUILD_SPATIAL-  │   raw MERSCOPE / Xenium export
  │ DATA            │ → source_spatialdata.zarr
  └────────┬────────┘
           ▼
  ┌──────────────────────┐
  │ SEGMENT subworkflow  │
  │ CELLPOSE_SEGMENT GPU │ → mask, transcripts, affine
  │ PROSEG_SEGMENT CPU   │ → proseg_base_latest.zarr
  └──────────┬───────────┘
           ▼
  ┌─────────────────┐
  │ ENRICH          │   per-shape gene assignment tables
  │                 │ → latest_input.zarr (with tables)
  └────────┬────────┘
           ▼
  ┌─────────────────┐
  │ REGISTER_IMAGES │   optional, Xenium: post-run IF onto
  │                 │   the mask grid (Explorer matrix +
  │                 │   DAPI affine refinement)
  └────────┬────────┘
           ▼
  ┌─────────────────┐
  │ MASK_IMAGE_     │   Cellpose-mask image-channel
  │ QUANTIFICATION  │   min/median/mean/max/IQR table
  └────────┬────────┘
           ▼
  ┌─────────────────┐
  │ QC              │   cell-level + transcript-assignment
  │                 │   metrics, histograms, violins
  └────────┬────────┘
           ├──────────────► MECR (independent branch)
           │                 WHB-derived gene-pair rates
           ▼
      (paired on pair_id when both platforms are active)
           │
           ▼
  ┌─────────────────┐
  │ ALIGN           │   optional VALIS DAPI MERSCOPE→Xenium
  │ ALIGN_QC        │   DAPI registration report collation
  └────────┬────────┘
           │
    ┌──────┴──────┐
    ▼             ▼
┌────────┐   ┌───────────┐
│COMPARE │   │ VISUALIZE │  paired or single-platform
│paired  │   │           │  plots
└────────┘   └───────────┘
                  │
                  ▼
           ┌───────────────────┐
           │ SPATIAL_GENE_     │  cell Moran/Geary plus direct
           │ ANALYSIS          │  transcript point patterns
           └───────────────────┘
                  │
                  ▼
           ┌───────────────────┐
           │ CLUSTERING_       │  Scanpy/Squidpy QC,
           │ SQUIDPY           │  UMAP, Leiden, spatial scatter
           └───────────────────┘
                  │
                  ▼
           ┌───────────────────┐
           │ COMPUTE_          │  optional tissue annotation +
           │ CORTICAL_DEPTH    │  Laplace/equal-area depth
           └───────────────────┘
                  │
                  ▼
           ┌───────────────────┐
           │ DISTANCE_FROM_    │  optional registered object-edge
           │ OBJECT            │  annotation + paired pseudobulk DE
           └───────────────────┘
                  │
                  ▼
           ┌───────────────────┐
           │ MAPMYCELLS        │  local reference-based
           │                   │  cell type assignment
           └───────────────────┘
                  │
                  ▼
           ┌───────────────────┐
           │ GASTON            │  optional native-coordinate
           │                   │  domains and raw isodepth
           └───────────────────┘
```

Rows inherit `analysis_mode`, `enable_alignment`, `analysis_segmentation`,
`mecr_enabled`,
object-distance settings, GASTON settings, `start_stage`, `stop_stage`, and `only_stage` from
Nextflow params unless those
columns are set in the samplesheet. For rows with `analysis_mode=paired`, both
platforms traverse `BUILD_SPATIALDATA → SEGMENT → ENRICH →
MASK_IMAGE_QUANTIFICATION → QC` independently and
are rejoined after QC. For rows with MECR enabled, `MECR_REFERENCE` prepares one
panel-restricted marker set from the complete species-matched WHB or WMB
reference, and `MECR` scores each selected segmentation branch. MECR does not
require or block alignment.
When the row's effective `cortical_depth_enabled` value is
`true`, `COMPUTE_CORTICAL_DEPTH` runs as a terminal stage after
`CLUSTERING_SQUIDPY` (consuming the clustering-updated zarr) so per-cell cluster
annotations are available for its depth violin plots; its depth columns are not
consumed by the main comparison branch. When the row's effective
`distance_from_object_enabled` value is `true`, `DISTANCE_FROM_OBJECT_ANNOTATE`
runs after cortical depth (when selected) or after clustering and consumes
`cortical_depth_annotation`. Pair-level pseudobulks are then grouped by
platform for `DISTANCE_FROM_OBJECT_COHORT`. If
mask image quantification is disabled or skipped by a stage range, downstream
stages consume the enriched zarr directly. If the row's effective
`enable_alignment` value is `true`, `ALIGN`, `MATERIALIZE_ALIGNMENT`, and
`ALIGN_QC` run before
`COMPARE` / `VISUALIZE` / `SPATIAL_GENE_ANALYSIS` /
`CLUSTERING_SQUIDPY`; otherwise the paired stages
consume the quantified/enriched zarrs directly. In `analysis_mode=merscope` or
`analysis_mode=xenium`, only the selected platform traverses those stages, and
paired-only `ALIGN`, `MATERIALIZE_ALIGNMENT`, `ALIGN_QC`, and `COMPARE` are
inactive for that row.
The optional [pciSeq stage](stages/pciseq.md) runs immediately after clustering
as `PCISEQ_PREPARE` → `PCISEQ_COMPUTE` → `PCISEQ_FINALIZE`, independently for
each active platform and analysis segmentation. `PCISEQ_REFERENCE` prepares and
shares each distinct atlas/region/cohort reference before those branches run.
The default source is Allen WHB for human and WMB for mouse; SEA-AD and custom
matrices are selectable. Human samples require explicit regions by default.
See [reference preparation](stages/pciseq-references.md). Only computation uses the
dedicated pciSeq runtime. Enabled pairs finish pciSeq before later consumers
of the clustering outputs proceed, including standalone published-input ranges.
`MAPMYCELLS` consumes the AnnData files written by
`CLUSTERING_SQUIDPY` and is opt-in because it requires local reference files.
GASTON independently joins the reusable terminal token for each pair, which is
completed only after every expected platform/segmentation branch reaches that
pair's last active existing stage. The token never waits for unrelated pairs
or the distance cohort summary. GASTON adds any requested segmentation missing
from the normal analysis selection to clustering only; visualization,
spatial-gene analysis, MapMyCells, and other branches do not fan out to it.
Published-output mode bypasses this token and validates the clustered H5AD and
latest SpatialData table directly.

## Channel keys and joins

Per-platform stages key on `"${pair_id}|${platform}"` (e.g. `P0001|MERSCOPE`).
Segmentation-specific analysis branches add the segmentation key. Paired-only
stages join MERSCOPE and XENIUM branches by `pair_id` and segmentation, so a
missing output from one platform prunes only the paired downstream branch that
depends on it. For visualization, spatial gene analysis, clustering, and
MapMyCells, the workflow passes a JSON `samples` list so those stages can
handle either one or two platforms.

## Data flow for one row

For a samplesheet row with `pair_id=EXAMPLE01`:

| Step | Nextflow process | CLI | Input | Output |
|------|------------------|-----|-------|--------|
| 1 | `BUILD_SPATIALDATA` × 2 | `merxen build-spatialdata` | raw export folders (or cached zarr) | `source_spatialdata.zarr` per platform |
| 2n | `CELLPOSE_NUCLEI_SEGMENT` × 2 | `merxen cellpose-nuclei-segment` | `source_spatialdata.zarr`, DAPI only | `cellpose_nuclei_masks_tiled.npy` and stitching stats |
| 2a | `CELLPOSE_SEGMENT` × 2 | `merxen cellpose-segment` | `source_spatialdata.zarr` | `cellpose_masks_tiled.npy`, stitching stats, seeded transcript CSV, affine JSON |
| 2b | `PROSEG_SEGMENT` × 2 | `merxen proseg-segment` | Cellpose artifacts | durable `latest/latest_spatialdata.zarr` |
| 3 | `ENRICH` × 2 | `merxen enrich` | latest zarr + Cellpose mask | same durable `latest/latest_spatialdata.zarr`, now enriched with per-shape counts tables |
| 3r | `REGISTER_IMAGES` × 1 (Xenium, opt-in) | `merxen register-images` | enriched Xenium zarr + OME-TIFFs + Xenium Explorer matrices | same durable zarr, now with one image element per registered image, plus `register_images_out/` QC |
| 4 | `MASK_IMAGE_QUANTIFICATION` × 2 | `merxen mask-image-quantification` | enriched zarr + Cellpose mask | same durable zarr, now with `table_MOSAIK_cellpose_image_quantification` plus sidecars |
| 5 | `QC` × 2 | `merxen qc` | quantified/enriched zarr | `qc_out/` (metrics CSV, plots) |
| 6a | `MECR_REFERENCE` × 1 | `merxen mecr-reference` | complete species-matched whole-brain reference + selected spatial panel | shared MECR marker/statistics tables |
| 6b | `MECR` × 1 | `merxen mecr` | paired or single-platform count tables + shared markers | `mecr_out/` (pair rates, summaries, distribution plot) |
| 6 | `ALIGN` × 1 | `merxen align` | both platforms' latest analysis-ready zarrs | portable transform bundle + incomplete alignment manifest, when enabled |
| 6c | `MATERIALIZE_ALIGNMENT` × 1 | `merxen materialize-alignment` | both durable zarrs + transform bundle | reconciled MERSCOPE vectors, tables, labels, image, caches, and complete manifest |
| 7 | `ALIGN_QC` × 1 | `merxen alignment-qc` | materialized MERSCOPE zarr + fixed Xenium zarr | `alignment_qc_out/`, when enabled |
| 8 | `COMPARE` × 1 | `merxen compare` | updated MERSCOPE zarr if enabled; otherwise analysis-ready zarrs | `compare_out/` (gene comparison CSVs + metrics JSON) |
| 9 | `VISUALIZE` × 1 | `merxen visualize` | updated MERSCOPE zarr if enabled; otherwise analysis-ready zarrs | `visualize_out/` (PNG plots) |
| 10 | `SPATIAL_GENE_ANALYSIS` × 1 | `merxen spatial-gene-analysis` | same paired zarrs plus tissue annotations, after visualization in full runs | `spatial_gene_analysis_out/` (Moran/Geary plus signed-distance, nested pair-null, rankings, and diagnostic plots) |
| 11 | `CLUSTERING_SQUIDPY` × 1 | `merxen clustering-squidpy` | same paired zarrs, after spatial gene analysis in full runs | `clustering_squidpy_out/` plus derived clustered tables in each durable zarr |
| 11b | `REGISTER_CCF` × platform | `merxen register-ccf` | durable zarr with subclass labels + prepared CCF reference | region borders, automatic cortical lines, CCF columns in tables and transcripts, when enabled (mouse) |
| 12 | `COMPUTE_CORTICAL_DEPTH` × platform | `merxen compute-cortical-depth` | durable zarr + boundary GeoJSON annotations, or the lines of `REGISTER_CCF` | tissue/depth columns and sidecars, when enabled |
| 13a | `DISTANCE_FROM_OBJECT_ANNOTATE` × platform | `merxen distance-from-object` | durable zarr + registered object GeoJSON | table metadata, per-cell sidecars, and pair-level near/far pseudobulks, when enabled |
| 13b | `DISTANCE_FROM_OBJECT_COHORT` × platform | `merxen distance-from-object-cohort` | all pair-level platform pseudobulks | paired PyDESeq2 results for each segmentation branch |
| 14 | `MAPMYCELLS` × 1 | `merxen mapmycells` | clustered `.h5ad` files from `clustering_squidpy_out/` | `mapmycells_out/` (query `.h5ad`, CSV/JSON assignments, annotated `.h5ad`) |
| 15 | `MENDER_PREPARE` → `MENDER_COMPUTE` → `MENDER_FINALIZE` → `MENDER_IMPORT` × platform/segmentation | internal isolated entry points | clustered H5AD + clustered SpatialData table + explicit native shape | standalone context/domain artifacts plus `mender_domain` in the clustered table, when enabled |
| 16a | `GASTON_PREPARE` × platform/segmentation | `python -m merxen.gaston_stages prepare` | clustered H5AD raw counts + native shape in latest zarr | checksummed sparse input bundle and native-coordinate QC |
| 16b | `GASTON_GLM_PCA` × platform/segmentation | `python -m merxen.gaston_stages glmpca` | portable count bundle | GLM-PCA features and convergence metadata |
| 16c | `GASTON_TRAIN` × restart | `python -m merxen.gaston_stages train` | GLM-PCA features + native coordinates | independently resumable model, loss history, and seed manifest |
| 16d | `GASTON_POSTPROCESS` × platform/segmentation | `python -m merxen.gaston_stages postprocess` | all restart results | selected model/K, per-cell domains/isodepth, diagnostics, and plots |
| 16e | `GASTON_IMPORT` × platform/segmentation | `python -m merxen.gaston_stages import` | standalone annotations + clustered H5AD/zarr | annotated H5AD and locked clustered-table merge |

In single-platform mode, platform-local steps run once per row, paired-only
alignment and comparison are skipped, and visualization/spatial-gene/clustering
stages consume a one-sample config for the selected platform.

All published artifacts land under
`${params.outdir}/${pair_id}/<stage>/...`. See [Outputs](outputs.md).

## Caching and reuse

Two independent reuse paths and one Nextflow cache:

- **SpatialData reuse.** A samplesheet can point `merscope_spatialdata_path` /
  `xenium_spatialdata_path` at an existing built zarr. `build_spatialdata`
  short-circuits to that artifact unless `--force_spatialdata_build true` is
  passed. Implemented in [src/merxen/io/builders/pipeline.py:14](../src/merxen/io/builders/pipeline.py#L14).
  A cached MERSCOPE zarr records whether MERSCOPE bead removal was applied
  (root attribute `merxen_image_preprocessing`); a cache that disagrees with the
  requested `merscope_bead_removal` or `merscope_bead_removal_fill` setting is
  refused with an error rather than reused, and Cellpose masks computed from
  the other image, and the ProSeg latest zarr built from them, are refused through
  sidecars next to the masks and in the latest zarr root. See
  [bead removal caching](stages/spatialdata-build.md#caching-and-how-to-rebuild).
- **Published-output stage starts.** `--start_stage`, `--stop_stage`, and
  `--only_stage` select a contiguous process range without invoking earlier
  stages. When an upstream stage is skipped, the workflow reads the expected
  artifact from `${outdir}` and errors if it is missing. This is useful when
  `-resume` would pick the wrong Nextflow run lineage. The same fields can be
  set per row in the samplesheet.
- **Interrupted writes.** The build, Cellpose cell, Cellpose nuclei and ProSeg
  steps mark their persistent outputs with a hidden `.<name>.merxen-incomplete`
  file while they write them, and discard outputs that still carry it, so a
  task stopped part-way is recomputed rather than reused. ENRICH has its own
  marker beside the latest store, a replaced store element is rolled back by
  the next writer if its replacement was cut off, and a ProSeg store built from
  older Cellpose outputs or other ProSeg settings is rebuilt. See
  [Resuming a run](running-the-pipeline.md#resuming-a-run).
- **Nextflow work-dir caching.** Resume a run with `nextflow run ... -resume`
  and completed processes will be skipped. `publishDir` modes are set so that
  SpatialData-heavy stages are symlinked rather than copied.
- **Branch-local failures.** Process failures use Nextflow's `ignore` error
  strategy. A failed task emits no outputs, which prevents only dependent
  downstream joins from firing. `workflow.failOnIgnore = true` keeps the final
  run status non-zero when any task was ignored.

## Why Cellpose *and* ProSeg?

Cellpose-SAM runs on DAPI/PolyT/18S images and is authoritative for nuclear
boundaries but ignores transcript density. ProSeg refines those masks using
transcript coordinates, so final cell boundaries reflect where mRNA actually
sits. Cellpose acts as a prior for ProSeg's MCMC sampler. Details in
[Segmentation](stages/segmentation.md).

## Standalone workflows

Two further Nextflow scripts live next to `main.nf` and are **not** stages of it:
`workflows/manual_registration_prepare.nf` and
`workflows/manual_registration_register.nf` (manual landmark registration of an
image pair, with a human labelling step in the napari viewer between them; see
[Manual landmark registration](stages/manual-registration.md)). They sit in
`workflows/` so that they inherit `nextflow.config`, the execution profiles, the
site configs and `workflows/lib/`, and they share the `VIEWER_CACHE` module with
the main pipeline. Their samplesheet is validated and their task configs are
emitted by the Groovy library `workflows/lib/ManualRegistrationSheet.groovy`
(pure functions, so the Groovy tests run it in one Nextflow launch). Their three
processes are `cache false`: the Python commands keep their own provenance and
skip unchanged work in seconds, and the viewer edits the prepared store in place,
which Nextflow's input hashing cannot see.

## How a Nextflow run talks to Python

1. The workflow builds a nested Groovy map for each stage — cellpose params,
   proseg params, memory limits, dataset metadata — then serializes it with
   `JsonOutput.prettyPrint(JsonOutput.toJson(...))`.
2. Each process writes the JSON into a heredoc inside its own work directory.
3. The segmentation subworkflow runs separate Cellpose and ProSeg subcommands;
   Nextflow stages their mask, transcript, and affine handoff files.
4. The CLI loads the JSON, validates it against the matching Pydantic model
   from [src/merxen/config.py](../src/merxen/config.py), and calls the
   stage function.

This means **the Pydantic models in `config.py` are the authoritative contract**
between the workflow and the Python code. Changing a config field requires
updating both the model and the Groovy emitter in
[workflows/main.nf](../workflows/main.nf) (or in
[workflows/lib/ManualRegistrationSheet.groovy](../workflows/lib/ManualRegistrationSheet.groovy)
for the manual-registration workflows).
