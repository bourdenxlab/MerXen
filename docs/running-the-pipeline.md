# Running the pipeline

Once you have a conda environment and a samplesheet (see
[Getting started](getting-started.md) and [Samplesheet format](samplesheet.md)),
the pipeline is driven by a single `nextflow run` invocation. ProSeg is resolved
automatically from configured search paths and installed with Cargo if needed.

## Basic invocation

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --outdir ./results
```

With no `-profile` flag, Nextflow selects its reserved `standard` profile.
MerXen maps `standard` to the `dwight` workstation configuration, so the basic
command automatically receives Dwight's 72-CPU/640-GB local capacity,
concurrency guards, GPU policy/locking, and local software and reference paths.
`-profile dwight` is the explicit equivalent.

The reference paths and the task temporary directory of Dwight are not in the
repository: they come from the private `workflows/conf/dwight.site.config`
(template `dwight.site.config.example`; found at `MERXEN_DWIGHT_SITE_CONFIG`
when set). A `standard`, `dwight` or `local` launch without it stops at start-up
with an error that names the variable, instead of silently rebuilding every
reference bundle or filling the root disk with task temporary files; set
`MERXEN_DWIGHT_SITE_CONFIG=none` to run without host locations on purpose. A
worktree or a code export has no private file: export `MERXEN_ENV_FILE` and
the site-config variables first (`scripts/annotation_dev/run_template.sh` does
this from the `.env`). See [Configuration](configuration.md#site-configs-private-host-locations).

Selecting any explicit profile suppresses the implicit `standard` profile. To
combine Dwight with the Conda profile, use both names:

```bash
nextflow run workflows/main.nf -profile dwight,conda \
    --samplesheet workflows/samplesheet.csv \
    --outdir ./results
```

Required parameter:

| Flag | Description |
|------|-------------|
| `--samplesheet` | Path to your CSV. |

Common optional parameters:

| Flag | Description |
|------|-------------|
| `--outdir` | Where all outputs are published. Defaults to `./results`. |
| `--species` | `human` (default) or `mouse`. The value applies to the whole invocation. |
| `--analysis_mode` | `paired` (default), `merscope`, or `xenium`. Controls which platform columns are required and which stages are active. |
| `--analysis_segmentation` | `all` (default), `both`, `reseg`, `original_seg`, `proseg_mask`/`cellpose`, or `proseg_hybrid`. `all` expands to `reseg,original_seg,proseg_mask,proseg_hybrid`; `both` restricts the run to `reseg,original_seg`. |
| `--force_spatialdata_build` | Force rebuilding the SpatialData zarr even when a cached one exists. Defaults to `false`. |
| `--merscope_bead_removal` | Remove coverslip fiducial beads from MERSCOPE PolyT/DAPI before the max projection, for rows whose `merscope_bead_removal` column is blank. Defaults to `false`. Needs raw TIFFs and `merscope_z_range` from plane `1`; see [bead removal](stages/spatialdata-build.md#merscope-bead-removal-optional). |
| `--merscope_bead_removal_fill` | Residual-footprint fill for samples with bead removal on. On by default (hybrid mode); `--merscope_bead_removal_fill false` switches it off. See [configuration](configuration.md). |
| `--merscope_bead_mask_veto` | Drop the Cellpose cell masks centred on a modelled bead that have no DAPI nucleus, for samples with bead removal on. On by default; `--merscope_bead_mask_veto false` switches it off. See [segmentation](stages/segmentation.md#bead-mask-veto). |
| `--merscope_bead_removal_fill_mode` | `hybrid` (default; strong: removes up to the whole model light, also in tissue, and may dim puncta near beads; runs on the CPU or the GPU) or `flat` (flat background only; CPU only). Ignored with `--merscope_bead_removal_fill false`. See [configuration](configuration.md). |
| `--merscope_bead_removal_device` | Device of the bead-removal correction: `cpu` (default), `cuda` or `auto`. See [configuration](configuration.md). |
| `--force_proseg_rerun` | Force rebuilding ProSeg bases from the current Cellpose/transcript inputs rather than reusing persistent latest zarrs. Defaults to `false`. |
| `--enable_alignment` | Run optional DAPI-only VALIS alignment and alignment QC before comparison. Paired mode only. Defaults to `false`. |
| `--alignment_backend` | Alignment implementation: `valis` (default) or explicit `legacy_spateo`. |
| `--mecr_enabled` | Run species-matched whole-brain mutually exclusive co-expression rate analysis after QC. Defaults to `true` for human and `false` for mouse because the complete WMB download is about 151 GB. |
| `--ccf_registration_enabled` | Match mouse sections to the Allen CCFv3 after clustering. Needs `--ccf_reference_dir`. Defaults to `false`; see [Allen CCF registration](stages/ccf-registration.md). |
| `--cortical_depth_enabled` | Run cortical-depth tissue/depth annotation after clustering. Requires boundary GeoJSON annotations or `--ccf_registration_enabled true`. Defaults to `false`. |
| `--distance_from_object_enabled` | Run registered polygon-edge distance annotation and paired near-vs-far pseudobulk analysis. Defaults to `false`. |
| `--distance_from_object_segmentations` | Object-distance branches; defaults to `proseg,original,cellpose`. The former names remain accepted aliases. |
| `--mender_enabled` | Run independent CPU-only MENDER spatial-domain analysis. Defaults to `false`. |
| `--pciseq_enabled` | Run pciSeq cell typing immediately after clustering. Defaults to `false`; prepares a species-matched Allen reference. Human requires `--pciseq_region_labels`; mouse defaults to whole brain. See [pciSeq](stages/pciseq.md) and [references](stages/pciseq-references.md). |
| `--mender_segmentations` | MENDER segmentation subset or `all`; defaults to `proseg_hybrid`. |
| `--gaston_enabled` | Run terminal GASTON spatial-domain analysis. Defaults to `false`. |
| `--gaston_segmentations` | Independent GASTON branches; defaults to `proseg_hybrid`, accepts comma-separated subsets or `all`. |
| `--start_stage` / `--stop_stage` | Run a contiguous stage range. Defaults to the full pipeline. |
| `--only_stage` | Convenience alias for setting `start_stage` and `stop_stage` to the same stage. |

The samplesheet may also include `analysis_mode`, `enable_alignment`,
`analysis_segmentation`, `cortical_depth_enabled`,
`mecr_enabled`,
`distance_from_object_enabled`, `distance_from_object_segmentations`,
`mender_enabled`, `mender_segmentations`,
`gaston_enabled`, `gaston_segmentations`, and the other `gaston_*` controls,
`start_stage`, `stop_stage`, and `only_stage` columns.
Non-empty row values override these command-line settings for that row only;
blank cells inherit the command-line/config value. Every other parameter has a
default in
[workflows/nextflow.config](../workflows/nextflow.config). See
[Configuration](configuration.md) for the full list.

To use alignment for all paired rows by default, pass `--enable_alignment true`.
To choose per row, add an `enable_alignment` column to the samplesheet and set
paired rows to `true` or `false`; blank cells inherit `--enable_alignment`.
Nextflow runs `ALIGN` in `envs/environment.alignment.yml`. The default backend
validates the locked VALIS 1.2 image-registration stack and installs the exact
VALIS package without re-resolving its older NumPy metadata when necessary.
The former expression-based implementation remains available with
`--alignment_backend legacy_spateo`, which activates its pinned Spateo/Dynamo
bootstrap. Other stages continue to use the regular `envs/environment.yml`.
GPU-heavy `CELLPOSE_SEGMENT` and `ALIGN` default to one task at a time. CPU-only
`PROSEG_SEGMENT` runs independently on a normal CPU node after each Cellpose
task. RAPIDS-backed `CLUSTERING_SQUIDPY` allows up to four queued local tasks,
but GPU execution is serialized by the shared workstation GPU lock when it is
enabled. `GASTON_TRAIN` uses the same host-wide lock on Dwight, scatters one
task per restart, and has `maxForks=1`; GLM-PCA and postprocessing are CPU-only.

MENDER defaults to `hierarchical_cluster`, native centroids, a 20 µm radius,
five scales, central-cell exclusion, and fixed Leiden resolution 0.8. Enabling
it extends the historical clustering stop to `mender` when no later explicit
stop is selected; this automatic extension does not implicitly enable
MapMyCells. Reuse published clustering with `--only_stage mender`; see
[MENDER spatial domains](stages/mender.md).

Before any task inputs are emitted, the workflow runs stage-aware preflight
checks for reference files required by the selected stage range. For example,
`mecr` checks explicitly configured raw H5AD and metadata paths; missing WMB
inputs are allowed through preflight when automatic reference download is
enabled and are validated against Allen's manifest during download.
`clustering_squidpy` with hierarchical mode likewise checks explicit broad
marker and taxonomy paths or provisions compact WMB assets, while `mapmycells`
checks explicitly configured marker/stat/gene-mapper files. Automatically
downloaded assets are validated during cached download instead.
When `compute_cortical_depth` is selected, preflight checks pial/tissue-edge
annotation GeoJSONs or a combined role-labelled annotation GeoJSON for every
active platform, unless the row takes its lines from the atlas registration.
Gray/white boundaries are optional for pial-only mask/QC pieces.
When `distance_from_object` is selected, preflight checks the registered object
GeoJSON for every active platform. The stage itself verifies that every chosen
table already has `cortical_depth_annotation`.
For `--only_stage gaston`, preflight instead requires the exact previously
published clustered H5AD and latest zarr clustered table for every selected
platform/segmentation. It never silently reruns clustering.
Missing references stop the run immediately with the selected stages and paths
that need attention.

## Mouse datasets

Run a mouse dataset by setting the invocation-wide species:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --species mouse \
    --outdir ./results
```

All ingest, segmentation, enrichment, image quantification, QC, alignment,
comparison, visualization, and spatial analysis operations remain unchanged.
Atlas-guided hierarchical clustering defaults on and automatically downloads
the compact WMB marker, taxonomy, membership, and gene metadata into the
configured reference cache. MECR remains opt-in for mouse because it downloads
and streams the complete WMB 10Xv2, 10Xv3, and 10X Multiome raw reference
(about 151 GB). If MapMyCells is selected, mouse mode defaults to a WMB
whole-brain reference with `query_species=mouse`. One invocation must contain
only one species.

For a mouse run that enables MECR but temporarily skips all spatial-gene
analysis while annotation GeoJSON files are unavailable:

```bash
nextflow run workflows/main.nf \
    -profile dwight,conda \
    --samplesheet workflows/samplesheet.csv \
    --species mouse \
    --mecr_enabled true \
    --spatial_gene_analysis_enabled false \
    --outdir ./results
```

## Analysis mode

`--analysis_mode paired` is the default fallback and expects both MERSCOPE and
Xenium inputs for rows that do not override `analysis_mode`. It enables the
paired-only stages for those paired rows:
`align`, `align_qc`, and `compare`.

`align` and `align_qc` are active only for paired rows whose effective
`enable_alignment` value is `true`.

Use single-platform mode when a row has only one dataset:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/xenium_only.csv \
    --analysis_mode xenium \
    --outdir ./results
```

In `analysis_mode=merscope` or `analysis_mode=xenium`, either from the command
line or a row-level samplesheet value, the workflow runs
`build_spatialdata → segment_nuclei → segment → enrich → mask_image_quantification → qc → mecr →
visualize → spatial_gene_analysis → clustering_squidpy` for the selected
platform. If `cortical_depth_enabled=true`, `compute_cortical_depth` runs after
`clustering_squidpy` so the per-cell cluster annotations are available for its
depth violin plots. If object distance is also enabled, it then consumes the
tissue annotation written by cortical depth. Object distance can instead run
alone against a zarr annotated by an earlier invocation.
Visualization writes single-dataset alternatives for
paired plots, including gene-abundance, one-platform transcript overview, and
one-platform sanity crop outputs. `mapmycells` remains available after
clustering. When enabled, `gaston` is the last active stage and can request
additional clustering-only segmentations through its independent selector.
Alignment and comparison are rejected for single-platform rows
because they require both datasets.

## Analysis segmentation

By default, stages from QC onward run twice per active sample: once on
`reseg` layers (`table_MOSAIK_proseg` / `MOSAIK_proseg`) and once on
`original_seg` layers (`table_original` plus the platform's original cell
boundaries). Restrict the branch set when you only need one result family:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --analysis_segmentation original_seg \
    --outdir ./results
```

The upstream build, segmentation, and enrichment stages remain shared for each
row. The enriched SpatialData zarr contains both segmentation families;
downstream processes receive explicit table and shape keys for the selected
branch. A row-level `analysis_segmentation` value can restrict branches for one
sample while other rows continue to use the global default.

The segmentation stage generates `proseg_hybrid` by default, and downstream
analysis now selects all four branches by default. The backwards-compatible
`both` selection remains `reseg,original_seg`. Select `proseg_mask`
(`cellpose` is an alias) or `proseg_hybrid` alone, or provide a comma-separated
combination such as `reseg,proseg_mask,proseg_hybrid`.

## Resuming a run

Nextflow caches every successful process by hash. To pick up after a failure
or mid-pipeline interruption, add `-resume`:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --outdir ./results \
    --enable_alignment true \
    -resume
```

Completed stages are skipped; only the failed stage and its downstreams re-run.

Some stages write outside the task's work directory: `BUILD_SPATIALDATA` into a
samplesheet `*_spatialdata_path`, the Cellpose steps into
`<outdir>/<pair_id>/<platform>/segmentation/`, and ProSeg into
`latest/latest_spatialdata.zarr`. A task that is stopped (for example by
cancelling the run) or fails part-way leaves those outputs incomplete. Each of
these steps writes a hidden `.<name>.merxen-incomplete` marker before it starts
changing its outputs and removes it after its last write. The resumed task finds
the marker, deletes the incomplete outputs (logging that it does) and runs the
step again. An interrupted ProSeg store goes back to ProSeg, because its points
may already have been rewritten. A run that starts at a later stage
(`--start_stage`) refuses a published output that still has a marker, and names
it. Outputs left incomplete by a MerXen version without markers are not
recognised: delete them by hand before resuming.

ProSeg deletes and rebuilds `latest_spatialdata.zarr` under the store's write
lock, the one ENRICH and the later stages hold while they write into it, so it
never deletes the store under one of them. Its store records the transcript
CSV, the Cellpose mask and probabilities (their size and modification time)
and the ProSeg settings that change the cells. A resumed ProSeg task whose
Cellpose step was re-run since, or whose settings changed, rebuilds the store
instead of reusing it; `merxen segment` does not take its complete-output
shortcut then. Stores built before this record existed are reused as before.

ENRICH writes into the latest store in place and has its own marker,
`.latest_spatialdata.zarr.enrich.merxen-incomplete` beside the store. While it
is there the next ENRICH rebuilds the enrichment rather than skip a store
whose elements all exist, so a run stopped after its last element but before
its record, branch registry and alignment invalidation were written is
completed. An element that a stage replaces (enrichment, image
quantification, registration quality, clustering and the other write-backs)
is moved aside as `<type>/.<element>.merxen-backup-*`, named in a
`.<element>.merxen-replacing.json` journal, while the new one is written. A
writer stopped in between leaves both, and the next stage that takes the
store's lock (or writes that element) puts the previous version back; the
stage that was replacing it then sees the old element and writes again. A
backup without a journal, left by an earlier MerXen version, is not touched.
`register_ccf` replaces several elements at once and keeps their previous
versions in `.latest_spatialdata.zarr.merxen-swap` beside the store. After a
stop in between, the next stage that takes the store's lock puts them back. Do
not delete that folder by hand: until then it holds the only copy.
The ATERA ProSeg stitch and the ATERA Cellpose layer remove their recorded
fingerprint before their first write and write it after their last, so a
stitch or layer build stopped part-way is never taken for a complete one.

A task's hash covers its inputs, script text and environment definition, not
the MerXen Python source. The Conda env installs MerXen in editable mode, so a
change under `src/merxen/` leaves every hash unchanged. After a code fix,
`-resume` reuses the cached tasks and their old outputs. Re-run the affected
stages without `-resume`, and limit the run with the stage selectors described
in [Running a subset of stages](#running-a-subset-of-stages).

Under the `conda` profile each task's hash includes its conda env, so a change
to an env file (for example the `requirements.lock` checksum in
`envs/environment.yml` after a lockfile update) re-runs every task that uses
that env, and everything downstream, even with `-resume`. See
[Dependency management](development.md#dependency-management).

## Failure behavior

Task failures use Nextflow's `ignore` error strategy with
`workflow.failOnIgnore = true`. This means a failed task does not terminate the
whole run immediately. Instead, that task emits no outputs, so only channel
branches that depend on those missing outputs stop:

- A failed per-platform stage prevents later stages for that same
  `pair_id`/platform branch.
- A failed paired dependency prevents paired comparison and later paired
  downstream stages for that `pair_id`/segmentation branch.
- Other rows, platforms, or segmentation branches that do not depend on the
  failed task continue running.

The final Nextflow exit status is still non-zero if any task failure was
ignored, so batch schedulers and shell scripts can detect that the run was not
fully clean.

## Forcing a full rebuild

- `--force_spatialdata_build true` — ignore cached SpatialData zarrs and
  rebuild from raw exports. Requires raw-dir columns for the active
  platform(s) to be set in the samplesheet.
  If a cached MERSCOPE zarr disagrees with the requested
  `merscope_bead_removal` or `merscope_bead_removal_fill` setting, the build
  stops with an error instead of reusing it; rebuild with this flag (and
  `merscope_dir`) to change the setting. The rebuild deletes the old zarr first,
  so a failed bead build (for example, no beads found) leaves no cache. Cellpose
  masks computed from the other image, and the ProSeg latest zarr built from
  them, are also refused: move `segmentation/` and `latest/` aside, or use a new
  `--outdir` (Nextflow has no per-step force flag), and add
  `--force_proseg_rerun true` to rebuild the ProSeg base. See
  [bead removal caching](stages/spatialdata-build.md#caching-and-how-to-rebuild).
- `--force_proseg_rerun true` — ignore persistent ProSeg latest zarrs and
  rebuild them from the current Cellpose masks and transcript exports. With
  `-resume`, completed upstream Nextflow tasks can remain cached. It does not
  rewrite the persisted `transcripts_for_proseg.csv`; to rebuild that CSV
  (for example to apply the current control-feature filter), follow
  [Applying the new filter to an existing dataset](stages/segmentation.md#applying-the-new-filter-to-an-existing-dataset).
- `nextflow run ...` without `-resume` — blow away Nextflow's cache and
  re-run every Nextflow process. Stage-level persistent artifacts may still be
  reused unless the corresponding force flag is set. The `work/` directory
  will grow; clean it with `rm -rf work/` when you're done.

## Overriding parameters on the command line

Any `nextflow.config` parameter can be overridden with `--<name> <value>`:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --cellpose_gpu false \
    --cellpose_diameter 30.0 \
    --max_ram_gb 256
```

See [Configuration → Nextflow parameters](configuration.md#nextflow-parameters)
for the complete list.

By default, local GPU-heavy stages share a workstation GPU lock. This prevents
Cellpose segmentation, GPU alignment, and GPU Squidpy clustering from starting
at the same time on GPU 0 and failing with CUDA out-of-memory. Disable it only
when a scheduler or multi-GPU setup is already isolating GPU work.

## Monitoring a run

Three reports are written to `${outdir}/nextflow/` automatically
(see [workflows/nextflow.config](../workflows/nextflow.config)):

| File | What it shows |
|------|---------------|
| `report.html` | HTML summary of each process's status, CPU, memory, and duration. |
| `timeline.html` | Gantt chart of process execution. |
| `trace.tsv` | Tab-separated per-process metrics incl. peak RSS, realtime, workdir. |

The launch log's first line names the MerXen release (`MerXen 1.2.0 (checkout
v1.2.0)`), and every launch appends it to
`${outdir}/nextflow/merxen_versions.jsonl` ([versioning](versioning.md)).

Nextflow also writes live logs to `.nextflow.log` and a rolling history in
`.nextflow.log.1`, `.nextflow.log.2`, ...; tail the most recent to debug
failures.

## Running a subset of stages

Use `--start_stage`, `--stop_stage`, or `--only_stage` when you want to run a
piece of the pipeline without relying on Nextflow's `-resume` cache lineage.
Skipped upstream stages are not invoked. Instead, the workflow checks for their
published outputs under `--outdir` and fails early if an expected file is
missing.

The same fields can be set per row in the samplesheet. A row-level `only_stage`
overrides that row's start/stop values. If a row sets either `start_stage` or
`stop_stage`, the global `--only_stage` fallback is ignored for that row.
For an already-aligned paired row, keep `enable_alignment=true` and start at
`compare`; the workflow will read the published alignment outputs instead of
rerunning `ALIGN` or `ALIGN_QC`.

Accepted stages are:

`build_spatialdata`, `segment_nuclei`, `segment`, `enrich`, `register_images`,
`mask_image_quantification`, `qc`, `mecr`, `align`, `align_qc`, `compare`,
`visualize`, `spatial_gene_analysis`, `clustering_squidpy`,
`register_ccf`, `compute_cortical_depth`, and `mapmycells`.
`register_images` is only active for Xenium rows that set
`xenium_registered_images_csv`; see [Image registration](stages/register-images.md).
`mecr` is only active for rows whose effective `mecr_enabled` value is `true`.
`spatial_gene_analysis` is only active for rows whose effective
`spatial_gene_analysis_enabled` value is `true`; disabled rows continue from
visualization directly to clustering. Its annotation-dependent transcript
component can be disabled separately per row with
`spatial_gene_analysis_transcript_analysis_enabled=false`.
`register_ccf` is only active for mouse rows whose effective
`ccf_registration_enabled` value is `true`.
`compute_cortical_depth` is only active
for rows whose effective `cortical_depth_enabled` value is `true`. Alignment
stages are only active for rows whose effective `enable_alignment` value is
`true`, and `align`, `align_qc`, and `compare` are active only in paired rows.

Run one stage:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --outdir ./results \
    --enable_alignment false \
    --only_stage visualize
```

Run only the independently reusable DAPI nuclei segmentation:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --outdir ./results \
    --only_stage segment_nuclei
```

If `segment` is selected without `segment_nuclei` in the same range, it reads
the previously published nuclei mask and stitching statistics.

Run from a stage through the end:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --outdir ./results \
    --enable_alignment false \
    --start_stage qc
```

Run a bounded range:

```bash
nextflow run workflows/main.nf \
    --samplesheet workflows/samplesheet.csv \
    --outdir ./results \
    --enable_alignment false \
    --start_stage qc \
    --stop_stage compare
```

Starting at `segment` runs the ProSeg resolver first; starting later does not
need ProSeg because it reads published segmentation outputs.
Starting at `mecr`, `compare`, `visualize`, `spatial_gene_analysis`, or
`clustering_squidpy` with effective `enable_alignment=false` reads
`${outdir}/${pair_id}/{merscope,xenium}/latest/latest_spatialdata.zarr`.
An explicit `merscope_spatialdata_path` or `xenium_spatialdata_path` in the
samplesheet overrides that published path when upstream enrichment is skipped.
This supports downstream-only cross-pair runs, such as aligning an IF MERSCOPE
section against the Xenium latest zarr from another pair ID; each explicit path
must already be the fully enriched durable latest zarr required by the selected
stage.
In single-platform mode, starting at `mecr`, `visualize`, `spatial_gene_analysis`, or
`clustering_squidpy` reads only
`${outdir}/${pair_id}/<selected-platform>/latest/latest_spatialdata.zarr`.
With effective `enable_alignment=true`, `ALIGN` computes and embeds the
transform, then uncached `MATERIALIZE_ALIGNMENT` reconciles
`${outdir}/${pair_id}/merscope/latest/latest_spatialdata.zarr` in place with
the versioned manifest, aligned vectors/tables, fixed-grid masks/caches, and
the full warped image. Later stages read that updated MERSCOPE zarr and keep using
`${outdir}/${pair_id}/xenium/latest/latest_spatialdata.zarr` as the fixed
reference.

`mapmycells` is downstream of `clustering_squidpy`. For human runs it defaults
to both the Allen WHB whole-brain reference and a configurable WHB region
reference (`mapmycells_reference_mode=both`). Mouse runs default to the WMB
whole-brain reference; region mode is explicit because mouse ROI acronyms must
be supplied. Missing published whole-brain assets are
downloaded into `mapmycells_region_cache_dir`. Run through it with
`--stop_stage mapmycells`, or rerun only that stage with `--only_stage
mapmycells` after clustering outputs already exist. Region runs require
`--mapmycells_region_labels`.

Set `--mapmycells_reference_atlas wmb --mapmycells_query_species human` for
human-to-Yao-2023-WMB mapping. The workflow downloads Allen's WMB stats,
markers, and ortholog database automatically. A WMB region run additionally
uses mouse ROI acronyms such as `MOp`; it downloads only the raw WMB expression
shards represented by cells in the selected ROI. See [MapMyCells](stages/mapmycells.md#whole-mouse-brain-compatibility)
for examples and storage requirements.

If the mapper outputs already exist and only the final annotated H5AD/plots need
to be regenerated, add `--mapmycells_plots_only true` to `--only_stage
mapmycells`. The process copies the previously published
`${outdir}/<pair_id>/<analysis_segmentation>/mapmycells/mapmycells_out/` directory into the work
directory, skips MapMyCells execution, and rewrites the plots from the existing
CSV/extended JSON outputs.

## Standalone workflows: manual landmark registration

Two scripts next to `main.nf` register an image pair by hand-placed landmarks
(for example a Zeiss CZI slide scan against a Xenium DAPI image). They are not
stages of `main.nf`: they read their own samplesheet and run in two steps with a
human step (the napari viewer) between them.

```bash
nextflow run workflows/manual_registration_prepare.nf -profile dwight,conda \
    --samplesheet workflows/samplesheet.manual_registration.csv \
    --outdir "$MERXEN_RESULTS_ROOT/manual_registration"
# place the landmarks in the viewer (Dataset loader > Manual Registration), then:
nextflow run workflows/manual_registration_register.nf -profile dwight,conda \
    --samplesheet workflows/samplesheet.manual_registration.csv \
    --outdir "$MERXEN_RESULTS_ROOT/manual_registration"
```

Use an `--outdir` that is separate from the main pipeline's (the report, timeline
and trace files under `<outdir>/nextflow/` are overwritten per launch); the
workflows refuse the main pipeline's default `./results`. Every
sheet and store problem is reported in one `Preflight checks failed:` block
before any task starts. See [Manual landmark registration](stages/manual-registration.md)
for the samplesheet, the params, the CZI runtime and the outputs.

## Pre-building annotation references

`--annotation_prepare_only true --annotation_panel_genes_path <genes>` builds
the reference bundles of a declared panel into `annotation_reference_store`
and runs no other stage; see
[Reference-based annotation](stages/annotation.md#pre-building-references---annotation_prepare_only).
On 8 CPUs a bundle takes about a minute (WHB or SEA-AD on the 296-gene human
panel) to 40 minutes (WMB on a 500-gene mouse panel) and up to 2 GB of store
space; later runs reuse it.

## Running on a cluster

The default [Dwight profile](../workflows/conf/dwight.config) uses the local
executor with 72 CPUs and 640 GB of schedulable memory. Portable task requests
remain in [nextflow.config](../workflows/nextflow.config). To target an HPC
scheduler, add a host profile or an external config — see the
[Nextflow executor docs](https://www.nextflow.io/docs/latest/executor.html).
An HPC profile must provide its own executor, host capacity/concurrency,
software and reference paths, worker counts, and GPU policy. The per-process
CPU and memory requests carry over to most schedulers unchanged.

Use the existing Conda environment for a local workstation run:

```bash
nextflow run workflows/main.nf -profile dwight,conda \
    --samplesheet workflows/samplesheet.csv --outdir ./results
```

The existing Slurm/Apptainer profiles describe the current scheduler and
container mechanics, but they deliberately do not inherit Dwight. The image
and the host directories the `apptainer` profile mounts come from the private
`workflows/conf/site.config` (template `site.config.example`; found at
`MERXEN_SITE_CONFIG` when set); an `apptainer` launch without a site config
stops at start-up (`MERXEN_SITE_CONFIG=none` runs without a container on
purpose). Supply the remaining site-specific host/reference settings before
using:

```bash
nextflow run workflows/main.nf -profile apptainer,gpu,azure_slurm_hpc \
    --samplesheet workflows/samplesheet.csv --outdir ./results
```

Both segmentation processes use the existing `envs/environment.yml` or main
MerXen image. The `gpu` profile adds Apptainer `--nv` only to GPU processes
(`BUILD_SPATIALDATA` only when `merscope_bead_removal_device` is not `cpu` and the
fill is off, for the optional bead-removal GPU backend, with its other container
options unchanged; it then also requests the `gpu` queue and one GPU when the
device is `cuda`).
`CELLPOSE_SEGMENT` requests the `gpu` queue and one GPU, while
`PROSEG_SEGMENT` requests the `htc` queue without GPU flags. Override those
site-specific queue names and provide the missing system settings in an HPC
profile if your scheduler uses different partitions.
