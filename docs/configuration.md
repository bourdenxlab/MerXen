# Configuration

MerXen configuration lives in four places:

1. **Shell environment** — a `.env` file for Python-side defaults and for
   every location that scripts, tests and notebooks read
   ([Local configuration](local-configuration.md)).
2. **Portable Nextflow parameters** — scientific and algorithmic defaults in
   [workflows/nextflow.config](../workflows/nextflow.config), overridable per
   run with `--<name>`.
3. **Execution profiles** — host capacity, local software paths, hardware
   choices, concurrency, and GPU locking. The default Dwight settings live in
   [workflows/conf/dwight.config](../workflows/conf/dwight.config). The data
   locations of a host (reference sources, caches and stores, the Cellpose
   model store, the task temporary directory, container images and bind
   mounts) are in no tracked file: two private, gitignored site configs hold
   them ([Site configs](#site-configs-private-host-locations)).
4. **Pydantic models** — [src/merxen/config.py](../src/merxen/config.py) — the
   authoritative schema every CLI command validates its JSON config against.

## Environment variables

Copy the template and fill in values:

```bash
cp .env.example .env
```

Variables, from [.env.example](../.env.example):

| Variable | Default | Used by |
|----------|---------|---------|
| `MERXEN_OUTPUT_ROOT` | `./results` | `PipelineConfig.output_root`. Not consumed directly by the pipeline today — Nextflow's `--outdir` is authoritative — but available to Python code that imports `PipelineConfig()`. |
| `MERXEN_PROSEG_INSTALL_PATH` | `/usr/bin/proseg` | Optional Python-side default for `PipelineConfig.proseg_install_path`. Nextflow uses `proseg_install_path` from `workflows/nextflow.config`. |
| `MERXEN_MAX_RAM_GB` | `600.0` | `PipelineConfig.max_ram_gb`. Mirrored into the Nextflow `max_ram_gb` param. |

The `MERXEN_` prefix is wired up via `model_config = {"env_prefix": "MERXEN_"}`
in [config.py:202](../src/merxen/config.py#L202).

`.env.example` also lists the location variables of this host (storage roots,
reference stores and caches, the results root, the evidence archive, ...), all
commented out. Code reads them through `merxen.local_config`; a variable that is
not set is an error that names it, never a built-in default. Docs write them as
`$MERXEN_...`.

## Nextflow parameters

Portable defaults live in
[workflows/nextflow.config](../workflows/nextflow.config). Dwight-specific
defaults are included automatically through Nextflow's reserved `standard`
profile. Override either kind with `--<name>` on the command line.

### Site configs (private host locations)

No tracked file holds a host path. The locations of a host live in two
gitignored Nextflow files that the tracked configs include; each has a tracked
template with placeholders (copy it without the `.example` suffix and fill in
the values):

| File | Template | Included by | Sets |
|------|----------|-------------|------|
| `workflows/conf/site.config` | `site.config.example` | `nextflow.config`, so every profile | `apptainer_container`, `apptainer_bind_paths`, `clustering_squidpy_gpu_container`, `mender_container`, `manual_registration_czi_python` |
| `workflows/conf/dwight.site.config` | `dwight.site.config.example` | `conf/dwight.config`, so the `standard`, `dwight` and `local` profiles | the legacy MapMyCells / WHB sources and caches, `annotation_gene_id_fallback_csv`, the annotation reference stores and sources, `cellpose_model_store`, `cellpose_protected_output_roots`, `task_tmp_dir`, and the task environment (`TMPDIR`, `MERXEN_ALIAS_FILE`) |

Each file is found at the path in `MERXEN_SITE_CONFIG` /
`MERXEN_DWIGHT_SITE_CONFIG`, else beside its template in `workflows/conf/`. An
unset or empty variable means "look beside the template"; `none` (or
`/dev/null`) means "no file, on purpose"; a variable naming a file that does not
exist makes Nextflow stop with "Unable to parse config file" (the cause is in
`.nextflow.log`; `scripts/annotation_dev/launch_guard.sh` and `run_template.sh`
name the variable). A git worktree and a code export contain neither file, so
set the variables there; the private `.env` names both
([Local configuration](local-configuration.md)). A site config may only set
params that a tracked config declares, and the two files share no param (a test
checks both). In the tables below, a Dwight value written `$MERXEN_...` is the
value of that `.env` variable, which `dwight.site.config` also holds.

Without a site config several params stay `null`, and a `null` here does not
always fail by itself: the reference caches fall back to `<outdir>`,
`annotation_reference_store` falls back to `<outdir>/annotation_references`
(every reference bundle is rebuilt, about 40 minutes and 48-57 GB each, instead
of reusing the store), the reference downloads default to on, task temporary
files land on the small root disk, and the `apptainer` profile runs its tasks
without a container. `main.nf` therefore stops a launch with an error in two
cases, unless the variable is set to `none` or `/dev/null` on purpose:

- a `standard`, `dwight` or `local` launch with no `task_tmp_dir` (no Dwight
  site config): "no Dwight site config ... set `MERXEN_DWIGHT_SITE_CONFIG`,
  install `workflows/conf/dwight.site.config`, or
  `MERXEN_DWIGHT_SITE_CONFIG=none` to run without host locations";
- an `apptainer` launch with no `apptainer_container` (no site config): the same
  message for `MERXEN_SITE_CONFIG` and `workflows/conf/site.config`.

### Required

| Param | Description |
|-------|-------------|
| `samplesheet` | Path to the samplesheet CSV. |

### Stage-specific

| Param | Default | Description |
|-------|---------|-------------|
| `proseg_search_paths` | Dwight: `/usr/bin/proseg`, `/usr/local/bin/proseg` | Ordered paths checked by `ENSURE_PROSEG` before segmentation. Entries may be executable paths or directories containing `proseg`; `command -v proseg` is checked after this list. |
| `proseg_install_path` | Dwight: `/usr/local/bin/proseg` | Destination used when ProSeg is missing and automatic install is enabled. If the directory is not writable, the bootstrap step requests `sudo`. |
| `proseg_auto_install` | `true` | Install ProSeg automatically with Cargo when no configured search path contains an executable binary. |
| `proseg_cargo_package` | `proseg` | Cargo package name installed by the bootstrap step. |
| `proseg_version` | `3.2.0` | Required ProSeg version; other discovered binaries are ignored. |
| `proseg_git_url` | `https://github.com/dcjones/proseg.git` | Source repository used for the pinned Cargo build. |
| `proseg_git_rev` | `e7df1eace923ce4c6ec70b2c597c5d126aa3db88` | Source revision whose package version is 3.2.0. |

### General

| Param | Default | Description |
|-------|---------|-------------|
| `outdir` | `./results` | Output root. |
| `species` | `human` | Dataset species for the whole invocation: `human` or `mouse`. Controls reference-backed defaults; mixed-species samplesheets are not supported. |
| `analysis_mode` | `paired` | Fallback row mode: `paired`, `merscope`, `xenium` or `atera` (alias `a`; the native segmentation route, see [ATERA rows](#atera-rows)). A non-empty samplesheet `analysis_mode` value overrides this per row. |
| `enable_alignment` | `false` | Fallback row alignment switch. A non-empty samplesheet `enable_alignment` value overrides this per row; alignment only applies to paired rows. |
| `segmentation_source` | `null` | Where the cells of a row come from: `native` (the vendor segmentation; aliases `vendor`, `instrument`), `native_proseg` (the vendor segmentation plus ProSeg cells refined from the vendor masks, ATERA only; aliases `vendor_proseg`, `instrument_proseg`), `cellpose_only` (alias `cellpose`) or `cellpose_proseg` (alias `proseg`). `null` uses the platform default: `native` for ATERA, `cellpose_proseg` for XENIUM and MERSCOPE. ATERA accepts `native`, `native_proseg` and `cellpose_proseg` (AT-7: Cellpose on DAPI + 18S, then tiled ProSeg), XENIUM and MERSCOPE `cellpose_proseg`; any other is refused before a task starts. A non-empty samplesheet `segmentation_source` overrides this per row. |
| `native_latest_link_mode` | `hardlink` | How `NATIVE_LATEST` brings image, label and transcript payload files into the latest store of a native row: `hardlink` (shared with the source store and made read-only) or `copy` (when the latest store is on another filesystem). |
| `analysis_segmentation` | `all` | Fallback downstream analysis branches after enrichment. Valid values: `all`, `both`, `reseg`, `original_seg`, `proseg_mask`/`cellpose`, `proseg_hybrid`; comma-separated combinations are accepted. `all` includes all four branches, while `both` restricts analysis to `reseg,original_seg`. A non-empty samplesheet value overrides this per row. |
| `register_images_refine_affine` | `true` | Refine each Xenium Explorer matrix with a robust DAPI-to-DAPI affine fit before resampling registered images. The stage itself is enabled per row by `xenium_registered_images_csv`; see [stages/register-images.md](stages/register-images.md). |
| `register_post_xenium_if_nonrigid` | `false` | Fallback switch for guarded post-Xenium IF DAPI TV-L1 refinement after the affine fit. A samplesheet value overrides this per row. |
| `mask_image_quantification_enabled` | `true` | Insert the Cellpose-mask image quantification stage between enrichment and QC. A non-empty samplesheet `mask_image_quantification_enabled` value overrides this per row. |
| `mecr_enabled` | species-dependent | Insert species-matched whole-brain mutually exclusive co-expression rate analysis after QC. Defaults to `true` for human and `false` for mouse; mouse may opt in to the complete WMB reference. |
| `spatial_gene_analysis_enabled` | `true` | Insert spatial gene analysis between visualization and clustering. A non-empty samplesheet value overrides this per row; disabled rows proceed directly from visualization to clustering. |
| `spatial_gene_analysis_transcript_analysis_enabled` | `true` | Run the transcript-pattern component inside spatial gene analysis. XENIUM and MERSCOPE rows need tissue GeoJSON files for it; ATERA rows (label-raster engine) derive the tissue from the transcript density when they have none. A non-empty samplesheet value overrides this per row; `false` retains cell-level autocorrelation only. |
| `cortical_depth_enabled` | `false` | Insert the cortical-depth stage after clustering. Requires per-sample pial/tissue-edge annotations, or `ccf_registration_enabled` on mouse rows ([automatic lines](stages/ccf-registration.md#automatic-cortical-depth)), with optional gray/white boundaries for depth pieces. A non-empty samplesheet `cortical_depth_enabled` value overrides this per row. |
| `distance_from_object_enabled` | `false` | Insert registered polygon-edge distance analysis after cortical depth/clustering. A non-empty samplesheet value overrides this per row. |
| `distance_from_object_segmentations` | `proseg, original, cellpose` | Cell-table branches for object distance. Legacy `reseg`, `original_seg`, and `proseg_mask` values remain accepted aliases. A samplesheet value may override this per row. |
| `mender_enabled` | `false` | Enable independent per-platform/per-segmentation MENDER spatial-domain analysis. A non-empty samplesheet value may override this per row. |
| `pciseq_enabled` | `false` | Run optional pciSeq cell typing immediately after clustering; supports a per-row override. Prepares a species-matched Allen reference by default; human requires `pciseq_region_labels`. See [pciSeq settings](stages/pciseq.md#parameters) and [reference settings](stages/pciseq-references.md#parameters). |
| `mender_segmentations` | `proseg_hybrid` | MENDER branches: any comma-separated subset of `reseg`, `original_seg`, `proseg_mask`, and `proseg_hybrid`, or `all`. A non-empty samplesheet value may override this per row. |
| `gaston_enabled` | `false` | Run GASTON as an opt-in terminal stage. A non-empty samplesheet value overrides this per row. |
| `gaston_segmentations` | `proseg_hybrid` | Independent GASTON branch selector: any segmentation, a comma-separated subset, or `all`. This does not change `analysis_segmentation`. |
| `force_spatialdata_build` | `false` | Rebuild SpatialData zarrs even if cached. |
| `merscope_bead_removal` | `false` | Subtract coverslip fiducial beads from the MERSCOPE PolyT and DAPI planes before the max projection. Fallback for the samplesheet column `merscope_bead_removal`; a non-empty row value overrides it. Only for raw-TIFF MERSCOPE rows on beaded coverslips, with `merscope_z_range` starting at plane `1` or later; the build fails when it finds no beads. Corrected and uncorrected samples must not be pooled for PolyT/DAPI intensity features. See [stages/spatialdata-build.md](stages/spatialdata-build.md#merscope-bead-removal-optional). |
| `merscope_bead_removal_fill` | `true` | Also fill the residual of bead light after the subtraction (bounded, one-sided: never brighter than the subtraction, at most `eps` x the model light lower: 1.0 in hybrid mode, 0.3 in flat mode). On by default, in the hybrid mode below; `false` switches it off. Applies only to samples that have bead removal on, has no samplesheet column, and changes the cache identity: a zarr built with the other setting is refused, not reused (a zarr built before this default, without the fill, needs `false` or a rebuild). |
| `merscope_bead_removal_fill_mode` | `hybrid` | Mode of the fill: `hybrid` (strong: it removes up to the whole model light wherever that exceeds the noise floor, with a 3 px mask dilation and no texture gate, also in tissue, so it may dim puncta near beads; it favours clean masks over faithful pixel values; runs on the CPU or the GPU) or `flat` (flat background only, inert in tissue; CPU only, a `cuda`/`auto` device request falls back to the CPU with a warning). Ignored when `merscope_bead_removal_fill` is `false`. No samplesheet column. Changes the cache identity like the fill itself. See [stages/spatialdata-build.md](stages/spatialdata-build.md#fill-modes-merscope_bead_removal_fill_mode). |
| `merscope_bead_mask_veto` | `true` | Drop the Cellpose cell masks that are centred on a modelled bead (fitted amplitude A0 >= 400) and have no DAPI nucleus (masks at tissue DAPI level are always kept), before the masks are saved and ProSeg is seeded. On by default; `false` switches it off. It is written into the segmentation config of samples with bead removal on only (other samples keep their config and task hashes) and does nothing for a source without a bead table. Masks computed with another veto setting, or before the veto existed, are refused on reuse. No samplesheet column. See [stages/segmentation.md](stages/segmentation.md#bead-mask-veto). |
| `merscope_bead_removal_device` | `cpu` | Device of the bead-removal correction: `cpu` (the validated numpy path, the default), `cuda` (optional GPU backend; fails at the start of the sample when there is no CUDA device or the Triton kernels do not compile) or `auto` (GPU only when CUDA is available and the host GPU lock `MERXEN_GPU_LOCK_FILE` is set, else CPU). The hybrid fill (the default) runs on either device, the flat fill on the CPU only. No samplesheet column. Changing the device re-runs the build; a cached zarr built on the other device is reused with a warning. The GPU path needs torch 2.6-2.14 and Triton 3.2-3.8 in the build environment (CUDA 12.4-13.0) and a C compiler; the first window adds about 5 s of kernel compilation. It takes the host GPU lock once around the window loop only (see [GPU lock](#bead-removal-gpu-lock)), so a build that has to wait holds its `BUILD_SPATIALDATA` slot. On container profiles the `gpu` profile passes the GPU into the build. The Dwight profile sets `cuda` (validated on the workstation with torch 2.14 and Triton 3.8). See [stages/spatialdata-build.md](stages/spatialdata-build.md#gpu-backend-optional). |
| `merscope_allow_transform_override_mismatch` | `false` | `.vzg2` builds fail when `merscope_transform_path` places the mosaic more than 1 µm away from the archive manifest. `true` keeps the override with a warning, for archives whose `bbox_microns` is known to be wrong. See [stages/spatialdata-build.md](stages/spatialdata-build.md). |
| `force_proseg_rerun` | `false` | Rebuild ProSeg bases from the current Cellpose/transcript inputs instead of reusing a persistent `latest_spatialdata.zarr`. Useful with `-resume` after upstream inputs were rebuilt. |
| `qc_registration_strict` | `false` | Fail the QC task (instead of only warning in its outputs) when the segmentation registration check flags cells that do not sit on their transcripts. See [stages/qc.md](stages/qc.md#registration-check). |
| `start_stage` | `build_spatialdata` | Fallback first stage. Skipped upstream stages are read from published outputs. A samplesheet `start_stage` value overrides this per row. |
| `stop_stage` | `clustering_squidpy` | Fallback last stage. This includes `spatial_gene_analysis`, which runs between visualization and clustering. MapMyCells is available after clustering but opt-in because its atlas downloads are large. A samplesheet `stop_stage` value overrides this per row. |
| `only_stage` | `null` | Fallback single-stage selector. A row-level `only_stage` overrides row start/stop values; row start/stop values suppress the global `only_stage` fallback for that row. |
| `gpu_process_lock_enabled` | Dwight: `true` | Serialize local GPU-heavy processes so `CELLPOSE_SEGMENT`, GPU `ALIGN`, and GPU `CLUSTERING_SQUIDPY` do not compete for one workstation GPU. ProSeg does not take this lock. |
| `gpu_process_lock_file` | Dwight: `/tmp/merxen-dwight-gpu.lock` | One host-wide lock shared by tasks and concurrent launches on Dwight. |
| `task_tmp_dir` | `null`; Dwight: `$MERXEN_TASK_TMP_DIR` | Exported to every task as `TMPDIR` (the Dwight site config sets the `env` entry), so library temporary files land on the storage RAID rather than `/tmp` on the small root disk. The directory must exist (`mkdir -p` it once per host). `null` stops a `standard`, `dwight` or `local` launch (see [Site configs](#site-configs-private-host-locations)). ProSeg and the proseg_hybrid refinement write their large intermediates to `$MERXEN_TMPDIR` if set, otherwise to the task's work directory, never to the system temporary directory. |
| `apptainer_container` | `null`; HPC: `site.config` | Image of the `apptainer` profile (`process.container`). `null` leaves the tasks without a container, so an `apptainer` launch with no site config stops (see [Site configs](#site-configs-private-host-locations)). |
| `apptainer_bind_paths` | `null`; HPC: `site.config` | Comma-separated host directories the `apptainer` and `gpu` profiles mount into every container (`-B <paths>`). `null` mounts none beyond Apptainer's own. |

Stage names accepted by `start_stage`, `stop_stage`, and `only_stage` are:
`build_spatialdata`, `segment_nuclei`, `segment`, `enrich`, `register_images`,
`mask_image_quantification`, `qc`, `mecr`, `align`, `align_qc`, `compare`,
`visualize`, `spatial_gene_analysis`, `clustering_squidpy`, `pciseq`,
`register_ccf`, `compute_cortical_depth`, `distance_from_object`, `mender`, `mapmycells`, and `gaston`.
`register_images` is available only for rows that set
`xenium_registered_images_csv` and process Xenium.
`mask_image_quantification` is
available only when the effective `mask_image_quantification_enabled` value is
`true`. `compute_cortical_depth` is available only when the effective
`cortical_depth_enabled` value is `true`. `align` and `align_qc` are available
only for rows whose effective `enable_alignment` value is `true`.
`mecr` is available only when the effective `mecr_enabled` value is `true`.
`spatial_gene_analysis` is available only when the effective
`spatial_gene_analysis_enabled` value is `true`.
`distance_from_object` is available only when the effective
`distance_from_object_enabled` value is `true`.
`mender` is available only when the effective `mender_enabled` value is `true`.
`pciseq` is available only when the effective `pciseq_enabled` value is `true`.
Enabling it extends the historical clustering stop when no later enabled
terminal stage takes precedence; explicit single-stage selections remain exact.
`gaston` is available only when the effective `gaston_enabled` value is
`true`. Enabling it extends the historical default stop from clustering to
GASTON. Explicit `only_stage` selections and non-default stop stages stay exact.
`align`, `align_qc`, and `compare` are available only when
`analysis_mode = paired`.

### Cellpose

`segment_nuclei` uses DAPI only, stock Cellpose-SAM v2 (`cpsam_v2`), and the global
inference/tiling settings. Optional per-platform cell overrides leave nuclei
settings unchanged. Cellpose 4 ignores the former
`model_type="nuclei"` and `model_type="cyto3"` settings; neither selected a
different model. Both masks use the default final
area filter of 5–400 µm². On Dwight,
`cellpose_segment_max_forks = 1` and the shared GPU lock serialize both
Cellpose process types.

| Param | Default | Description |
|-------|---------|-------------|
| `cellpose_model_type` | `cyto3` | Deprecated and ignored by Cellpose 4. Retained for legacy config JSON; both stages explicitly load `cpsam_v2`. |
| `cellpose_gpu` | Dwight: `true` | Use GPU for inference. Other execution profiles choose their own hardware policy. |
| `cellpose_diameter` | `null` | Rescale using this cell diameter (px). `null` preserves native scale with Cellpose-SAM. |
| `cellpose_flow_threshold` | `0.7` | Cellpose flow threshold. |
| `cellpose_cellprob` | `-5.0` | Cellpose cell probability threshold. |
| `cellpose_tile_overlap` | `0.15` | Cellpose model's internal fractional tile overlap. |
| `cellpose_bsize` | `256` | Cellpose internal batch block size. |
| `cellpose_tile_size_candidates` | `[6144, 4096, 3072, 2048]` | Candidate halo tile sizes probed from largest to smallest. |
| `cellpose_min_tile_size` | `1024` | Smallest allowed Cellpose halo tile size. |
| `cellpose_stitch_overlap_px` | `256` | Halo overlap, in pixels, used for MerXen object-level stitching. |
| `cellpose_stitch_status_every_tiles` | `10` | Progress/status interval for Cellpose tile stitching. |
| `cellpose_filter_per_tile` | `true` | Apply regionprops filtering to each tile before stitching. |
| `cellpose_duplicate_iou_threshold` | `0.25` | Skip an owned tile object as a duplicate when overlap IoU with an existing label is at least this value. |
| `cellpose_duplicate_overlap_fraction` | `0.5` | Skip an owned tile object as a duplicate when at least this fraction of its pixels overlap one existing label. |
| `cellpose_min_remaining_fraction` | `0.05` | Skip a non-duplicate object if too little of it remains after preserving existing labels. |
| `cellpose_edge_touch_policy` | `keep` | Keep or skip labels touching an artificial tile edge; `keep` records them in stitching stats. |
| `cellpose_write_stitching_stats` | `true` | Write `cellpose_stitching_stats.json` beside the stitched mask. |
| `cellpose_final_min_area_um2` | `5.0` | Drop final Cellpose masks smaller than this area before ProSeg. |
| `cellpose_final_max_area_um2` | `400.0` | Drop final Cellpose masks larger than this area before ProSeg. |
| `cellpose_final_filter_chunk_mb` | `256` | Approximate row-chunk size for streaming the final mask filter. |
| `cellpose_segment_max_forks` | Dwight: `1` | Maximum concurrent GPU Cellpose processes. |

The Python `CellposeConfig.pretrained_model` defaults to `cpsam_v2` and
`use_bfloat16` defaults to `False`, matching Nextflow. The existing Nextflow
config JSON is unchanged: Python supplies the model default. Both inference
stages require Cellpose 4.2.1.1 and PyTorch 2.14.x; the lock records 2.14.0,
verified on Dwight with CUDA 13.0. Fresh inference checks the stock checkpoint's
SHA-256 and records its model identity beside the mask. See
[segmentation provenance](stages/segmentation.md#model-provenance).

Optional `<platform>_cellpose_model` selectors and per-platform threshold/filter
overrides are documented in [Cellpose HITL model selection](stages/cellpose-hitl.md).
They add configuration keys only when set and require separate, protected custom
arms with verified provenance for reuse.

### Mask image quantification

| Param | Default | Description |
|-------|---------|-------------|
| `mask_image_quantification_enabled` | `true` | Run Cellpose-mask image quantification after enrichment by default. |
| `mask_image_quantification_max_forks` | Dwight: `3` | Maximum concurrent quantification processes. |

### Image registration

| Param | Default | Description |
|-------|---------|-------------|
| `register_images_refine_affine` | `true` | Apply the DAPI affine refinement on top of each Xenium Explorer matrix. |
| `register_post_xenium_if_nonrigid` | `false` | Apply guarded TV-L1 optical flow after the affine refinement. A non-empty samplesheet value overrides this per row. |
| `register_post_xenium_if_nonrigid_pixel_size_um` | `3.4` | Physical pixel size of the flow-estimation grid. This is fine enough for nucleus-scale shifts without fitting raw Xenium pixels. |
| `register_post_xenium_if_nonrigid_attachment` | `10` | TV-L1 data-attachment weight; lower values favour a smoother field. |
| `register_post_xenium_if_nonrigid_tightness` | `0.3` | TV-L1 tightness parameter. |
| `register_post_xenium_if_nonrigid_num_warp` / `register_post_xenium_if_nonrigid_num_iter` | `5` / `10` | TV-L1 coarse-to-fine warps and fixed-point iterations. |
| `register_post_xenium_if_nonrigid_smoothing_sigma_um` | `10` | Physical Gaussian smoothing scale for the confidence-weighted accepted field. |
| `register_post_xenium_if_nonrigid_max_displacement_um` | `20` | Reject raw vectors above this displacement and cap each accepted pass. Composed residual passes may exceed this total displacement. |
| `register_post_xenium_if_nonrigid_max_cycle_error_um` | `5` | Maximum forward/backward inconsistency for a raw vector to contribute. |
| `register_post_xenium_if_nonrigid_min_local_correlation` | `0.2` | Minimum local post-warp DAPI correlation for a raw vector to contribute. |
| `register_post_xenium_if_nonrigid_min_jacobian` / `register_post_xenium_if_nonrigid_max_jacobian` | `0.5` / `2` | Allowed local area change of the final mapping. Unsafe neighbourhoods are smoothed/attenuated locally; global scaling is only a last-resort fallback. |
| `register_post_xenium_if_nonrigid_min_confident_fraction` | `0.1` | Reject the complete non-rigid pass when too little overlapping tissue supports it. |
| `register_post_xenium_if_nonrigid_residual_passes` | `1` | Number of evidence-gated residual-flow passes composed after the initial field (`0` restores single-pass behaviour). |
| `register_post_xenium_if_nonrigid_min_residual_correlation_improvement` | `0.02` | Minimum local DAPI-correlation gain required to accept a residual update. |
| `register_post_xenium_if_nonrigid_min_residual_initial_confidence` | `0.75` | Minimum smoothed confidence from the initial flow required for a full-field residual update. The final locally normalized tile refinement has its own bidirectional confidence, correlation-improvement and Jacobian guards. |
| `register_post_xenium_if_registration_quality` | `true` | Compute per-cell DAPI agreement after the final post-Xenium IF warp. |
| `register_post_xenium_if_registration_quality_pixel_size_um` | `0.85` | Pixel size for nuclear-scale registration-quality scoring. |
| `register_post_xenium_if_registration_quality_smoothing_sigma_um` | `0.68` | DAPI smoothing scale used before per-cell shape correlation. |
| `register_images_max_forks` | Dwight: `2` | Maximum concurrent registration processes. |

`REGISTER_IMAGES` requests 8 CPUs and 32 GB (HD1 optical-flow validation peaked at 2.7 GB; full registration remains bounded by image resampling). The viewer pyramid of each
registered image follows `viewer_cache_build_image_pyramid`.

### Manual registration

Parameters of the standalone [manual landmark registration](stages/manual-registration.md)
workflows (`manual_registration_prepare.nf`, `manual_registration_register.nf`);
`main.nf` ignores them.

| Param | Default | Description |
|-------|---------|-------------|
| `manual_registration_presets` | `"same_section"` | Presets of rows with a blank `presets` column (`;`-separated: `same_section`, `serial_section`). |
| `manual_registration_settings` | `""` | Settings overrides for every row, `key=value;preset:key=value`; the samplesheet's `registration_settings` column wins. |
| `manual_registration_force_prepare` | `false` | Rebuild the prepared store that Python would otherwise keep. The old store is kept as `<id>_prepared.zarr.superseded-<UTC>`; its landmarks are carried over only when both images keep their shape and pixel size, otherwise label the new store again (copy the superseded one first if needed). |
| `manual_registration_force_register` | `false` | Re-run registrations that Python would otherwise skip. |
| `manual_registration_czi_python` | `null` | Python of the isolated CZI runtime (`envs/environment.czi.yml`), or `in_process`. A host location: set it in the gitignored `workflows/conf/site.config`. Required for `.czi` rows; the prepare task exports it as `MERXEN_CZI_PYTHON`. |
| `manual_registration_prepare_max_forks` | Dwight: `2` | Maximum concurrent prepare processes. |
| `manual_registration_register_max_forks` | Dwight: `2` | Maximum concurrent register processes. |

### Viewer caches

| Param | Default | Description |
|-------|---------|-------------|
| `viewer_cache_enabled` | `true` | Pre-build image pyramids and rasterized labels/outlines for ProSeg, ProSeg hybrid, Cellpose, and original segmentation shapes that exist in the store. |
| `viewer_cache_downsample` | `4` | Downsampling factor for derived image and label pyramids. |
| `viewer_cache_label_chunk_size` | `2048` | Label rasterization chunk edge length in pixels. |
| `viewer_cache_contour_width` | `1` | Cached label-outline width. |
| `viewer_cache_min_size` | `1024` | Minimum image dimension at which another pyramid level is generated. |
| `viewer_cache_build_image_pyramid` | `true` | Also pre-build the viewer image pyramid. |
| `viewer_cache_max_forks` | Dwight: `9` | Maximum concurrent viewer-cache processes. The workstation profile pairs this with a 60 GB process reservation, capping the stage at 540 GB and 72 CPUs. |

### Allen CCF registration

See [Allen CCF registration](stages/ccf-registration.md).

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ccf_registration_enabled` | `false` | Run `REGISTER_CCF` after clustering, on mouse rows. Samplesheet override: `ccf_registration_enabled`. |
| `ccf_reference_dir` | `null` | Folder written by `merxen prepare-ccf-reference`. Required when the stage runs. |
| `ccf_orientation` | `auto` | `auto`, `coronal` or `sagittal`. Samplesheet override: `[<platform>_]ccf_orientation`. |
| `ccf_nuclear_channel` | `DAPI` | Image channel compared with the Nissl volume. |
| `ccf_image_weight` | `0.3` | Weight of that comparison; `0` leaves the image out of the fit. It still finds folds and debris (`ccf_flag_artifacts`). |
| `ccf_annotate_transcripts` | `true` | Add CCF coordinates and region to every transcript. `false` also removes those of an earlier run. |
| `ccf_flag_artifacts` | `true` | Find folds, damage, debris and loose tissue, and give their cells a reason instead of a region and cortical depth ([flagged tissue](stages/ccf-registration.md#flagged-tissue)). |
| `ccf_device` | `cuda` | Torch device. `cpu` works, is slower, and does not wait for the GPU lock. |

### Cortical depth

| Param | Default | Description |
|-------|---------|-------------|
| `cortical_depth_enabled` | `false` | Run `COMPUTE_CORTICAL_DEPTH` as a terminal stage after `CLUSTERING_SQUIDPY`. |
| `cortical_depth_boundary_frame` | `native` | Frame the boundary GeoJSONs are drawn in: `native` (each section's own coordinates) or `aligned` (the pair's fixed-section frame). Selects the native or `*_aligned_nonrigid` cell element and refuses combinations that cannot match; see [Coordinate frame](stages/cortical-depth.md#coordinate-frame). Samplesheet override: `<platform>_cortical_depth_boundary_frame`. |
| `cortical_depth_coordinate_unit_um` | `1.0` | Microns per coordinate unit in annotation/cell coordinates. Use the image pixel size if annotations are in pixel coordinates; keep `1.0` when coordinates are already microns. |
| `cortical_depth_raster_resolution_um` | `5.0` | Finite-difference raster spacing. Smaller values improve geometry fidelity and increase memory/time. |
| `cortical_depth_raster_padding_um` | `null` | Optional padding around the ribbon bounds. `null` uses a small automatic padding. |
| `cortical_depth_boundary_band_um` | `null` | Width of the rasterized Dirichlet boundary band. `null` uses about 1.5 raster pixels. |
| `cortical_depth_boundary_smoothing_window` | `0` | Optional moving-average smoothing window over boundary vertices. |
| `cortical_depth_streamline_spacing_um` | `50.0` | Approximate pial arc-length spacing between streamline seeds. |
| `cortical_depth_streamline_step_um` | `null` | Integration step length. `null` uses about half the raster resolution. |
| `cortical_depth_streamline_max_steps` | `4000` | Maximum integration steps per streamline. |
| `cortical_depth_streamline_resample_points` | `101` | Number of points stored per streamline. |
| `cortical_depth_side_boundary_distance_um` | `25.0` | Distance from artificial side boundaries used to flag cells/streamlines. |
| `cortical_depth_contour_levels` | `0.1..0.9` | Depth contours written to GeoJSON/QC overlays. |
| `cortical_depth_write_spatialdata_table` | `true` | Replace selected SpatialData tables with cortical-depth columns added to `obs`. |
| `cortical_depth_max_forks` | Dwight: `3` | Maximum concurrent cortical-depth processes. |

### Distance from object

| Param | Default | Description |
|-------|---------|-------------|
| `distance_from_object_enabled` | `false` | Run polygon-edge annotation and cohort pseudobulk analysis. |
| `distance_from_object_segmentations` | `[proseg, original, cellpose]` | Selected cell-table branches. `proseg_geometry_assignment` and `proseg_hybrid` can be selected explicitly when their tables exist. |
| `distance_from_object_object_types` | `null` | Optional object-type allow-list; `null` analyses every named type together. |
| `distance_from_object_coordinate_unit_um` | `1.0` | Micrometres per registered coordinate unit. |
| `distance_from_object_near_distance_um` | `50.0` | Exclusive upper boundary of `near`; polygon interiors are always near. |
| `distance_from_object_far_distance_um` | `100.0` | Inclusive lower boundary of `far`; the intervening band is `middle`. |
| `distance_from_object_max_distance_um` | `200.0` | Inclusive upper far boundary; larger distances are `beyond_max`. |
| `distance_from_object_min_cells_per_pseudobulk` | `10` | Minimum eligible grey-matter cells in each pair/proximity pseudobulk. |
| `distance_from_object_min_pairs` | `2` | Minimum complete tissue blocks with both near and far samples for PyDESeq2. |
| `distance_from_object_n_cpus` | Dwight: `8` | PyDESeq2 workers and cohort process CPUs. |
| `distance_from_object_write_spatialdata_table` | `true` | Add distance columns to selected tables while preserving existing `obs`. |
| `distance_from_object_max_forks` | Dwight: `3` | Maximum concurrent per-platform annotation processes. |

### ProSeg

Before `SEGMENT` runs, the `ENSURE_PROSEG` process checks
`proseg_search_paths`, then `command -v proseg`. If no executable is found and
`proseg_auto_install=true`, it builds the pinned ProSeg 3.2.0 Git revision into
a temporary root and copies the resulting binary to `proseg_install_path`. System-owned
install paths trigger a `sudo` prompt.

| Param | Default | Description |
|-------|---------|-------------|
| `proseg_samples` | `1200` | MCMC samples. |
| `proseg_segment_max_forks` | Dwight: `2` | Maximum concurrent CPU-only ProSeg processes. |
| `proseg_voxel_size` | `0.5` | Voxel size (µm). |
| `proseg_burnin_voxel_size` | `1.0` | Burn-in voxel size (µm). |
| `proseg_nuclear_reassignment_prob` | `0.20` | Nuclear reassignment probability. |
| `proseg_diffusion_probability` | `0.20` | Diffusion probability. |
| `proseg_cell_compactness` | `0.04` | Cell compactness prior. |
| `proseg_num_threads` | Dwight: `32` | ProSeg thread count. |

### ProSeg hybrid branch

| Param | Default | Description |
|-------|---------|-------------|
| `proseg_hybrid_enabled` | `true` | Generate the separate overlap-aware hybrid shape/table branch. |
| `proseg_hybrid_min_transcripts` | `10` | Minimum ProSeg-foreground transcript count, before and after outlier filtering, required for transcript-driven expansion. |
| `proseg_hybrid_outlier_neighbors` | `2` | Nearest-neighbour rank used for robust bulk-component detection. |
| `proseg_hybrid_outlier_mad_multiplier` | `2.0` | MAD multiplier defining the robust component link distance. Lower values reject small detached groups more harshly. |
| `proseg_hybrid_minimum_external_group` | `3` | Minimum distant external group size allowed to drive an expansion. |
| `proseg_hybrid_chain_radius_scale` | `2.0` | External-chain link radius as a multiple of the robust neighbour scale. A distant group must chain back to Cellpose. |
| `proseg_hybrid_near_surface_radius_fraction` | `0.25` | Distance from the Cellpose surface, as a fraction of equivalent Cellpose radius, where retained external transcripts can be accepted individually. |
| `proseg_hybrid_maximum_expansion_radius_fraction` | `1.0` | Hard expansion cap beyond the Cellpose surface, as a fraction of equivalent Cellpose radius. |
| `proseg_hybrid_attachment_arc_width_scale` | `0.5` | Width multiplier for the local Cellpose boundary arc attached to each supported convex expansion. |
| `proseg_hybrid_rounding_radius_fraction` | `0.15` | Outward rounding of each local convex expansion, as a fraction of equivalent Cellpose radius. |
| `proseg_hybrid_smoothing_radius_um` | `10.0` | Fixed-radius morphological closing applied to the assembled mask. Only the added area is retained, so smoothing cannot shrink the mask. |
| `proseg_hybrid_outward_rounding_um` | `0.2` | Fixed outward offset applied during final smoothing. |
| `proseg_hybrid_smoothing_quad_segs` | `32` | Circular approximation resolution per quadrant for final smoothing and its cap. |
| `proseg_hybrid_containment_tolerance_um` | `1.0e-5` | Numerical tolerance used by strict containment and cap checks. |
| `default_merscope_voxel_layers` | `7` | Fallback when samplesheet column is empty. |
| `default_xenium_voxel_layers` | `2` | Fallback when samplesheet column is empty. |

### Platform-specific

| Param | Default | Description |
|-------|---------|-------------|
| `xenium_min_qv` | `20.0` | Minimum transcript QV to retain. |
| `atera_min_qv` | `20.0` | Minimum transcript QV the Atera build keeps (`null` keeps all); 20 reproduces the vendor matrix. |
| `atera_build_cpus` | `16` | CPUs of an ATERA `BUILD_SPATIALDATA` task (other platforms keep 8). |
| `atera_build_memory_gb` | `64` | Memory reservation of an ATERA build task, doubled on its one retry after an external kill (exit 137 or 140). Other platforms keep 80 GB. |
| `atera_build_max_rss_gb` | `48` | Watchdog cap on the ATERA build's anonymous memory; above it the build exits with status 99 (not retried). Raise it together with `atera_build_memory_gb`. |
| `default_atera_voxel_layers` | `2` | ProSeg voxel layers of the ATERA ProSeg routes (`native_proseg`, ATERA `cellpose_proseg`). |
| `atera_proseg_tile_um` | `2000` | Edge of an ATERA ProSeg tile core in microns (grid origin 0, 0). Must exceed twice the halo. |
| `atera_proseg_halo_um` | `100` | Margin a tile also reads around its core; at least 100 (refused below). |
| `atera_proseg_owned_margin_um` | `20` | Margin around the bounding box of every cell a tile owns that its window must cover. |
| `atera_proseg_burnin_samples`, `atera_proseg_samples`, `atera_proseg_hillclimb`, `atera_proseg_recorded_samples` | `100`, `200`, `20`, `100` | ProSeg schedule of every tile (the AT-5(b) short schedule). The voxel sizes, nuclear reassignment, diffusion and compactness come from the `proseg_*` params. |
| `atera_proseg_prior_weight` | `140.0` | Effective prior weight ProSeg reports for every tile (its own `max(mean transcripts per cell / 100, 1)` scaling is undone per tile). Fixed because ProSeg's automatic value follows each tile's density (about 113-152 over AT-9's tiles, towards 1 on sparse edge tiles). A tile whose reported weight is more than 2% off is stopped and restarted once with the multiplier rescaled by requested / reported, and fails if it is still off. |
| `atera_proseg_nuclear_compartment` | `true` | Give ProSeg the vendor `overlaps_nucleus` flag (its nuclear compartment model); `false` writes 0. |
| `atera_proseg_tile_cpus`, `atera_proseg_tile_memory_gb` | `16`, `32` | CPUs (ProSeg `--nthreads`) and memory reservation of a tile task; the reservation doubles on the one retry (any failure other than exit 99 or 3). |
| `atera_proseg_tile_max_rss_gb` | `40` | Watchdog cap on a tile task's anonymous memory; above it the task exits 99 (not retried) and the row stops after `segment` on both layers (the log names the failed tile). |
| `atera_proseg_tile_max_forks` | `4` | Tile tasks at once (also set in `conf/dwight.config`). |
| `atera_proseg_stitch_cpus`, `atera_proseg_stitch_memory_gb` | `16`, `64` | Resources of `ATERA_PROSEG_STITCH`. |
| `atera_proseg_keep_tile_inputs` | `false` | Keep each tile's exported parquet, prior mask and raw ProSeg transcript metadata. |
| `atera_proseg_tile_subset` | `null` | Comma list of tile ids (`c2_r1`) to run as a check; no stitch, and any stage after `segment` is refused. |
| `atera_proseg_allow_untested_version` | `false` | Allow a `proseg_version` other than 3.2.0 (the only one whose Xenium-layout reader and flags were verified) on tiled ATERA ProSeg rows; the preflight and every tile then run it with a warning. |
| `atera_cellpose_proseg_prior_weight` | `140.0` | ATERA `cellpose_proseg` rows: effective prior weight of every tile, fixed like `atera_proseg_prior_weight`. `null` uses the weight ProSeg would choose for one whole-section run, `max(gene rows / Cellpose cells / 100, 1)` (computed by the plan). The tiles, halo, schedule and resources are the `atera_proseg_*` ones. |
| `atera_cellpose_proseg_nuclear_compartment` | `false` | ATERA `cellpose_proseg` rows: give ProSeg the vendor `overlaps_nucleus` flag. Off: no vendor segmentation feeds the Cellpose route (as the XENIUM CSV route has no compartment). |
| `atera_cellpose_proseg_cellprobs` | `true` | ATERA `cellpose_proseg` rows: give ProSeg the Cellpose logits (`--cellpose-cellprobs`), as XENIUM does. |
| `atera_cellpose_segment_memory_gb` | `212` | Memory reservation of `ATERA_CELLPOSE_SEGMENT` (12 CPUs, GPU queue, GPU lock as `CELLPOSE_SEGMENT`). |
| `atera_cellpose_model`, `atera_cellpose_cellprob`, `atera_cellpose_flow_threshold`, `atera_cellpose_diameter`, `atera_cellpose_final_max_area_um2`, `atera_mask_max_eccentricity` | `null` | The ATERA twins of the per-platform Cellpose overrides. ATERA `cellpose_proseg` rows run Cellpose with the global `cellpose_*` settings; any of these makes the row an experimental arm (as on XENIUM, it needs `--cellpose_protected_output_roots`). Native ATERA rows run no Cellpose. |
| `atera_clustering_hvg_n_top_genes` | `2000` | Highly variable genes the clustering PCA of an ATERA (whole-transcriptome) sample uses. ATERA samples also skip the 300-gene panel check; XENIUM and MERSCOPE samples are unchanged. `null` leaves the choice to the panel-width rule, which also selects 2,000 genes for any panel above 5,000 genes ([clustering](stages/clustering-squidpy.md#whole-transcriptome-panels-more-than-5000-genes)). |

#### ATERA rows

ATERA rows run the native segmentation route (`segmentation_source=native`):
the vendor cell and nucleus segmentation of the build becomes the latest store,
and no Cellpose or ProSeg task runs. See
[Stage 1 — Atera](stages/spatialdata-build.md#atera) for the build.

| Stage | ATERA native row |
|-------|------------------|
| `build_spatialdata` | Runs (or reuses the store). |
| `segment_nuclei` | Not a stage of native rows; asking for it is refused. |
| `segment` | `NATIVE_LATEST`: builds `<outdir>/<pair>/atera/latest/latest_spatialdata.zarr` from the source store (payloads hardlinked read-only, metadata copied, vendor shapes and table renamed to `atera_cell_boundaries`, `atera_nucleus` and `table_original`). |
| `enrich` | Native enrichment: no Cellpose masks. |
| `build_viewer_caches` | Vendor label masks on `morphology_focus`. |
| `mask_image_quantification` | Quantifies the vendor `cell_labels`. |
| `mecr` | Runs by default on human rows (as for XENIUM and MERSCOPE), with the ATERA streaming reference `MECR_REFERENCE_ATERA` ([MECR](stages/mecr.md#whole-transcriptome-panels-and-atera-rows)); a row `mecr_enabled=false` switches it off. |
| `qc`, `visualize`, `spatial_gene_analysis`, `clustering_squidpy` | Run on the `original_seg` layer. Spatial gene analysis includes the transcript spatial patterns, on the label-raster engine over every transcript ([spatial gene analysis](stages/spatial-gene-analysis.md#label-raster-engine-atera)); no tissue annotations are needed. `clustering_squidpy` runs in legacy mode: map_first annotation ([Cell-type annotation overview](annotation-overview.md)) is not covered for ATERA rows yet (AT-11, RCA on Atera; [Atera plan §8](plans/atera-support-plan.md)). |
| `mender` | Runs when `mender_enabled` (on `original_seg`). An explicit `stop_stage=mender` passes over the standalone `mapmycells` stage, which ATERA rows do not run. |

Native rows have one analysis layer, `original_seg`. A global
`analysis_segmentation` (such as the default `all`) or `mender_segmentations`
(default `proseg_hybrid`) resolves to the layers the row has, and the run log
says so; a samplesheet value that names `reseg`, `proseg_mask` or
`proseg_hybrid` on a native row is an error.

`segmentation_source=native_proseg` (opt-in, AT-9) runs the same stages and
adds the vendor-prior ProSeg layer `proseg_vendor` (shapes
`MOSAIK_proseg_vendor`, table `table_MOSAIK_proseg_vendor`; named `reseg` /
`MOSAIK_proseg` before AT-7): its `segment` stage is `NATIVE_LATEST`, then
`ATERA_PROSEG_PLAN`, one `ATERA_PROSEG_TILE` task per 2 mm tile and
`ATERA_PROSEG_STITCH` ([segmentation](stages/segmentation.md#atera-proseg-route-native_proseg-at-9)).
`analysis_segmentation=all` resolves to `proseg_vendor, original_seg`, and QC,
VISUALIZE, MECR, spatial gene analysis, clustering and MENDER run on both layers; the
MENDER default resolves to both layers too. ENRICH checks the stitched layer,
MIQ quantifies both label elements in one task and the viewer cache draws both
masks. `reseg`, `proseg_mask` and `proseg_hybrid` are not layers of such a row
(a samplesheet value naming them is an error). The `atera_proseg_*` params
above are checked before a task starts.

`segmentation_source=cellpose_proseg` (opt-in, AT-7) segments like XENIUM:
`ATERA_CELLPOSE_SEGMENT` runs Cellpose-SAM on DAPI + 18S of `morphology_focus`
(`atera_channels`), and the tiled ProSeg route above refines the Cellpose masks
(`ATERA_PROSEG_PLAN_CELLPOSE`, the tiles, the stitch;
[segmentation](stages/segmentation.md#atera-cellpose-route-cellpose_proseg-at-7)).
The row has the XENIUM layers `reseg` (ProSeg cells) and `proseg_mask`
(Cellpose cells) beside the vendor `original_seg`; `all` and the MENDER default
resolve to those three. There is no `proseg_hybrid` and no Cellpose nuclei
stage on ATERA.

Refused for ATERA rows, before any task starts (each switch message ends
with "remove `<setting>` from row `<pair>` or set it to false"):

| Request | Message |
|---------|---------|
| `mapmycells` selected (`stop_stage=mapmycells`) | standalone MapMyCells is not covered for ATERA rows; stop at clustering_squidpy or mender |
| row `gaston_enabled=true` | GASTON is not covered for ATERA rows |
| row `pciseq_enabled=true` | pciSeq is off for ATERA rows |
| row `cortical_depth_enabled=true` or `distance_from_object_enabled=true` | cortical depth and distance from object are off for non-cortical ATERA sections |
| row `enable_alignment` or `xenium_registered_images_csv` | image registration and alignment are not covered for ATERA rows (AT-10) |
| `segmentation_source=cellpose_only` | segmentation_source=cellpose_only is not available for ATERA rows yet; ATERA supports: native, native_proseg, cellpose_proseg |
| `native_proseg` or ATERA `cellpose_proseg` with `atera_proseg_halo_um` below 100, a tile no wider than twice the halo, an invalid schedule or prior weight (`atera_proseg_prior_weight`, `atera_cellpose_proseg_prior_weight`), `proseg_version` other than 3.2.0, `atera_proseg_tile_subset` with a stage after `segment`, or a blank `atera_channels` | one message each, naming the param |
| `start_stage`, `stop_stage` or `only_stage` naming a stage ATERA rows do not run (such as `pciseq`, `gaston`) | … is not active for this run. ATERA rows run only build_spatialdata, segment, … |
| row `clustering_squidpy_mode=map_first` without a hippocampal resource manifest | requires `annotation_hippocampal_resources`, human species and explicit `anatomical_region=hippocampus` |

The global `pciseq_enabled`, `gaston_enabled`,
`cortical_depth_enabled` and `distance_from_object_enabled` do not apply to
ATERA rows:
the stages stay off there and the run log says when a global `true` is ignored,
so a mixed samplesheet keeps them for its XENIUM and MERSCOPE rows. The
transcript spatial patterns (`spatial_gene_analysis_transcript_analysis_enabled`,
default `true`) apply to ATERA rows like any other (AT-8). Only a
value set on the ATERA row itself is refused. The clustering mode follows the
same rule without a bound hippocampal resource manifest: the species default
(map_first for human and mouse) and a global `clustering_squidpy_mode` do not
apply to ATERA rows, which cluster in legacy
mode (the run log names them), while the XENIUM and MERSCOPE rows of a mixed
samplesheet keep map_first.

### Alignment

Alignment is optional and runs in the isolated `envs/environment.alignment.yml`.
The default `valis` backend registers DAPI morphology only; it does not use
transcripts, expression, cell labels, or RNA-derived images. The former method
is retained as the explicit `legacy_spateo` backend. Non-alignment stages keep
using `envs/environment.yml`.

| Param | Default | Description |
|-------|---------|-------------|
| `enable_alignment` | `false` | Run registration, materialization, and `ALIGN_QC` between QC and comparison by default. A samplesheet `enable_alignment` value can override this per paired row. |
| `alignment_backend` | `valis` | `valis` (DAPI-only default) or `legacy_spateo`. |
| `alignment_fixed_platform` / `alignment_moving_platform` | `XENIUM` / `MERSCOPE` | Reference and transformed dataset. They must differ. |
| `alignment_conda` | `envs/environment.alignment.yml` | Conda env file or existing env path used only for `ALIGN`. |
| `alignment_bootstrap_dependencies` | `true` | Install the exact selected backend package when its dependency check fails. The locked transitive VALIS stack is already part of the conda environment. |
| `alignment_valis_requirement` | `valis-wsi==1.2.0` | Exact package installed with `--no-deps` after the locked NumPy-2-compatible runtime. |
| `alignment_device` | Dwight: `auto` | DISK/LightGlue device; automatically uses CUDA when available. Use `cpu` for an explicit CPU fallback. |
| `alignment_max_forks` | Dwight: `1` | Maximum concurrent `ALIGN` tasks. Raise only with sufficient CPU/GPU memory. |
| `alignment_pytorch_cuda_alloc_conf` | Dwight: `expandable_segments:True,max_split_size_mb:256` | PyTorch allocator setting exported by `ALIGN`. |

#### VALIS DAPI input and preprocessing

VALIS alignment requires both platform-specific combined annotation files in
the samplesheet: `merscope_cortical_depth_annotation_geojson` and
`xenium_cortical_depth_annotation_geojson`. This requirement is independent of
`cortical_depth_enabled`. Direct CLI JSON uses
`merscope_image.tissue_annotation_path` and
`xenium_image.tissue_annotation_path`. The annotation's pial pieces and single
shared tissue edge define the anatomical mask; exclusions are subtracted, all
other roles are ignored, and no mask morphology is performed. A file made from
the [atlas lines](stages/ccf-registration.md#automatic-cortical-depth) brings a
brain outline, which is used instead unless a closed tissue edge was drawn.

| Param | Default | Description |
|-------|---------|-------------|
| `alignment_merscope_image_key` / `alignment_xenium_image_key` | `MERSCOPE_z_projection` / `morphology_focus` | SpatialData image elements used for registration. |
| `alignment_merscope_dapi_channel` / `alignment_xenium_dapi_channel` | `DAPI` / `DAPI` | Channel selected by name, not position. |
| `alignment_merscope_pixel_size_um` / `alignment_xenium_pixel_size_um` | `null` / `null` | Optional physical-size overrides. Values are checked against inferred SpatialData transforms. |
| `alignment_registration_pixel_size_um` | `null` | Shared isotropic registration pixel size. `null` chooses a resolution bounded by both native scales and the source-size limit. |
| `alignment_registration_source_max_dim_px` | `3200` | Maximum source diagonal used to choose temporary registration resolution. |
| `alignment_background_sigma_um` | `75.0` | Broad background-removal scale. |
| `alignment_background_boundary_mode` | `mirror` | Boundary mode used by support-normalized Gaussian background and smoothing. |
| `alignment_intensity_lower_percentile` / `alignment_intensity_upper_percentile` | `0.5` / `99.5` | Robust intensity clipping limits. |
| `alignment_intensity_compression` | `asinh` | Monotonic `asinh` or `log1p` compression. |
| `alignment_clahe_clip_limit` | `0.01` | Mild local contrast limit. |
| `alignment_smoothing_sigma_um` | `3.0` | Nuclear-density smoothing scale. |
| `alignment_edge_taper_um` | `150.0` | Cosine taper measured inward from the acquired MERSCOPE FOV footprint (or rectangular support on other inputs), applied only to temporary registration images and fields. |
| `alignment_edge_exclusion_um` | `150.0` | Acquired-support margin excluded from feature/intensity/non-rigid scoring. It does not erode the annotation-derived anatomical mask used for overlap and boundaries. |
| `alignment_mask_smoothing_sigma_um` | `20.0` | Deprecated automatic-mask compatibility value; unused by production VALIS registration. |
| `alignment_mask_closing_radius_um` | `30.0` | Deprecated automatic-mask compatibility value; unused by production VALIS registration. |
| `alignment_mask_min_area_um2` / `alignment_mask_hole_area_um2` | `25000.0` / `25000.0` | Deprecated automatic-mask compatibility values; unused by production VALIS registration. |
| `alignment_mask_dilation_um` | `10.0` | Deprecated automatic-mask compatibility value; the annotation-derived mask is not dilated. |

#### Orientation, VALIS, and transform output

| Param | Default | Description |
|-------|---------|-------------|
| `alignment_orientation_max_dim_px` | `512` | Maximum image dimension for coarse orientation search. |
| `alignment_orientation_coarse_step_degrees` / `alignment_orientation_refine_step_degrees` / `alignment_orientation_final_step_degrees` | `10.0` / `2.0` / `0.5` | Full-circle angular-search increments when SIFT/RANSAC support is insufficient. |
| `alignment_allow_reflection` / `alignment_reflection_mode` | `true` / `auto` | Search independent reflected and non-reflected beams; `force` and `forbid` provide per-sample overrides. |
| `alignment_reflection_minimum_score_improvement` | `0.01` | Symmetric handedness margin; closer scores are marked ambiguous while the higher score proceeds provisionally. |
| `alignment_orientation_translation_candidates_per_angle` | `3` | Translation seeds retained per angle during joint search. |
| `alignment_orientation_coarse_translation_radius_px` / `alignment_orientation_refine_translation_radius_px` / `alignment_orientation_final_translation_radius_px` | `64` / `16` / `4` | Translation neighborhoods on the orientation-search canvas. |
| `alignment_orientation_min_fixed_overlap_fraction` / `alignment_orientation_min_moving_overlap_fraction` | `0.45` / `0.45` | Candidate eligibility coverage gates. |
| `alignment_orientation_min_retained_moving_fraction` / `alignment_orientation_min_relative_dice` | `0.6` / `0.7` | Reject clipped or grossly inferior candidates before ranking. |
| `alignment_orientation_initial_angle_degrees` / `alignment_orientation_initial_translation_x_um` / `alignment_orientation_initial_translation_y_um` | `null` | Optional per-sample joint-search seeds. |
| `alignment_orientation_local_fine_search_enabled` | `true` | Refine and assess stability around the selected handedness. |
| `alignment_orientation_local_fine_angle_radius_degrees` / `alignment_orientation_local_fine_translation_radius_um` | `2.5` / `500` | Final local search window in angle and full-scale physical X/Y translation. |
| `alignment_orientation_local_fine_coarse_angle_step_degrees` / `alignment_orientation_local_fine_coarse_translation_step_um` | `0.5` / `100` | Coarse local 3D score-volume increments. |
| `alignment_orientation_local_fine_refine_angle_step_degrees` / `alignment_orientation_local_fine_refine_translation_step_um` | `0.1` / `25` | Fine increments used to confirm persistent interior maxima. |
| `alignment_orientation_local_fine_maxima_to_refine` / `alignment_orientation_local_fine_competing_score_margin` | `4` / `0.002` | Maximum local peaks tested and score margin used to flag a competing stable solution. |
| `alignment_partial_overlap_enabled` | `true` | Run joint residual rotation/X/Y refinement before VALIS. |
| `alignment_partial_overlap_max_dim_px` | `512` | Maximum dimension of the robust rigid-search canvas. |
| `alignment_partial_overlap_angle_radius_degrees` / `alignment_partial_overlap_angle_step_degrees` | `10.0` / `1.0` | Coarse residual-angle search window and increment. |
| `alignment_partial_overlap_max_translation_um` | `1500.0` | Maximum absolute residual translation per axis. |
| `alignment_partial_overlap_retained_boundary_fraction` | `0.7` | Closest fraction retained independently in both directions of the trimmed boundary distance. |
| `alignment_partial_overlap_boundary_distance_scale_um` | `150.0` | Physical scale converting robust boundary distance into an objective score. |
| `alignment_partial_overlap_density_sigma_um` | `75.0` | DAPI-density smoothing for overlap-normalized internal-structure correlation. |
| `alignment_partial_overlap_min_fixed_overlap_fraction` / `alignment_partial_overlap_min_moving_overlap_fraction` | `0.45` / `0.45` | Independent coverage constraints preventing a tiny coincidental match. |
| `alignment_partial_overlap_candidates_to_refine` | `5` | Spatially distinct coarse candidates refined with bounded Powell optimization. |
| `alignment_valis_num_features` | `7500` | DISK features supplied to LightGlue. |
| `alignment_valis_max_processed_image_dim_px` | `1600` | VALIS global feature-registration image limit. |
| `alignment_valis_max_non_rigid_registration_dim_px` | `3200` | VALIS non-rigid registration image limit. |
| `alignment_valis_thumbnail_size` | `1024` | VALIS diagnostic thumbnail size. |
| `alignment_valis_global_transform` | `rigid` | Deprecated compatibility/provenance field. The accepted MerXen partial-overlap transform is locked and VALIS global fitting is disabled. |
| `alignment_seed` | `21` | Shared deterministic seed for VALIS/OpenCV/PyTorch and legacy subsampling. |
| `alignment_valis_non_rigid_enabled` | `true` | Run conservative non-rigid refinement after global QC passes. |
| `alignment_valis_non_rigid_backend` | `optical_flow` | Explicit `optical_flow` or `simple_elastix`; unavailable Elastix raises rather than silently changing algorithms. |
| `alignment_valis_non_rigid_grid_spacing_ratio` | `0.08` | SimpleElastix grid spacing when that backend is selected. |
| `alignment_valis_non_rigid_maximum_iterations` | `500` | SimpleElastix iteration limit. |
| `alignment_valis_non_rigid_smoothing_sigma_ratio` | `0.02` | Optical-flow field smoothing ratio. |
| `alignment_valis_field_sample_spacing_px` | `8` | Spacing for serialized forward/backward displacement fields. |
| `alignment_coordinate_system_name` | `merxen_xenium` | Named fixed-platform SpatialData coordinate system. |
| `alignment_transform_transcripts` / `alignment_transform_centroids` / `alignment_transform_polygons` | `true` / `true` / `true` | Materialize selected registered vectors and table centroid coordinates. |
| `alignment_mark_shared_tissue_domain` | `true` | Annotate transformed points, shapes, and centroids with the shared annotation-derived anatomical tissue domain. |
| `alignment_resume` | `true` | Reuse a complete transform bundle when its stored VALIS parameters, platform roles, and annotation content hashes match. Nextflow `-resume` remains the normal workflow-level cache. |

#### Alignment materialization

`MATERIALIZE_ALIGNMENT` runs its revision check even under Nextflow `-resume`.
It uses the same isolated alignment environment but has a separate 12 CPU,
120 GB process request.

| Param | Default | Description |
|-------|---------|-------------|
| `alignment_materialization_enabled` | `true` | Enable the post-registration reconciliation stage. |
| `alignment_materialize_vectors` / `alignment_materialize_labels` / `alignment_materialize_image` | `true` / `true` / `true` | Materialize aligned vectors/tables, registered mask rasters/caches, and the full image/pyramid. |
| `alignment_materialization_source_image_key` | `MERSCOPE_z_projection` | Native multichannel MERSCOPE image to warp. |
| `alignment_materialization_fixed_image_key` | `morphology_focus` | Xenium scale-0 image defining the output grid. |
| `alignment_materialization_output_image_key` | `MERSCOPE_z_projection_aligned_nonrigid` | Aligned image element key. |
| `alignment_materialization_tile_size` / `alignment_materialization_chunk_size` | `1024` / `1024` | Destination tile and output chunk edge lengths. Image chunks are `(1, chunk, chunk)`. |
| `alignment_materialization_image_interpolation` / `alignment_materialization_image_fill_value` | `bilinear` / `0` | Image pull interpolation and value outside source support. |
| `alignment_materialization_label_pyramid_downsample` / `alignment_materialization_image_pyramid_downsample` | `4` / `4` | Downsampling factors for derived pyramids. |
| `alignment_materialization_pyramid_min_size` / `alignment_materialization_outline_width` | `1024` / `1` | Pyramid stopping size and label-outline width. |
| `alignment_materialization_force` | `false` | Rebuild all enabled aligned outputs even when the manifest is current. |
| `alignment_materialization_reconcile` | `true` | Repair stale, invalid, or missing outputs. When false, a non-current store raises instead. |
| `alignment_legacy_inverse_spacing` / `alignment_legacy_inverse_iterations` / `alignment_legacy_inverse_tolerance_um` | `16` / `25` / `1` | Sample spacing, iteration cap, and maximum forward round-trip error for legacy RBF inversion. |
| `alignment_roundtrip_sample_spacing` | `256` | Fixed-grid sampling stride for final inverse QC. |
| `alignment_materialization_max_forks` | `1` | Dwight concurrency guard for the materializer. |

#### VALIS QC selection

| Param | Default | Description |
|-------|---------|-------------|
| `alignment_qc_minimum_global_dice` | `0.15` | Minimum global tissue-mask Dice. |
| `alignment_qc_minimum_global_mutual_information` | `0.02` | Minimum global DAPI normalized mutual information. |
| `alignment_qc_minimum_global_inliers` | `8` | Minimum registered DAPI feature inliers. |
| `alignment_qc_minimum_inlier_coverage` | `0.05` | Minimum spatial coverage of feature support. |
| `alignment_qc_non_rigid_minimum_nmi_improvement` | `0.0` | Minimum absolute DAPI NMI gain required to select non-rigid output. The default rejects NMI degradation; density, robust-score, Dice, drift, displacement, and Jacobian gates must also pass. |
| `alignment_qc_non_rigid_maximum_p95_displacement_um` | `500.0` | Maximum accepted 95th-percentile displacement. |
| `alignment_qc_non_rigid_maximum_coherent_rotation_degrees` | `0.25` | Maximum global rotation that may be encoded inside the nominally local displacement field. |
| `alignment_qc_non_rigid_maximum_coherent_translation_um` | `25.0` | Maximum global translation that may be encoded inside the nominally local displacement field. |
| `alignment_qc_non_rigid_maximum_density_correlation_degradation` | `0.0` | Maximum allowed loss of smoothed DAPI-density correlation relative to the locked transform. |
| `alignment_qc_non_rigid_maximum_robust_score_degradation` | `0.002` | Maximum allowed loss of the partial-overlap robust objective. |
| `alignment_qc_non_rigid_maximum_tissue_dice_degradation` | `0.01` | Maximum allowed loss of tissue-mask Dice. |

Affine determinant/singular-value/shear gates and non-rigid Jacobian gates are
also configurable in direct `AlignmentConfig` JSON. See
[Section alignment](stages/alignment.md) for the complete transform and QC
contract.

#### Legacy Spateo parameters

The following settings are read only when
`alignment_backend=legacy_spateo`: `alignment_spateo_mode`,
`alignment_dtype`, `alignment_selected_mode`, `alignment_max_iter`,
`alignment_nonrigid_start_iter`, `alignment_beta`, `alignment_lambda_vf`,
`alignment_k`, `alignment_partial_robust_level`, `alignment_allow_flip`,
`alignment_svi_mode`, `alignment_n_sampling`, `alignment_sparse_top_k`,
`alignment_sparse_calculation_mode`, `alignment_use_chunk`,
`alignment_chunk_capacity`, `alignment_use_hvg`, `alignment_n_top_genes`,
`alignment_use_pca`, `alignment_n_pcs`, `alignment_max_alignment_cells`,
`alignment_rbf_neighbors`, `alignment_rbf_smoothing`, and
`alignment_max_nonrigid_anchors`. Its bootstrap retains
`alignment_dynamo_requirement`, `alignment_spateo_requirement`, and
`alignment_anndata_requirement`. `alignment_qc_grid_rows` and
`alignment_qc_grid_cols` are likewise legacy expression-QC settings.

### Squidpy clustering

| Param | Default | Description |
|-------|---------|-------------|
| `clustering_squidpy_drop_control_features` | `true` | Remove blank/negative/control-like features before cell/gene filtering and clustering. |
| `clustering_squidpy_min_counts` | `10` | Minimum counts per cell passed to `scanpy.pp.filter_cells`. |
| `clustering_squidpy_min_cells` | `5` | Minimum cells per gene passed to `scanpy.pp.filter_genes`. |
| `clustering_squidpy_normalize_target_sum` | `null` | Optional target sum for `scanpy.pp.normalize_total`; `null` uses Scanpy's default. |
| `clustering_squidpy_normalize_exclude_highly_expressed` | `false` | Exclude highly expressed genes from Scanpy size-factor calculation. |
| `clustering_squidpy_normalize_max_fraction` | `0.05` | Fraction threshold used when excluding highly expressed genes. |
| `clustering_squidpy_n_pcs` | `60` | Maximum PCs for `scanpy.pp.pca`. |
| `clustering_squidpy_n_neighbors` | `30` | Neighbor count for `scanpy.pp.neighbors`. |
| `clustering_squidpy_leiden_resolution` | `0.5` | Leiden clustering resolution. |
| `clustering_squidpy_umap_min_dist` | `0.3` | Minimum distance parameter for `scanpy.tl.umap`. |
| `clustering_squidpy_umap_spread` | `1.0` | Spread parameter for `scanpy.tl.umap`. |
| `clustering_squidpy_random_seed` | `0` | Seed for PCA/UMAP/Leiden. |
| `clustering_squidpy_spatial_point_size` | `0.5` | Highlight point size for spatial cluster grid plots. |
| `clustering_squidpy_spatial_scatter_point_size` | `2.0` | Point size for regular spatial scatter plots. |
| `clustering_squidpy_figure_dpi` | `180` | DPI for PNG plots. |
| `clustering_squidpy_use_gpu` | Dwight: `true` | Use RAPIDS single-cell acceleration when available. |
| `clustering_squidpy_gpu_conda` | `envs/environment.clustering-gpu.yml` | Dedicated RAPIDS environment used only by `CLUSTERING_SQUIDPY_COMPUTE`. |
| `clustering_squidpy_gpu_container` | `null`; HPC: `site.config` | Dedicated RAPIDS image used only by `CLUSTERING_SQUIDPY_COMPUTE` with Apptainer. Build it from `containers/Dockerfile.clustering-gpu` or override this path. |
| `clustering_squidpy_max_forks` | Dwight: `4` | Maximum concurrent Squidpy clustering tasks. GPU-backed tasks still share the local GPU lock when enabled. |
| `clustering_squidpy_gpu_vram_monitor` | Dwight: `true` | Run a lightweight `nvidia-smi` sampler around each `CLUSTERING_SQUIDPY_COMPUTE` task. |
| `clustering_squidpy_gpu_vram_monitor_interval_seconds` | `2` | Sampling interval for the clustering GPU VRAM monitor. |
| `clustering_squidpy_write_spatialdata_table` | `true` | Add or replace a final clustered AnnData table in each source `latest_spatialdata.zarr`. |
| `clustering_squidpy_hierarchical_enabled` | `true` | Run broad atlas-guided annotation and per-branch subclustering using the species-matched atlas. |
| `clustering_squidpy_broad_leiden_resolution` | `0.2` | Low-resolution Leiden round used for broad atlas annotation. |
| `clustering_squidpy_subcluster_leiden_resolution` | `0.5` | Default Leiden resolution for non-neuron broad-class branches. |
| `clustering_squidpy_subcluster_resolution_overrides` | `[:]` | Optional Nextflow map from broad class or neuron split label to a custom branch Leiden resolution. |
| `clustering_squidpy_neuron_split_leiden_resolution` | `0.15` | Coarse neuron round used before Excitatory/Inhibitory/Other annotation. |
| `clustering_squidpy_neuron_subcluster_leiden_resolution` | `0.5` | Default Leiden resolution for neuron subtype branches. |
| `clustering_squidpy_min_branch_cells` | `50` | Smallest branch/split size that will be reclustered. Smaller groups keep labels but skip PCA/UMAP/Leiden. |
| `clustering_squidpy_broad_reference_atlas` | species-dependent | `whb` for human or `wmb` for mouse. Must agree with `species` when hierarchy is enabled. |
| `clustering_squidpy_broad_marker_lookup_path` | atlas/cache-dependent | WHB or WMB MapMyCells marker lookup used for atlas-guided cluster annotation. |
| `clustering_squidpy_broad_taxonomy_metadata_path` | atlas/cache-dependent | Allen `cluster_annotation_term.csv` used to map marker lookup IDs to atlas labels. |
| `clustering_squidpy_broad_cluster_membership_path` | atlas/cache-dependent | Allen membership metadata used for neuron neurotransmitter split labels. |
| `clustering_squidpy_broad_reference_cache_dir` | `<outdir>/mapmycells_cache` | Cache searched for matching WHB/WMB taxonomy, markers, and reference H5AD gene-symbol metadata. The Dwight profile points this at its shared cache. |
| `clustering_squidpy_broad_auto_download_reference` | `true` | Download missing compact WMB marker, taxonomy, membership, and gene metadata into the reference cache. WHB continues to use configured local inputs. |
| `clustering_squidpy_broad_reference_gene_metadata_paths` | `[]` | Optional reference H5AD files used to bridge panel symbols to species-appropriate Ensembl IDs. |
| `clustering_squidpy_broad_marker_level` | atlas-dependent | `CCN202210140_SUPC` for WHB or `CCN20230722_CLAS` for WMB. |
| `clustering_squidpy_broad_min_marker_overlap` | `3` | Minimum query-panel marker overlap required to score an atlas label. |
| `clustering_squidpy_broad_max_markers_per_label` | `80` | Maximum resolved markers used per atlas label. |
| `clustering_squidpy_broad_score_margin_threshold` | `0.0` | Minimum difference between best and runner-up atlas scores; lower margins become `Mixed/Unknown`. |
| `clustering_squidpy_broad_unknown_label` | `Mixed/Unknown` | Label used when no atlas marker set scores confidently. |

### MENDER spatial domains

| Param | Default | Description |
|-------|---------|-------------|
| `mender_enabled` | `false` | Enable the terminal MENDER stage. |
| `mender_segmentations` | `proseg_hybrid` | One segmentation, a comma-separated subset, or `all`. |
| `mender_cell_state_key` | `hierarchical_cluster` | Required categorical cell-state column; ordinary Leiden is never used as a fallback. |
| `mender_missing_state_policy` | `error` | Reject missing or empty cell states. |
| `mender_nn_mode` | `radius` | MENDER neighbourhood mode. |
| `mender_radius_um` | `20.0` | Radius increment in native micrometres for each scale. |
| `mender_n_scales` | `5` | Number of spatial context scales. |
| `mender_count_rep` | `s` | Per-scale (`s`) rather than accumulated (`a`) state frequencies. |
| `mender_include_self` | `false` | Exclude the central cell so domains are driven by surrounding neighbourhood composition. |
| `mender_clustering_mode` | `resolution` | `resolution` passes a negative Leiden resolution; `target_k` passes a positive domain target. |
| `mender_leiden_resolution` | `0.8` | Fixed layer-focused resolution, passed to MENDER as `-0.8`. |
| `mender_target_k` | `null` | Required integer of at least 2 only in target-K mode. |
| `mender_random_seed` | `666` | MENDER tutorial seed. |
| `mender_run_umap` | `true` | Generate the context embedding. |
| `mender_write_spatialdata_table` | `true` | Import `mender_domain` into the derived clustered SpatialData table. |
| `mender_conda` | `envs/environment.mender.yml` | Old compatible CPU environment used only by compute. |
| `mender_container` | `null`; HPC: `site.config` | CPU-only image built from `containers/Dockerfile.mender`; override for portable Apptainer runs. |
| `mender_compute_max_forks` | Dwight: `2` | At 192 GB per compute task, at most 384 GB is reserved concurrently. |

See [MENDER spatial domains](stages/mender.md) for the data contract, restart
mode, output layout, and CPU container instructions.

### GASTON spatial domains

| Param | Default | Description |
|-------|---------|-------------|
| `gaston_enabled` | `false` | Enable the terminal GASTON stage. |
| `gaston_segmentations` | `proseg_hybrid` | Independent segmentation list or `all`; row-overridable. |
| `gaston_use_gpu` | Dwight: `true` | Train on CUDA. GLM-PCA and postprocessing remain CPU-only. |
| `gaston_n_restarts` | `30` | Independent seeds, numbered `0..n-1`. |
| `gaston_epochs` | `10000` | Neural-network epochs per restart. |
| `gaston_checkpoint_interval` | `500` | Training checkpoint interval. |
| `gaston_hidden_spatial` | `[20,20]` | Hidden widths for the spatial network. |
| `gaston_hidden_expression` | `[20,20]` | Hidden widths for the expression network. |
| `gaston_optimizer` | `adam` | GASTON optimizer. |
| `gaston_glmpca_dimensions` | `20` | GLM-PCA feature count. |
| `gaston_glmpca_penalty` | `1.0` | GLM-PCA penalty. |
| `gaston_glmpca_iterations` | `30` | Initial GLM-PCA iteration budget. Whole-acquisition fits may continue to the library's 1,000-iteration convergence ceiling; failure at that ceiling is explicit. |
| `gaston_domain_mode` | `auto` | Domain count selection mode: `auto` or `fixed`. |
| `gaston_num_domains` | `null` | Direct K override; required when mode is `fixed`. |
| `gaston_min_domains` | `2` | Automatic search lower bound. |
| `gaston_max_domains` | `10` | Automatic search upper bound. |
| `gaston_domain_buckets` | `150` | Buckets used for domain likelihood calculation. |
| `gaston_auto_k_fallback` | `null` | Optional K used only when automatic knee detection finds no knee. Without it, the stage emits diagnostics and fails. |
| `gaston_write_spatialdata_table` | `true` | Merge owned GASTON columns into the existing clustered SpatialData table. |
| `gaston_keep_seed_models` | `false` | Publish every seed model instead of only the selected model. |
| `gaston_keep_checkpoints` | `best` | Published checkpoint policy: `none`, `best`, or `all`. |
| `gaston_max_genes` | `10000` | Maximum eligible non-control panel genes exported from raw counts. |
| `gaston_conda` | `envs/environment.gaston.yml` | Pinned GASTON/GLM-PCA environment used outside the base MerXen environment. |
| `gaston_container` | `$MERXEN_GASTON_CONTAINER` or unset | CUDA-enabled Apptainer image built from `containers/Dockerfile.gaston`; override for another site. |

The Conda environment pins CUDA 11.8 and MKL 2024.0.0 for PyTorch 2.0.1
binary compatibility. Training tasks validate the shared Torch/GASTON runtime
before entering the per-seed failure handler, preventing a broken environment
from being cached as a completed restart.

Domain-selection settings are hashed only by postprocessing. With `-resume`,
changing `gaston_domain_mode` or `gaston_num_domains` reuses completed input
preparation, GLM-PCA, and neural-network restarts.

GASTON runs on whole acquisitions and uses native shape centroids rather than
aligned coordinates or the clustered H5AD's spatial embedding. See
[GASTON spatial domains](stages/gaston.md) for input and model-selection
contracts.

### Spatial gene analysis

| Param | Default | Description |
|-------|---------|-------------|
| `spatial_gene_analysis_drop_control_features` | `true` | Remove blank/negative/control-like genes before autocorrelation. |
| `spatial_gene_analysis_min_counts` | `0` | Optional minimum total counts per cell before analysis. |
| `spatial_gene_analysis_min_cells` | `5` | Minimum cells with a gene detected before calculating metrics. |
| `spatial_gene_analysis_normalize_target_sum` | `null` | Optional target sum for `scanpy.pp.normalize_total`; `null` uses Scanpy's default. |
| `spatial_gene_analysis_normalize_exclude_highly_expressed` | `false` | Exclude highly expressed genes from Scanpy size-factor calculation. |
| `spatial_gene_analysis_normalize_max_fraction` | `0.05` | Fraction threshold used when excluding highly expressed genes. |
| `spatial_gene_analysis_n_neighbors` | `6` | Spatial nearest-neighbor count used by Squidpy's generic-coordinate neighbor graph. |
| `spatial_gene_analysis_top_n` | `10` | Number of highest and lowest genes retained for each metric ranking. |
| `spatial_gene_analysis_spatial_point_size` | `2.0` | Point size for individual spatial gene expression plots. |
| `spatial_gene_analysis_figure_dpi` | `180` | PNG output DPI. |
| `spatial_gene_analysis_max_forks` | Dwight: `4` | Maximum concurrent spatial gene analysis tasks. |

### MECR

| Param | Default | Description |
|-------|---------|-------------|
| `mecr_enabled` | human: `true`; mouse: `false` | Run species-matched whole-brain mutually exclusive co-expression rate analysis after QC. Mouse is opt-in because the complete WMB raw reference is about 151 GB. |
| `mecr_reference_h5ad_paths` | `[]` | Optional complete list of raw reference H5AD shards. WMB auto-download populates all 10Xv2, 10Xv3, and 10X Multiome shards. |
| `mecr_neurons_h5ad_path` | Complete WHB-10Xv3 neuron raw H5AD | Legacy WHB neuronal input used when the generic list is empty. |
| `mecr_nonneurons_h5ad_path` | Complete WHB-10Xv3 non-neuron raw H5AD | Legacy WHB non-neuronal input used when the generic list is empty. |
| `mecr_cell_metadata_path` | Atlas-dependent | Maps raw H5AD cell labels to cluster aliases. |
| `mecr_taxonomy_metadata_path` | Atlas-dependent | Resolves taxonomy node labels. |
| `mecr_cluster_membership_path` | Atlas-dependent | Maps cluster aliases to taxonomy nodes. |
| `mecr_reference_cache_dir` | `<outdir>/mapmycells_cache` | Durable Allen reference cache. The Dwight profile uses `$MERXEN_MAPMYCELLS_CACHE_DIR`. |
| `mecr_auto_download_reference` | `true` | For mouse, download or reuse the complete WMB raw reference and metadata. Downloads are resumable and use four concurrent transfers. |
| `mecr_taxonomy_level` | atlas-dependent | `CCN202210140_SUPC` for WHB or `CCN20230722_CLAS` for WMB. |
| `mecr_gene_symbol_column` | `gene_symbol` | Reference `var` column containing gene symbols. |
| `mecr_target_broad_classes` | atlas-dependent | Seven WHB core classes or six WMB classes: neurons, Astro-Epen, OPC-Oligo, OEC, vascular, and immune/microglia. |
| `mecr_marker_min_target_fraction` | `0.25` | A marker must be detected in strictly more than this fraction of its target class. |
| `mecr_marker_max_other_fraction` | `0.01` | A marker must be detected in strictly less than this fraction of the remaining retained cells. |
| `mecr_normalize_target_sum` | `10000.0` | Full-library per-cell normalization target before `log1p` and Wilcoxon. |
| `mecr_reference_chunk_rows` | `5000` | Reference rows streamed from each raw H5AD at a time. |
| (no param) `reference_mode` | `auto` (`MECR_REFERENCE`); `streaming` (`MECR_REFERENCE_ATERA`) | Config key of the reference task, not a workflow param. `auto` streams the reference when the panel has more than 5,000 non-control genes (`merxen.gene_sets.WHOLE_TRANSCRIPTOME_MIN_GENES`); see [MECR](stages/mecr.md#whole-transcriptome-panels-and-atera-rows). |
| `mecr_wilcoxon_tie_correct` | `true` | Enable tie correction in Scanpy's Python Wilcoxon implementation. |
| `mecr_figure_dpi` | `180` | Pair-rate distribution plot DPI. |
| `mecr_barnyard_top_n_pairs` | `6` | Maximum canonical/high-MECR/high-detection pairs selected for barnyard count plots. Set to `0` to disable them. |
| `mecr_barnyard_max_points` | `50000` | Deterministic maximum plotted cells per platform and barnyard pair for XENIUM and MERSCOPE; exact MECR still uses every cell. ATERA barnyard plots draw every cell as a binned density and ignore it. |
| `mecr_barnyard_random_seed` | `0` | Seed for barnyard display-point downsampling. |
| `mecr_barnyard_log1p` | `false` | Plot barnyard axes in natural count space by default. Set to `true` for `log1p`-transformed display coordinates. |
| `mecr_max_forks` | Dwight: `4` | Maximum concurrent branch-scoring tasks. Each reference task (`MECR_REFERENCE`, `MECR_REFERENCE_ATERA`) always has one fork. |

The reference task uses the union of genes in all selected spatial panels,
runs once, and is shared across all samples and segmentation branches. See
[Mutually exclusive co-expression rate](stages/mecr.md) for the method.

### MapMyCells

| Param | Default | Description |
|-------|---------|-------------|
| `mapmycells_reference_mode` | species-dependent | Human: `both`; mouse: `whole_brain`. May be overridden with `whole_brain`, `region`, or `both`. |
| `mapmycells_reference_atlas` | species-dependent | Human: Whole Human Brain (`whb`); mouse: Yao 2023 Whole Mouse Brain (`wmb`). |
| `mapmycells_query_species` | `species` | Query species. Human-to-WMB mapping enables Allen ortholog mapping; mouse queries require WMB. |
| `mapmycells_auto_download_references` | `true` | Download missing published stats, markers, and the WMB gene-mapper DB into the durable cache. |
| `mapmycells_marker_lookup_path` | `null` | Optional explicit marker JSON. When unset, download the atlas-appropriate Allen asset. |
| `mapmycells_precomputed_stats_path` | `null` | Optional explicit stats H5. When unset, download the atlas-appropriate Allen asset. |
| `mapmycells_gene_mapping_db_path` | `null` | Optional `mmc_gene_mapper` SQLite DB. Human-to-WMB runs download it when automatic downloads are enabled. |
| `mapmycells_region_name` | species-dependent | Human: `frontal_a44_a45_a46_a32_acc`; mouse: `region`. Short safe name used in region output directories and annotation prefixes. |
| `mapmycells_region_labels` | species-dependent | Human defaults to the four frontal WHB labels. Mouse defaults empty and requires explicit WMB `region_of_interest_acronym` values for region mode. |
| `mapmycells_region_cache_dir` | `<outdir>/mapmycells_cache` | Durable cache for Allen WHB/WMB downloads, the gene mapper, and generated region reference files. The Dwight profile overrides this with `$MERXEN_MAPMYCELLS_CACHE_DIR`. |
| `mapmycells_region_min_cells_per_leaf` | `10` | Drop region taxonomy leaf aliases with fewer cells than this before precomputing stats. |
| `mapmycells_region_force_rebuild` | `false` | Build a new region reference directory even if a matching cached build exists. Earlier builds are never deleted; see [MapMyCells region reference cache](stages/mapmycells.md#region-reference-cache). |
| `mapmycells_region_query_markers_n_per_utility` | `10` | Marker count target passed to Allen's `QueryMarkerRunner` for the region reference. |
| `mapmycells_drop_level` | `null` | Optional taxonomy level to drop before mapping. |
| `mapmycells_normalization` | `raw` | Query normalization passed to MapMyCells. |
| `mapmycells_bootstrap_factor` | `0.9` | Marker downsampling factor for bootstrapping; default keeps the historical spatial-data setting. |
| `mapmycells_bootstrap_iteration` | `100` | Number of bootstrap iterations. |
| `mapmycells_n_processors` | `4` (Dwight: `8`) | Number of worker processes passed to MapMyCells and to the region reference builders. |
| `mapmycells_chunk_size` | `null` | Optional cells-per-worker chunk size. |
| `mapmycells_rng_seed` | `null` | Optional mapper random seed. |
| `mapmycells_max_gb` | `null` | Optional memory budget for H5AD conversion. |
| `mapmycells_tmp_dir` | `null` | Optional fast temporary directory for mapper scratch data. |
| `mapmycells_cloud_safe` | `false` | Passed to MapMyCells `cloud_safe`. |
| `mapmycells_flatten` | `false` | Flatten taxonomy and map directly to leaf nodes. |
| `mapmycells_verbose_csv` | `false` | Include verbose confidence columns when supported by the mapper. |
| `mapmycells_plots_only` | `false` | Reuse existing mapper CSV/extended JSON outputs in published `mapmycells_out/` and regenerate only the annotated H5AD and plots. |
| `mapmycells_query_layer` | `counts` | AnnData layer copied into `X` before mapping. Use `null` to keep current `X`. |
| `mapmycells_gene_id_column` | `ensembl_id` | `var` column used as query gene identifiers. Human `ENSG` and mouse `ENSMUSG` IDs are preserved; missing mouse IDs can be recovered from WMB metadata or the gene-mapper DB. |
| `mapmycells_obs_id_column` | `null` | Optional `obs` column used as cell identifiers for the query H5AD. |
| `annotation_gene_id_fallback_csv` | `null`; Dwight: WHB `WHB-10Xv3-Nonneurons-raw.h5ad` on SSD1 | Local symbol-to-Ensembl table (Allen `gene.csv` layout, or a reference `.h5ad` whose `var` index holds the IDs) used only when preparing the MapMyCells query, for features still lacking an ID after the `var` column and the cached reference metadata. Applied only when `mapmycells_gene_id_column` is `ensembl_id`, and only IDs of the query species are used (a table with none, such as the human Dwight default in a mouse run, is skipped and recorded as `gene_id_fallback_ignored`); nothing is downloaded. Preflight checks that the file exists. Recovered and unresolved genes are listed in `<sample_id>_mapmycells_query_gene_ids.json` and the pair manifest. Legacy clustering annotation is unaffected. Set to `null` to disable. |

### Reference-based annotation (in development)

These params drive the reference-bundle, mapping and resolving processes of
the new annotation ([Reference-based annotation](stages/annotation.md)). They
are read only by `--annotation_prepare_only` runs and by `map_first` runs;
legacy runs ignore them. Defaults are in `workflows/conf/annotation.config`,
the dwight values in `workflows/conf/dwight.annotation.config`.

| Param | Default | Description |
|-------|---------|-------------|
| `clustering_squidpy_mode_human`, `clustering_squidpy_mode_mouse` | `map_first`; `map_first` | Clustering mode per species: `legacy` or `map_first` ([Map-first clustering runs](stages/annotation.md#map-first-clustering-runs-m5)). Human flipped to `map_first` at M8 (pre-registration §20), mouse at M9 (gate M, §25); `legacy` is deprecated for both and warns. A samplesheet row's `clustering_squidpy_mode` column overrides these for that row. |
| `clustering_squidpy_mode` | `null` | Explicit mode for both species; overrides the species params (a row's `clustering_squidpy_mode` column overrides it in turn). |
| `clustering_squidpy_table_key_suffix` | `null` | Clustered table-key suffix of a `map_first` run: `null` means `mapfirst` while the species has not flipped (`""` after), so the legacy clustered table is never overwritten; an empty suffix before the flip is refused. Legacy runs always write the unsuffixed key. |
| `mender_unassigned_state_policy` | `exclude_from_features` | MENDER policy of `map_first` tables (plan §4.9): unassigned cells (`Mixed/Unknown`, `*/unresolved`) stay spatial nodes but add no neighbourhood state. Recorded in the clustered table, which MENDER applies; legacy tables keep `state`. |
| `annotation_hippocampal_resources` | `null` | Local resource manifest for the full 18,049-gene human hippocampal ATERA profile. Requires explicit `anatomical_region=hippocampus`; validates frozen SEA-AD/WHB artifacts, policies and reused-diagnostic qualifications. Writes separate `rcahippocampal` tables; see the [AT-11 plan](plans/atera-celltype-annotation-plan.md#explicit-whole-panel-workflow). |
| `annotation_prepare_only` | `false` | Build the reference bundles of `annotation_panel_genes_path` for every row and segmentation, and run no pipeline stage. |
| `annotation_panel_genes_path` | `null` | Declared panel of a prepare-only run (any gene list `merxen annotation-panel --panel-genes-path` reads). A human gene list of the seeded set-a family also gets its curated set c. |
| `annotation_human_references`, `annotation_mouse_references` | `whb_frontal_supc_clus,seaad_mr_panel`; `wmb_panel,wmb_region_share` | Reference ids per species. |
| `annotation_reference_store` | `null` (`<outdir>/annotation_references`); Dwight: `$MERXEN_REFERENCE_STORE` | Store root. Bundles are added, never modified or deleted; finished bundles are read-only. |
| `annotation_reference_store_large` | `null` (the main store); Dwight: `$MERXEN_REFERENCE_STORE_LARGE` | Store of bundles on panels above 1,000 genes, which keep their reference markers ([Annotation](stages/annotation.md#large-panels-m3b)). |
| `annotation_prep_large_memory` | `64 GB` | `ANNOTATE_REFERENCE_PREP` memory for panels above 1,000 genes (24 h instead of 8 h). Set from the M3b 5K measurement (OD-E8): the WMB marker steps of the Xenium Prime 5K Mouse panel peaked at 37.7 GB with the prefilter and 27.2 GB without it (the default) at 8 processes and `--max-gb 40`; + 30% = 49 GB ([Annotation](stages/annotation.md#large-panels-m3b)). A large WMB panel whose predicted query-marker peak + 30% exceeds the reserve is refused: raise this value. The per-parent marker prefilter has no pipeline parameter; it is set only through `--annotation-config` (`panel.large_panel_marker_prefilter`, `panel.large_panel_prefilter_cap`) of the standalone `annotation-reference-prep` and `annotation-panel-simulate`. |
| `annotation_auto_download` | `true` | Fetch missing pinned files (SEA-AD Multiregion, the MERFISH CCF metadata) into `<annotation_reference_store>/.downloads`, verified by size and sha256. |
| `annotation_ctm_version` | `1.7.2` | `cell_type_mapper` version PREP and MAP require (each task checks it before running). |
| `annotation_resolvability` | `true` | Resolvability self-map (M3b): PREP simulates held-out reference cells on the panel and writes the resolvability tables into the WHB, SEA-AD and WMB bundles ([Annotation](stages/annotation.md#resolvability-self-map-m3b)). While true, `wmb_panel` needs `annotation_wmb_selfmap_test_cells_path`, and the WHB and SEA-AD bundles need `annotation_whb_region_precompute_source`, `annotation_whb_h5ad_dir` and `annotation_whb_metadata_dir` (the held-out test set; the preflight checks all three). The self-map recipe enters `build_hash`; the RESOLVE-time decision settings do not. |
| `annotation_xplat_sensitivity`, `annotation_xplat_sensitivity_segmentations` | `geneset_c`; `proseg_hybrid` | Whether same-panel human pairs get a set-c bundle, and on which segmentations. |
| `annotation_panel_mode` | `auto` | `auto` (intersection when the two platform panels have Jaccard ≥ 0.9, else `per_platform`; always `per_platform` when exactly one declared panel is refused, so the valid platform keeps its panel), `intersection` or `per_platform`. |
| `annotation_human_gene_table`, `annotation_mouse_gene_table` | `null`; Dwight: the WHB-10Xv3 `var` (`WHB-10Xv3-Nonneurons-raw.h5ad`, still on SSD1) and the WMB-10X `gene.csv` (20241115; the md5-checked copy under `$MERXEN_ABC_ATLAS_DIR/metadata/WMB-10X/20241115/`) | Local gene tables (Allen `gene.csv` layout or a reference `.h5ad` whose `var` index holds the IDs; nothing is downloaded). The run species' table is the symbol fallback and the release-drift reference of the gene-ID resolver (else `annotation_gene_id_fallback_csv`); both feed the exact-case species test, which refuses a mouse panel run as human and vice versa ([Annotation](stages/annotation.md#declared-panels-gene-ids-and-controls-m3b)). Preflight checks that set files exist. |
| `annotation_gene_alias_table`, `annotation_gene_id_overrides_csv` | `null` | Optional local HGNC / MGI alias table (previous and alias symbols; only single-target aliases resolve) and extra curated overrides (`symbol`, `ensembl_id`, `reason`, optional `species`) on top of the packaged `gene_id_overrides_<species>.csv`. |
| `annotation_whb_region_precompute_source` | `null`; Dwight: the SSD1 frontal region reference | WHB frontal region precompute (directory or `precomputed_stats.h5`), copied into each WHB bundle. |
| `annotation_whb_hippocampal_region_precompute_source` | `null` | WHB hippocampal-formation region reference directory (20 ROIs) of the provisional `whb_hippocampal_supc_clus` primary; required when that reference is listed. In a launch with `annotation_human_region = hippocampus` it is also `seaad_mr_panel`'s held-out self-map source ([Hippocampal-formation runs](stages/annotation.md#hippocampal-formation-runs-provisional)). |
| `annotation_whb_h5ad_dir`, `annotation_whb_metadata_dir` | `null`; Dwight: the SSD1 ABC WHB cache | Inputs to rebuild the region precompute when no source precompute is given, and the held-out resolvability test set's raw h5ads, taxonomy tables and WHB cell metadata (the other-region non-neuronal test cells; WHB and SEA-AD bundles) while `annotation_resolvability` is true. |
| `annotation_seaad_precomputed_stats_path`, `annotation_seaad_metadata_dir` | `null` | Local SEA-AD Multiregion files; unset, they come from the pinned download cache. |
| `annotation_wmb_h5ad_dir` | `null`; Dwight: `$MERXEN_ABC_ATLAS_DIR/expression_matrices/WMB-10Xv3/20230630` | Directory of `WMB-10Xv3-*-raw.h5ad`; only those files enter `build_hash`. |
| `annotation_wmb_metadata_dir` | `null`; Dwight: `$MERXEN_ABC_ATLAS_DIR/metadata` | WMB-10X cell metadata and the WMB taxonomy tables. |
| `annotation_wmb_mapping_stats_path` | `null`; Dwight: the Allen `precomputed_stats_ABC_revision_230821.h5` | Allen WMB means, copied as the mapping precompute. |
| `annotation_wmb_selfmap_test_cells_path` | `null`; Dwight: `$MERXEN_WMB_SELFMAP_TEST_CELLS`, a byte-identical copy of `research/selfmap/truth.csv` of the evidence archive | The 11,913 self-map test cells kept out of the marker training cells. A copy matching the pinned sha256 is seeded into `<store>/.downloads/local/wmb_selfmap/`, and bundles hash that copy. Required while `annotation_resolvability` is true. |
| `annotation_wmb_marker_gene_universe_path` | `null` | Override of the `wmb_panel` marker gene universe. Unset, a panel inside the validated MS1 ∪ MS2 union (899 genes) uses that union and any other panel its own genes. |
| `annotation_wmb_max_cells_per_cluster` | `50` | Marker training cells per WMB cluster. |
| `annotation_merfish_ccf_metadata_path` | `null`; Dwight: the verified `cell_metadata_with_parcellation_annotation.csv` under `$MERXEN_ABC_ATLAS_DIR/metadata/MERFISH-C57BL6J-638850-CCF/20231215/views/` | Local MERFISH-C57BL6J-638850-CCF cell metadata; unset, it comes from the pinned download cache. |
| `annotation_prep_max_forks` | Dwight: `1` | Concurrent `ANNOTATE_REFERENCE_PREP` tasks. |
| `annotation_max_forks` | `2` (applied on Dwight) | Concurrent `CLUSTERING_SQUIDPY_ANNOTATE_MAP` tasks (6 CPUs, 4 for a mouse section, and 24 GB each, 48 GB above 1,000 panel genes). The CPUs are the MapMyCells processes; mouse maps with 4, the count gate M measured (pre-registration §25.1). |
| `annotation_resolve_max_forks` | Dwight: `4` | Concurrent `CLUSTERING_SQUIDPY_ANNOTATE_RESOLVE` tasks (2 CPUs and 16 GB each, 32 GB above 1,000 panel genes; about a minute per pair × segmentation). |
| `annotation_allow_single_method` | `false` | Human degraded mode: in the WHB-only mode (no usable SEA-AD run), let WHB decide alone below 60 counts, recorded in the provenance (otherwise those cells get status `single_method`; plan §5.3). Only RESOLVE reads it, so changing it re-runs `CLUSTERING_SQUIDPY_ANNOTATE_RESOLVE` alone under `-resume`, never MAP. |
| `annotation_marker_consistency_broad_only` | `null` (0.70) | Human: marker consistency of confident broad calls below which the dataset gate is capped at `broad_only` (the human marker referee, [Annotation](stages/annotation.md)). Advisory since label table version 2: the cap lowers `qc_dataset_level` / `qc_dataset_max_level` and the `*_strict` columns, never a label. `0` never caps; the warning below 0.75 stays. Only RESOLVE reads it, so changing it re-runs `CLUSTERING_SQUIDPY_ANNOTATE_RESOLVE` and later tasks under `-resume`, never MAP. Unset, RESOLVE's config is unchanged. |
| `annotation_allow_fine_levels` | `false` | Report-only fine levels (OD-E4): the WHB cluster (human) or WMB supertype (mouse) columns `ct_cluster_*` / `ct_supertype_*` in the label table, emitted only where resolvability validates them; never a hierarchy leaf. PREP's fine-level seed check reads it too, so it is in the shared annotation config. |
| `annotation_human_region` | `frontal_cortex` | Human anatomical region (also the samplesheet column `anatomical_region`): which WHB superclusters are region-plausible (`flag_implausible`, H2). Only `frontal_cortex` is validated. `hippocampus` is accepted as a provisional region for non-ATERA `map_first` rows, with `annotation_human_references whb_hippocampal_supc_clus,seaad_mr_panel` (neutral plausibility: only the sinks are flagged); the region is run-level, so every human `map_first` row of a launch must have the run's region. Any other value is refused (plan §8.9, OD-C7). |
| `annotation_human_microglia_flag` | `false` | Human microglial spill-over flag (OD-C5: off; RESOLVE writes `flag_microglial_spillover` as null with the reason in the provenance). Not wired yet. |
| `annotation_mouse_section_regions`, `annotation_mouse_lkloc` | `auto`; `false` | Mouse region inference and pruning (`auto`, `none` or `;`-separated CCF divisions; also the samplesheet column `mouse_section_regions`, which wins once M5 wires it; [Mouse region step](stages/annotation.md#mouse-region-step-m6)) and the optional mouse glial second opinion (report only; not wired yet). Coronal sections only (AP 2.4–10.4 mm); give a sagittal, OB- or CB-dominated section an explicit list or `none`. The mouse RESOLVE rules, gate and flags have no pipeline params (below). |
| `annotation_calibration_holdout_donor` | `auto` | The held-out WHB donor of the resolvability test set (`auto` = H19.30.002); v1.1 calibration uses it too. |
| `annotation_report_enabled`, `annotation_report_max_forks` | `true`; Dwight: `2` | `ANNOTATION_REPORT` (M7): the annotation QC report of each map_first pair × segmentation (`false`: no report); at most this many at a time on the-dwight. |
| `annotation_mode_mapmycells_stage` | `null` | The legacy `mapmycells` stage in `map_first` rows: `null` means `skip` for a species that has flipped (both, since M9) and `legacy` otherwise; set `legacy` or `skip` to choose. |
| `annotation_reuse_published` | `true` | MAP copies a run from the published `<pair>/<seg>/annotation_map/annotation_map_out/map_manifest.json` instead of re-mapping when its query fingerprint, `build_hash`, engine parameters and ctm version are unchanged (Dwight prunes work directories, so `-resume` alone cannot). |
| `annotation_keep_extended_json` | `false` | Keep each MapMyCells extended JSON, gzipped, next to its tidy parquet (by default it is parsed and deleted). |

#### Dwight reference sources and the SSD1 launch guard

SSD1 (`$MERXEN_SSD1_ROOT`) is failing: most of the reference bundles and
sources stored there no longer match their recorded hashes, and the store's
reuse check compares only the size of files above 64 MB. The Dwight mouse
sources therefore default (as set in the private `dwight.site.config`) to the
verified ABC Atlas download under `$MERXEN_REFERENCES_DIR`
(`annotation_wmb_h5ad_dir`, `annotation_wmb_metadata_dir`,
`annotation_merfish_ccf_metadata_path`, `annotation_mouse_gene_table`,
`annotation_wmb_selfmap_test_cells_path`; the strings of the MS2 `map_first`
run, because `build_hash` covers the resolved source paths). Both reference
stores (`annotation_reference_store` and `annotation_reference_store_large`)
default to `$MERXEN_STORAGE_ROOT`, so a launch does not pass them. The store
has no human bundles yet: a human run finds none and rebuilds from the human
sources, which the guard refuses until they move. Still on SSD1 by default,
until the human sources are re-downloaded: `annotation_whb_*`, the legacy
`mecr_*`, `mapmycells_*` and `clustering_squidpy_*` sources, and the human gene
table (only its `var` index is read).

`scripts/annotation_dev/launch_guard.sh` refuses a launch whose resolved
configuration reads from SSD1. Give it the arguments of the `nextflow run`
call; it runs `nextflow config` (with the caller's environment, so the site
configs the launch will include are included, and it reports which), applies
the launch's `--param` overrides and exits 1 if any value still contains the
refused prefix, before any task starts. The prefix is `MERXEN_REFUSED_PATH_PREFIX`
and the one allow-listed human gene table is `MERXEN_HUMAN_GENE_TABLE`, both read
from the `.env` that `MERXEN_ENV_FILE` names (else the checkout's own; the
environment wins over the file), or `LAUNCH_GUARD_PREFIX` / `LAUNCH_GUARD_HUMAN_GENE_TABLE`;
`LAUNCH_GUARD_PREFIX=none` switches the guard off. Other exceptions are the
values or params named in `LAUNCH_GUARD_ALLOW` and `LAUNCH_GUARD_ALLOW_KEYS`,
and, for `--species mouse`, the human WHB and SEA-AD source params. A site
variable that names a missing file is an error (exit 2). `scripts/annotation_dev/run_template.sh`
is a launch script that calls it: it reads `MERXEN_ENV_FILE`, exports the
alias and site-config variables to the launch, and lets a variable the operator
exported (for example `MERXEN_DWIGHT_SITE_CONFIG=none`) win over the file.

#### Annotation config fields of milestone M3c (`--annotation-config`)

The standalone commands (`annotation-reference-prep`, `annotation-panel-simulate`,
`annotate`) read an `AnnotationConfig` JSON (`merxen.annotation.config`); these
fields were added by milestone M3c (plan §3.7, §8.3 "Resolvability version 7",
§8.8). They have no Nextflow parameter yet. The version-7 simulation inputs
(members, assets, chemistry, grid, top-up rule) enter a version-7 bundle's
`build_hash`; the decision settings are recorded, not hashed.

| Field | Default | Description |
|-------|---------|-------------|
| `resolvability.version` | `auto` | `auto`: 6 for the families of `validated_panels.csv` and `resolvability_v6_pins.csv`, 7 for every other family. `6` forces version 6; forcing `7` on a version-6 family is refused (use `annotation-panel-simulate --resolvability-version 7` for the diagnostic). |
| `resolvability.ensemble_r1_seeds`, `resolvability.ensemble_r3_seeds` | `null`, `null` | Seeds of the `R1_contam_HO` and `R3_measured_HO` emission members. `null`: eight members (amendment of 2026-09-29, pre-registration §22.3), R1 `[0, 6, 7, 8, 9, 10]` + R3 `[2, 3]` where the species x chemistry has a measured factor table, else R1 `[0, 6, ..., 12]` (seed 0 is the pre-registered draw; stage D used R1 `[0, 1, 2]` + R3 `[0]`). |
| `resolvability.ensemble_spread_floor`, `resolvability.ensemble_spread_se_multiplier`, `resolvability.ensemble_member_min_confident` | `0.03`, `3.5`, `10` | The E2 spread rule: member precisions within max(floor, multiplier x SE), each member with at least this many check-half confident calls. |
| `resolvability.ensemble_spread_wilson_margin_se` | `1.0` | The spread route of E2 also needs the pooled Wilson bound to clear target - 0.02 by this many standard errors `sqrt(p (1 - p) / n_eff)` of the pooled precision (amendment of 2026-09-29); the unanimous route needs none. Bundles built before the amendment record no margin and re-derive with 0. |
| `resolvability.saturated_bp_share` | `0.90` | A tested set without a local threshold whose fit-half calls are more than this share at bp = 1 is judged at the 0.99 cap. |
| `resolvability.monotone_depth`, `resolvability.nonneuronal_monotone_max_depth` | `true`, `1000` | The monotone fill of deeper bins, never for non-neuronal classes at or above this depth. |
| `resolvability.topup_min_class_test_cells` | `200` | Classes of the leaf's parent level with fewer test cells are topped up before mapping (`0` turns the top-up off). |
| `resolvability.r3_table_rule`, `resolvability.r3_residual_sd_log2` | `restricted`, `0.20` | The `R3_measured_HO` table rule (`all_measured` only for the D3 regression) and its residual SD. |
| `resolvability.neighbour_structured_spill` | `false` | Experimental and not implemented (user decision 7); `true` is refused. |
| `panel.panel_chemistry` | `auto` | `auto` (MERSCOPE -> `merscope`; a Xenium panel with Jaccard >= 0.95 to a pinned Prime list -> `xenium_prime`; else unknown), or a declared `xenium_prime`, `xenium_v1`, `merscope`. Only `xenium_prime` mouse has a measured factor table (the R3 member). |
| `real_qc.enabled` | `true` | Run the downgrade-only real-data QC in RESOLVE (plan §8.8; since label table version 2 its effects reach only the advisory dataset level and the `*_strict` columns): human (M13) and mouse (M13b C22, warn-only: it records the mouse gate's G1-G5 and the other checks and changes no gate, label or trust). `false` gives the QC-free run that pre-registration NR1 compares with (`real_qc.downgrade_only_violations`): no check runs, nothing is lowered, and each sample's `real_qc` summary block says the QC is disabled. |
| `real_qc.marker_consistency_warn`, `real_qc.marker_consistency_broad_only` | `null` (human 0.75, mouse 0.80), `0.70` | Marker referee (human, §8.8): a warning below the first; below the second the advisory dataset gate is capped at `broad_only` (trust and margins unchanged; the labels are kept, the strict view applies the cap). Mouse G2 keeps its own threshold in the mouse gate. |
| `real_qc.paired_broad_jsd_warn` | `0.20` | Paired concordance: above this soft broad JSD on the shared-tissue mask (point estimate) the pair's supercluster-level cross-platform statistics are restricted (`pair.cross_platform` capped at `broad_only`, reason `real_qc:paired_concordance`; advisory since label table version 2: the statistics are computed and tagged). `not_applicable` for an unpaired section. |
| `real_qc.uninformative_strata_warn_frac` | `0.5` | Flag rates: warn when more than this share of a dataset's (class x platform) strata are uninformative under H16's 15% marking. |
| `real_qc.prefilter_spotcheck_min_agreement` | `0.95` | 5K prefilter spot check: an emitted level whose prefiltered vs unfiltered lookup agreement is below this is withheld for the dataset (`qc_dataset_max_level` above it, `not_resolvable` in the strict view). RESOLVE has no spot-check input yet, so the check is `not_evaluable` on a prefiltered bundle and `not_applicable` otherwise. |
| `real_qc.coverage_warn_margin`, `real_qc.coverage_min_cells` | `0.10`, `200` | Per-class real vs simulated coverage: warn per (level, called class) with at least this many cells when the real confident share is below the class-depth prediction at the dataset's own per-class depth by more than the margin (user decision 4; warning only, never an offset). Keep `coverage_min_cells` at 100 or more: a class with fewer cells takes the label-free depth histogram for its prediction (`real_qc.CLASS_DEPTH_MIN_CLASS_CELLS`), which should not decide a warning. |
| `real_qc.factor_remeasure_min_r` | `0.9` | First in-house dataset of a family with a measured factor table: warn (and recommend a PREP re-run with the in-house table as a new asset) when the re-measured factors correlate below this with the stored table on the informative genes. |
| `real_qc.nonneuronal_high_depth_counts` | `1000` | Non-neuronal cells at or above this depth in `nonneuronal_high_depth` bins get the report-only `flag_nonneuronal_high_depth` (RESOLVE, version-7 bundles). |
| `real_qc.genes_per_count_gap_warn` | `0.45` | Gene-complexity warning: native cells carry more than this share more genes than simulated cells at matched depth; the warning says simulated coverage predictions are unreliable for the dataset. |
| `real_qc.gene_complexity_matching` | `interpolated` | Which simulated cells a native depth bin is compared with in the gene-complexity check: `interpolated` (inside the grid, each test cell's simulated genes interpolated, linearly in log depth, between the bin's edges to the bin's native median total; the open top bin at its lower edge; the user's ruling of 2026-10-07, pre-registration §23.19) or `lower_edge` (the simulated cells at the bin's lower edge, which shows a gap where there is none, because native cells in a bin carry more counts than its lower edge). |
| `real_qc.seeded_families_warn_only_until_gate` | `{"human": "pending", "mouse": "pending"}` | Per species, whether its gate (human H, mouse M) has merged. While `pending`, the checks `real_qc` adds (marker referee, paired concordance, flag rates, gene complexity, prefilter spot check) only warn on the seeded real-data families of that species. A gate counts as merged only after its acceptance-gate PR into `main`. The earlier bool still loads (`true`: both pending; `false`: both merged). Mouse RESOLVE ignores the `mouse` entry: its QC is warn-only for every family (M13b C22), because applying mouse QC effects is not wired, so `"mouse": "merged"` changes nothing. |
| `real_qc.marker_referee_min_group_markers`, `real_qc.marker_referee_min_marker_units`, `real_qc.marker_referee_min_marker_share`, `real_qc.marker_referee_min_pseudo_confident` | `3`, `1.5`, `0.6`, `200` | Human marker referee (mouse G2's values): broad classes with fewer derived markers are left out (fewer than 2 classes left: `not_evaluable`); a marker pseudo-label needs this many units and this share of the summed units; the statistic needs this many scored cells (pseudo-labelled table cells with a confident `ct_broad`). Mouse G2 reads `mouse_gate.g2_*`. |
| `real_qc.marker_referee_comparator` | `node` | How the human referee derives its per-panel marker sets from the WHB profiles with the specificity rule: `node` (mouse G2's rule: each broad class's mean supercluster profile against every other supercluster; the M13 C13 specification, `not_evaluable` on every set a sample) or `class` (the broad-class profile, the `n_cells`-weighted mean of its superclusters' `expected_fraction`, against the other broad classes; not `flags.class_profiles`, which weights `mean_cpm`). A family listed in `real_qc.marker_referee_comparator_by_family` takes its own. |
| `real_qc.marker_referee_comparator_by_family` | `{"human_merscope_aa25d5a241d0": "class"}` | The referee comparator of each family the user ruled on, by the panel's family id. The user's ruling of 2026-10-07 (pre-registration §23.18, §23.19, C1 (b)) decides the referee for the new-panel human MERSCOPE family only: it takes `class`, with the 0.75 / 0.70 thresholds unchanged. Every other family, the seeded set a sections included, keeps `real_qc.marker_referee_comparator`. The outcome's settings record the comparator and the family it was ruled for (`comparator_family`). |
| `real_qc.registration_g1_effect` | `warning` | What human registration G1's fail rule (the segmentation registration check's density ratio below `mouse_gate.g1_density_ratio_fail` 1.5 or shift above `mouse_gate.g1_shift_fail_um` 5 µm) does: `warning` (warn-only; the default again since 2026-11-24, after a sparse section with no shift tripped the ratio and lost every label) or `gate_failed` (the advisory dataset gate fails, and with it the strict view, as plan §8.8 registers; the default from the user's ruling of 2026-10-07, pre-registration §23.19, until then). The warning rule (density ratio below `mouse_gate.g1_density_ratio_warn` 2.0) is a warning under either setting. |

The `real_qc` checks are implemented in `merxen.annotation.real_qc`. RESOLVE
reads `real_qc.nonneuronal_high_depth_counts` for version-7 bundles (the M3c
follow-up); `real_qc.real_data_qc` reads the other fields, and human RESOLVE
runs it on every sample (M13; see
[Real-data QC in RESOLVE](stages/annotation.md#real-data-qc-in-resolve-m13)).
Mouse RESOLVE runs it warn-only (M13b C22; see
[Mouse real-data QC in RESOLVE](stages/annotation.md#mouse-real-data-qc-in-resolve-m13b-warn-only)).
None raises a trust state, a gate level or an emission, and since label
table version 2 none removes a label: their effects reach the advisory
dataset level (`qc_dataset_level`, `qc_dataset_max_level`,
`qc_dataset_warnings`) and the `*_strict` columns only
([The dataset gate](annotation-overview.md#the-dataset-gate)).

#### Gate-P settings (`--annotation-config`, M13)

Gate P (`annotation-panel-simulate --gate-p`, `scripts/acceptance/new_panel.py`;
[Gate P](stages/annotation.md#gate-p-simulation-based-validation-of-a-panel-family-m13))
reads these `resolvability` fields of the `AnnotationConfig` JSON. They have
no Nextflow parameter: gate P is a standalone acceptance programme, never a
pipeline stage. The thresholds are the pre-registered values of plan §3.7
and §14 (pre-registration §23.9); the criteria revision of §23.21 changed how
some criteria are read, not a threshold. Changing one is a rule change that
needs its own PR, a loosening needs the user's written approval, and the
dry run of the species is re-run under the changed rule before any family is
scored.

| Field | Default | Description |
|-------|---------|-------------|
| `resolvability.gate_p_seeds` | `[0, 1]` | MapMyCells mapping seeds of the replicates (D6). Seed 1 re-maps seed 0's simulated cells. The list must hold 0 and another seed. |
| `resolvability.gate_p_human_donors` | `["H19.30.002", "H19.30.001", "H18.30.002"]` | The frontal WHB donors: the held-out donor of the production test set (scored on its check half) and the two leave-one-donor-out donors. They must be distinct frontal donors of the held-out bundle, at least two, with the default held-out donor among them. |
| `resolvability.gate_p_min_confident_n`, `resolvability.gate_p_replicate_min_confident_n` | `200`, `100` | Confident held-out calls a pooled tested set needs (NP3–NP7), and a replicate needs for NP4's floor and range. |
| `resolvability.gate_p_class_min_test_cells` | `700` | Pooled test cells a class needs to enter C_P (which must hold ≥ 90% of a level's test cells). |
| `resolvability.gate_p_spread_se_multiplier` | `3.5` | NP4's replicate range limit max(0.03, multiplier × SE). |
| `resolvability.gate_p_min_coverage` | `0.30` | Coverage NP3 requires of each tested set. |
| `resolvability.gate_p_stress.spill_fraction`, `.gene_efficiency_sigma`, `.platform_factor_cap_log2` | `0.35`, `1.0`, `2.0` | NP6's stress members: foreign-class spill, LogNormal(0, sigma) efficiency, and the cap on the cross-platform offsets (log2). |
| `resolvability.weight_min_type_cells`, `resolvability.weight_trim_factor` | `20`, `10.0` | Shared with RESOLVE's composition reweighting. In NP3 and NP6's weighted rows a truth type with fewer test cells in the set's scope takes its truth class's weight, and each call's weight is capped at this multiple of the set's median positive weight. Kept by the user's ruling A2 (a) of 2026-10-07 (a loosening approved in writing, pre-registration §23.19); since revision R1 (§23.21) the weights are read on the test cells of the set's scope (`gate_p.np3_test_cell_weights`). |
| `resolvability.holdout_other_region_donor_only` | `false` | Set only by gate P on its leave-one-donor-out builds (D2 (d)): the held-out test set draws its other-region top-up from the held-out donor only. It enters that bundle's `build_hash` only when set, so every production bundle is unchanged. |
| `resolvability.gate_p_mouse_test_draws` | `2` | Disjoint WMB test draws of the mouse path (plan §14 NP4: "the two disjoint test draws"). Gate P's mouse path scores draw 1 (the production self-map's test set, on its check half) and draw 2 and refuses any other value. |
| `resolvability.gate_p_wmb_draw` | `1` | The WMB test draw a `wmb_selfmap_testset` build makes: `1` is the production self-map's test set, `2` gate P's second disjoint draw (M13b C20a; `reference.wmb_second_draw`, built by `scripts/annotation/build_wmb_draw2.py`). Draw 2 holds the self-map list's design (≤ 10 cells per supertype plus the non-neuronal extra per supertype) on cells that are neither marker-training, self-map-list nor draw-1 cells, then tops each class up to `gate_p_class_min_test_cells` pooled with draw 1's check half, taking at most `gate_p_topup_max_cluster_frac` (0.05) of any cluster's 10Xv3 cells; it records the availability per class. The draw-2 rule enters the test set's `build_hash` only when set, so every production bundle is unchanged; `wmb_panel` refuses draw 2. (`gate_p_topup_max_cluster_frac` is also read by the version-7 mouse class top-up of PREP.) |

NP6's Wilson margin is `resolvability.wilson_margin` (0.02), shared with
the self-map. NP4's seed criterion uses the pre-registered constant 0.02
(`gate_p.NP4_MAX_SEED_CHANGE`), not `resolvability.seed_stability_max_change`,
which belongs to the fine-level opt-in (both are 0.02). The NP3, NP5, NP6 and
NP7 limits not listed above are module constants of `merxen.annotation.gate_p`
(`Np3Settings`–`Np9Settings`). NP1 and NP2 read `panel.min_gene_id_resolution`
(0.95) and `panel.min_root_markers` (10), and NP9 `panel.large_panel_genes`
(1,000).

#### Gate-P command options (M13)

`scripts/acceptance/new_panel.py --species human|mouse <options>` passes every
other option to `merxen annotation-panel-simulate --gate-p` unchanged (the
full list is in the [CLI reference](cli.md#merxen-annotation-panel-simulate)).
It exits 0 when gate P was scored and 3 when gate P stopped before any
leave-one-donor-out build (`stop_reasons` in `gate_p_run.json`). Run it from a
`git archive` export with a `COMMIT` file at its root, so the reports record
the code that ran.

| Option | Default | Description |
|--------|---------|-------------|
| `--species` | required | The species chosen when the check starts (M13 D4); a mouse family is refused until M13b. |
| `--store`, `--store-large` | required; the config's `reference_store_large` | Both must name the separate gate-P store (D11 (b)): a store root that is, or lies inside, the config's `reference_store` or `reference_store_large` (the production stores) is refused before any compute. Without `--store-large` the config's `reference_store_large` is used when it is set, and is then refused. |
| `--depth-profile-asset ID`, `--expected-depth N` | none | NP5's expected depth: a registered profile asset (a family with real sections: `np5_depth__<family_id>`) or the label-free pooled median. One is required; a per-class CSV (`--depth-profile`) is never read for NP5. |
| `--gate-p-other-region donor_own\|shared` | `donor_own` | The leave-one-donor-out sets' other-region test cells: each donor's own (D2 (d)) or the production draw (the fallback (c)). By the user's ruling A48 (b), a run that stops on the pool sizes alone is re-run in place with `shared`. |
| `--gate-p-accept-small-pools` | off | Run D2 (d) although a donor's pool is too small. |
| `--gate-p-accepted-parents LIST` | none | Comma-separated weak or collapsed parents the user accepted (NP2), each by lookup key, node label or node name; given before the run. |
| `--gate-p-run-with-unaccepted-parents` | off | Run although PREP lists a parent the user has not accepted (NP2 stays pending, so the family cannot pass). |
| `--gate-p-unresolved-reviewed` | off | The user reviewed NP1's unresolved gene list in the gate-P PR. |
| `--gate-p-dry-run` | off | Also score the seeded family's dry-run rule (D28, R5). |
| `--gate-p-version auto\|7` | `auto` | `7` scores a version-6 family's version-7 ensemble (D5 (c)); nothing is written to a store. |
| `--gate-p-dry-run-seconds S`, `--gate-p-dry-run-simulated-cells N` | none | NP9's version-7 time reference (D10 (a)): the set a version-7 dry run's `measured_seconds` and `simulated_cells` from its `gate_p_run.json` (since 2026-10-07: 4,259.36 s and 6,744,671 cells, run `v7_rev1`). Without them NP9's time part is not evaluable for a version-7 family. |
| `--gate-p-time-reference-seconds S`, `--gate-p-time-reference-basis TEXT` | none | NP9's time reference of a version-6 family and its source; not used for version 7. |
| `--gate-p-skip-prep-identity` | off | Do not rebuild PREP for NP9's identity part (NP9 is then not evaluable). |
| `--gate-p-x1-factors PATH` | none | The X1 factor table, reported beside NP6's offsets (D7 (b)). |
| `--gate-p-wmb-draw2 PATH` | none | A mouse family's second disjoint WMB test draw (M13b C20a; `scripts/annotation/build_wmb_draw2.py`). Required for mouse. |

**The NP5 depth-profile asset.** A family with real sections takes its own
profile, built by `scripts/annotation/build_np5_depth_profile.py` from its
first provisional `map_first` run (pre-registration §23.20) and committed to
`src/merxen/assets/annotation/sim_inputs/` as `np5_depth__<family_id>.csv`
with its `.provenance.json` sidecar (role `gate_p_profile`). Only gate P reads
it; PREP never selects it, so it enters no `build_hash`. The builder takes
`--labels` (one RESOLVE label table per section, repeated), `--sections` (the
family's sections by sample or pair id), `--family-id`, `--panel-hash`
(checked), `--segmentation` (default `proseg_hybrid`), `--tissue`, `--date`,
`--evidence-root` and `--manifest` (the source manifest, written under the
evidence root), and `--check` (write nothing; exit 1 when a committed file is
stale). Re-run `scripts/annotation/build_sim_inputs.py` afterwards so the
`NOTICE` lists the asset. The registered asset of the new-panel human
MERSCOPE family is `np5_depth__human_merscope_aa25d5a241d0` (sha256
`79026806…`, pre-registration §23.24): 390,686 confident broad calls over the
four sections, overall median 328 counts; Fibroblast (3 calls) takes the
overall median. Gate P refuses an asset whose tables were resolved with
another primary bundle than the one its own PREP builds.

**RESOLVE rule settings have no pipeline params.** The thresholds, targets,
floors, dataset gate and flag settings RESOLVE applies are the
pre-registered defaults of `merxen.annotation.config` (plan §3.7, §14);
changing one is a rule change that needs its own PR (and, for a criterion's
threshold, the loosening rule of the pre-registration). The standalone
commands take them from `--annotation-config`; the pipeline writes the
defaults into each task's `annotation_config.json`, and the RESOLVE rules
fingerprint re-runs RESOLVE when the packaged tables or the code change.

The dataset gate (`AnnotationGate`, `mouse_gate`), the trust states and the
real-data QC settings are **advisory** since label table version 2
([always-label plan](plans/annotation-always-label-plan.md)): they set the
`qc_*` columns and the strict view (`*_strict`), never a label. RESOLVE
always writes both the labels and the strict view; there is no setting that
enforces the gate on the labels themselves.

| Model | Setting | Default | Meaning |
|---|---|---|---|
| `AnnotationThresholds` | `whb_broad`, `whb_supercluster`, `seaad_broad` | 0.73, 0.69, 0.68 | Raw bootstrap-probability thresholds (lineage and NT use `whb_broad`); raised (never lowered) to a bundle's recorded default or, outside real-data-validated families, to the resolvability table's local threshold. |
| | `seaad_subclass_below60`, `seaad_subclass_from60`, `second_vote_below_counts` | 0.55, 0.45, 60 | SEA-AD subclass thresholds, and the depth below which SEA-AD must agree (from 60 counts it may only veto). |
| | `target_*`, `provisional_target_margin`, `provisional_target_margin_below60`, `provisional_target_cap` | 0.90 (lineage, broad, NT, class), 0.85 (supercluster, subclass); 0.05, 0.10, 0.97 | Resolvability precision targets, and the margins of provisional and simulation-validated families. |
| | `floors_path`, `allow_fine_levels`, `max_leaf_level` | packaged `floors_<species>.csv`; `false`; human `supercluster`, mouse `subclass` | Class × platform count floors (unknown panels take the maximum over platforms), the report-only fine levels, the deepest emitted level. |
| `AnnotationGate` | `depth_counts`, `min_frac_ge30`, `min_table_broad_coverage`, `warn_segmented_broad_coverage`, `warn_unvalidated_share` | 30, 0.30, 0.25, 0.15, 0.10 | Dataset gate (advisory): `broad_only` when fewer than 30% of table cells reach 30 counts, `failed` below 25% confident broad coverage of table cells; a warning (never a lower level) below 15% coverage of segmented objects or, for simulation-validated families, above 10% confident calls outside the validated region (the 10% rule also applies to the mouse gate, over broad, class, nt and subclass). |
| `AnnotationFlagsConfig` | `contamination_alpha`, `contamination_min_neg_counts`, `contamination_null_depth_quantile`, `contamination_min_null_cells`, `negative_gene_max_fraction` | 0.01, 3, 0.75, 30, 0.01 | Contamination flag: beta-binomial null fitted per class × platform on the confident cells in the top depth quartile (at least 30), flag at p < 0.01 with at least 3 negative counts; negative genes detected in < 1% of the class's cells in both references. |
| | `flag_rate_uninformative_above`, `diffuse_quantile`, `diffuse_n_simulations`, `diffuse_rate_uninformative_above` | 0.15, 0.95, 200, 0.30 | Realised-rate switches (a contamination stratum above 15%, a diffuse stratum above 30% is uninformative and its flag null; H16 marks every stratum above 15%), and the diffuse flag's multinomial q95. |
| | `ood_robust_z`, `ood_min_cells` | -3.0, 30 | OOD flag: robust z of `avg_correlation` within class × platform × depth bin (strata of at least 30 cells). |
| | `microglial_spillover_enabled`, `microglia_stat_min`, `microglia_weight_min`, `microglia_fpr_max` | `None` (mouse on, human off; OD-C5), 10.0, 0.05, 0.005 | Mouse spill-over flag (§7.4): E3's likelihood-ratio statistic and spill weight a flagged cell needs; the flag is null when more than 0.5% of the marker astrocytes are flagged. |
| | `specific_gene_ratio`, `specific_gene_min_share`, `min_specific_genes`, `astro_lowcount_below` | 20, 0.001, 3, 100 | The derived microglia genes (§8.6: microglia subclass profile ≥ 20× every non-Immune class, share ≥ 1/1000; fewer than 3 make the flag null) and the depth below which an Astro-Epen call gets `flag_astro_lowcount`. |
| `AnnotationThresholds` (mouse) | `wmb_class`, `wmb_subclass`, `wmb_class_min_corr`, `provisional_mouse_subclass_floor` | 0.90, 0.80, `None`, 60 | Mouse class and subclass bootstrap thresholds (§7.3; minimums a panel's resolvability may raise); the class `avg_correlation` floor (`None`: the M6 shadow study selected none, pre-registration §16; a configured floor applies to the real-data-validated mouse families only); the subclass count floor of a provisional mouse panel. |
| `MouseGateConfig` (`mouse_gate`) | `g1_density_ratio_fail`, `g1_density_ratio_warn`, `g1_shift_fail_um`, `g1_radius_um`, `g1_effect` | 1.5, 2.0, 5.0, 4.0, `warning` | G1 registration (§7.6): its fail rule trips below a transcript-density ratio of 1.5 (4 µm around centroids vs random points) or above a 5 µm shift against the platform's own cells; with `g1_effect = warning` (the default since 2026-11-24) that is a warning and G1's signal status `fail`, with `gate_failed` the (advisory) dataset gate fails. Warning below 2.0 or when no check is given. |
| | `g2_marker_consistency_fail`, `g2_marker_consistency_warn`, `g2_min_group_markers`, `g2_min_marker_units`, `g2_min_marker_share`, `g2_min_pseudo_confident` | 0.70, 0.80, 3, 1.5, 0.6, 200 | G2 derived marker referee: `failed` below 0.70, warning below 0.80 (provisional on derived markers [L]); class groups with fewer than 3 derived genes are left out; a pseudo-label needs 1.5 marker units and 60% of them; fewer than 200 pseudo-labelled cells warn. |
| | `g3_implausible_warn`, `g3_t2_max_present_share` | 0.03, 0.25 | G3: warning above a 3% pre-pruning share of calls to subclasses with less than 25% of their MERFISH grey-matter cells in the present divisions (E7's T2: subclasses with at least `mouse_regions.min_merfish_cells_subclass` MERFISH cells, outside `mouse_regions.never_drop_classes`). |
| | `g4_window_sections`, `g4_ap_estimate`, `g4_astro_epen_band_points`, `g4_immune_band_points` | `[]`, `true`, 5.0, 1.0 | G4: the MERFISH-638850 sections of the composition window (standalone `--mouse-g4-sections`); empty: the AP estimate (plan §7.8 item 4) chooses the best-matching section of all 53 and its neighbours, unless `g4_ap_estimate` is off (G4 then not evaluated); the warning bands in percentage points. |
| | `g5_spillover_warn` | 0.15 | G5: warning above a 15% spill-over flag rate. |
| `MouseRegionConfig` (`mouse_regions`; read by MAP) | `tile_um`, `min_neurons_per_tile`, `confident_neuron_min_bp`, `min_tile_fraction`, `min_component_tiles`, `min_assigned_tiles` | 200, 2, 0.9, 0.01, 3, 200 | Region inference (§7.2, E7): tile edge, confident neurons per assigned tile and their class / subclass bootstrap probability, a division's share of assigned tiles and its connected component, and the tile count below which pruning is skipped with a warning. The defaults are the rule M6b selected, `a+f:tile200,nn2` (pre-registration §24); the v1 rule (`MouseRegionConfig.v1()`) has 150 µm tiles and 3 neurons per tile. |
| | `class_low_share`, `subclass_share_in_low_class`, `subclass_share_default`, `min_merfish_cells_subclass`, `min_merfish_cells_class`, `never_drop_classes` | 0.20, 0.30, 0.10, 20, 100, Pineal, Astro-Epen, OPC-Oligo, Vascular, Immune | The two-tier drop rule ([Mouse region step](stages/annotation.md#mouse-region-step-m6)). |
| | `coherence_k`, `coherence_min`, `coherence_max_conf` | 30, 0.1, 0.8 | F1 (`flag_region_incoherent`): kNN30 same-class coherence below 0.1 and class bootstrap below 0.8. |
| | `rule_variant`, `coupled_regions`, `coupling_home_structures`, `coupling_min_tile_fraction`, `conditional_never_drop`, `region_min_tile_fraction` | `m6b`, `{"OB": ["OLF"]}`, `{"OB": ["AON"]}`, 0.01, `[]`, `{}` | M6b rule variants (plan §7.8; [Mouse AP axis](stages/annotation.md#mouse-ap-axis-m6b)): (a) region coupling (the default `{"OB": ["OLF"]}`: OB counts as present when OLF is and the tiles whose majority structure-level home is AON hold at least 1% of the assigned tiles; needs structure-level homes, which a `wmb_region_share` bundle has from revision 2), (b, c) nodes kept when regions are present (`{"level": "class", "name": "05 OB-IMN GABA", "when_any_present": ["STR", "OLF"]}`), (d) per-division tile fractions (`{"OB": 0.005}`). `m6b` (the default) accepts any combination; `v1` refuses the last three fields (`MouseRegionConfig.v1()` sets `v1`, no coupling and v1's tile fields). The tile parameters (variant (f)) are the fields above. |
| | `ap_scope_min_mm`, `ap_scope_max_mm` | 2.4, 10.4 | The coronal AP scope; the AP estimate records whether a section lies inside it and the report (M7) warns outside. |

### Resource limits

The reserved `standard` profile includes
[dwight.config](../workflows/conf/dwight.config), so running without
`-profile` selects Dwight automatically. `-profile dwight` is the explicit
equivalent. When combining the workstation settings with another profile, name
both; for example, use `-profile dwight,conda`. Selecting only an explicit
`conda`, `apptainer`, or HPC profile suppresses Nextflow's implicit `standard`
profile and therefore does not inherit Dwight's host settings.

| Param | Default | Description |
|-------|---------|-------------|
| `max_ram_gb` | Dwight: `640` | System memory limit passed to `MemoryConfig`. |
| `warn_ram_gb` | Dwight: `600` | RAM warning threshold. |
| `transcript_chunk_rows` | Dwight: `1_000_000` | Points chunk size when streaming transcripts. |

Dwight advertises 72 CPUs and 640 GB of usable capacity to the local executor:

```groovy
executor {
    cpus = 72
    memory = "640 GB"
}
```

Those values limit aggregate local scheduling; they are not default requests
for every task. Portable per-process CPU/memory requests remain in
[nextflow.config](../workflows/nextflow.config), while the following
`maxForks` guards belong to the Dwight profile:

| Process | CPUs | Memory | Max forks |
|---------|-----:|-------:|-----------|
| `BUILD_SPATIALDATA` | 8 | 80 GB | `build_spatialdata_max_forks` = 3 |
| `CELLPOSE_SEGMENT` | 12 | 212 GB | `cellpose_segment_max_forks` = 1 |
| `PROSEG_SEGMENT` | 32 | 220 GB | `proseg_segment_max_forks` = 2 |
| `ENRICH` | 8 | 300 GB | unbounded |
| `VIEWER_CACHE` | 8 | 60 GB | `viewer_cache_max_forks` = 9 |
| `QC` | 4 | 24 GB | unbounded |
| `ALIGN` | 12 | 100 GB | `alignment_max_forks` = 1 |
| `MATERIALIZE_ALIGNMENT` | 12 | 120 GB | `alignment_materialization_max_forks` = 1 |
| `ALIGN_QC` | 4 | 32 GB | unbounded |
| `COMPARE` | 4 | 32 GB | unbounded |
| `VISUALIZE` | 4 | 32 GB | unbounded |
| `MECR_REFERENCE` | 16 | 240 GB | 1 |
| `MECR` | 4 | 48 GB | `mecr_max_forks` = 4 |
| `CLUSTERING_SQUIDPY` | 8 | 32 GB | `clustering_squidpy_max_forks` = 4 |
| `CLUSTERING_SQUIDPY_COMPUTE_CPU` (`map_first`) | 8 | 32 GB | `clustering_squidpy_max_forks` = 4; CPU only, no GPU lock |
| `MAPMYCELLS` | 8 | 160 GB | unbounded |
| `GASTON_PREPARE` | 4 | 64 GB | 2 |
| `GASTON_GLM_PCA` | 16 | 160 GB | 2 |
| `GASTON_TRAIN` | 4 | 48 GB | 1 |
| `GASTON_POSTPROCESS` | 8 | 64 GB | 2 |
| `GASTON_IMPORT` | 4 | 48 GB | 1 |
| `MANUAL_REGISTRATION_PREPARE` | 8 | 16 GB | `manual_registration_prepare_max_forks` = 2 |
| `MANUAL_REGISTRATION_REGISTER` | 8 | 48 GB | `manual_registration_register_max_forks` = 2 |
| `MANUAL_REGISTRATION_COMPARE` | 1 | 4 GB | unbounded |

On Dwight, `CELLPOSE_SEGMENT`, `ALIGN` when `alignment_device != "cpu"`, and
`CLUSTERING_SQUIDPY` when `clustering_squidpy_use_gpu=true`, and
`GASTON_TRAIN` when `gaston_use_gpu=true` also share the
host-wide `gpu_process_lock_file`. The lock is held for the full process shell,
then released automatically when the task exits. The file is created as a
world-readable empty file and opened read-only before calling `flock`, so a
lock created by one workstation user remains usable by other users.

<a id="bead-removal-gpu-lock"></a>
`BUILD_SPATIALDATA` is different: its `beforeScript` only exports
`MERXEN_GPU_LOCK_FILE` (when `gpu_process_lock_enabled` is true) and does not
take the lock, because a build runs for hours and needs the GPU for only part of
that time. With `merscope_bead_removal_device` set to `cuda` (or `auto` with a
working GPU) the bead-removal code takes the same lock itself, once, around its
GPU window loop and releases it after the last window or on an error. It
therefore queues with the Cellpose, alignment and clustering tasks.
A build waiting for the lock keeps its `BUILD_SPATIALDATA` fork slot, and the wait
is reported in the build log and in `bead_removal_qc/summary.json`. With the
variable unset, `cuda` runs unlocked with a warning and `auto` uses the CPU.
With the default `cpu` device the build never touches the lock or the GPU.

The lock is a feature of the shared workstation (the workstation profile exports
the path in the task's `beforeScript`). On a scheduler the GPU belongs to the
job: with `cuda` (and not the flat fill) `BUILD_SPATIALDATA` requests the `gpu` queue and
`--gpus-per-node=1`, and the `gpu` profile adds Apptainer `--nv` to its container
whenever the device is not `cpu` (the build's other container options are not
changed). With the default `cpu` device the build stays on the `htc` queue with no
GPU request and no `--nv`. Without `MERXEN_GPU_LOCK_FILE` in the task
environment `auto` uses the CPU and `cuda` runs unlocked with a warning.

A future HPC profile should provide its own executor, capacity/concurrency,
software paths, reference paths, worker counts, and GPU policy. The portable
process requests and scientific defaults do not need to be duplicated.

All processes use `errorStrategy = "ignore"` with
`workflow.failOnIgnore = true`. A failed task therefore stops only branches that
depend on its missing outputs, while unrelated samples continue. The overall
Nextflow run still exits non-zero if any task failure was ignored.

## Pydantic config models

Every CLI subcommand takes `--config <path>.json` and validates the JSON
against a Pydantic model. Adding, removing, or renaming fields in these
models is the ground truth for how stages are configured.

| Model | Stage | File |
|-------|-------|------|
| `SpatialDataBuildConfig` | `build-spatialdata` | [config.py:112](../src/merxen/config.py#L112) |
| `SegmentationConfig` | `segment` | [config.py:146](../src/merxen/config.py#L146) |
| `EnrichmentConfig` | `enrich` | [config.py:157](../src/merxen/config.py#L157) |
| `QCConfig` | `qc` | [config.py:169](../src/merxen/config.py#L169) |
| `AlignmentConfig` | `align` | [config.py](../src/merxen/config.py) |
| `AlignmentQCConfig` | `alignment-qc` | [config.py](../src/merxen/config.py) |
| `ComparisonConfig` | `compare` | [config.py](../src/merxen/config.py) |
| `VisualizationConfig` | `visualize` | [config.py](../src/merxen/config.py) |
| `MecrReferenceConfig` | `mecr-reference` | [config.py](../src/merxen/config.py) |
| `MecrConfig` | `mecr` | [config.py](../src/merxen/config.py) |
| `ClusteringSquidpyConfig` | `clustering-squidpy` | [config.py](../src/merxen/config.py) |
| `MapMyCellsConfig` | `mapmycells` | [config.py](../src/merxen/config.py) |
| `GastonConfig` | `gaston` | [config.py](../src/merxen/config.py) |
| `ManualRegistrationPrepareConfig` | `manual-registration-prepare` | [manual_registration/config.py](../src/merxen/manual_registration/config.py) |
| `ManualRegistrationRunConfig` | `manual-registration-register` | [manual_registration/config.py](../src/merxen/manual_registration/config.py) |
| `ManualRegistrationCompareConfig` | `manual-registration-compare` | [manual_registration/config.py](../src/merxen/manual_registration/config.py) |
| `CcfRegistrationConfig` | `register-ccf` | [ccf_registration/config.py](../src/merxen/ccf_registration/config.py) |
| `CorticalDepthStageConfig` | `compute-cortical-depth` | [cortical_depth/config.py](../src/merxen/cortical_depth/config.py) |
| `DistanceFromObjectStageConfig` | `distance-from-object` | [distance_from_object/config.py](../src/merxen/distance_from_object/config.py) |
| `ViewerCacheConfig` | `build-viewer-caches` (also image-only: `image_only`, `image_keys`) | [config.py](../src/merxen/config.py) |

Nested sub-models:

- `CellposeConfig`, `TilingConfig`, `MaskFilterConfig` — Cellpose behaviour.
- `BeadMaskVetoConfig` — the bead-mask veto of the Cellpose cell masks, nested as
  `SegmentationConfig.bead_mask_veto` (the workflow sets `enabled` only).
- `ProsegConfig` — ProSeg parameters, including `binary_path`.
- `MemoryConfig` — memory limits and chunk sizes.
- `DatasetConfig` — one dataset (one half of a pair) within a `SegmentationConfig`.
- `MecrSampleConfig` — one SpatialData cell-count table scored by MECR.
- `MerscopeBuildConfig` / `XeniumBuildConfig` — platform-specific build options
  nested under `SpatialDataBuildConfig`.
- `MerscopeBeadRemovalConfig` — optional bead removal, nested as
  `MerscopeBuildConfig.bead_removal` (`None` means off). Fields are listed in
  [stages/spatialdata-build.md](stages/spatialdata-build.md#configuration).
- `ManualRegistrationImageInput` — one input image of a manual-registration pair,
  nested twice in `ManualRegistrationPrepareConfig` (`reference`, `moving`);
  `ManualRegistrationSettings(RegistrationSettings)` — the per-run settings that
  `registration_settings` overrides. Fields:
  [stages/manual-registration.md](stages/manual-registration.md#config-schema).
- `PipelineConfig(BaseSettings)` — top-level, loaded from `MERXEN_*` env vars.

`load_config_from_json(path, cls)` in
[config.py:205](../src/merxen/config.py#L205) is the helper every CLI entry
point uses to parse and validate.

## Precedence

1. CLI flags passed to `nextflow run` override `nextflow.config` defaults.
2. `nextflow.config` defaults populate the JSON config written into the work
   directory.
3. The Python stage loads that JSON, validated through the Pydantic model.
4. `MERXEN_*` environment variables only affect code that instantiates
   `PipelineConfig()` directly — they do **not** back-propagate into
   `nextflow.config`. Set them explicitly via `--<name>` if you need them in
   Nextflow.
