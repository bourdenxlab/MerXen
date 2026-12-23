# Samplesheet format

The samplesheet is a CSV with one row per biological sample or adjacent-section
pair. By default, rows inherit `--analysis_mode`, `--enable_alignment`,
`--analysis_segmentation`, `--mecr_enabled`, spatial-gene-analysis settings,
object-distance settings, MENDER and GASTON settings, `--start_stage`,
`--stop_stage`, and `--only_stage`
from the Nextflow command or config, but each row can override those settings
with optional columns. In the default `analysis_mode=paired`, a row must contain
one MERSCOPE and one Xenium dataset. In `analysis_mode=merscope`,
`analysis_mode=xenium` or `analysis_mode=atera`, only the selected platform's
source/cache columns are required. An `atera` row is one 10x Atera ROI and runs
the native (vendor-segmentation) route (see [Atera rows](#atera-rows)). A
template lives at
[workflows/samplesheet.example.csv](../workflows/samplesheet.example.csv).

> [!WARNING]
> Raw MERSCOPE plane `0` is the fiducial-bead layer and must normally be
> excluded from the image max projection. Set `merscope_z_range` explicitly
> with a start of `1` (for example, `1-7`) so bead signal does not contaminate
> DAPI or PolyT projection intensities. This setting is MERSCOPE-specific;
> Xenium morphology images are supplied pre-projected and do not use
> `merscope_z_range`.
>
> Data from older, bead-coated coverslips can instead have the beads
> subtracted from PolyT and DAPI before the projection with the optional
> `merscope_bead_removal` column; see
> [MERSCOPE bead removal](stages/spatialdata-build.md#merscope-bead-removal-optional).
> That also requires a range starting at `1` or later.

## Columns

| Column | Required | Description |
|--------|----------|-------------|
| `pair_id` | **yes** | Unique identifier for this row. Used as the top-level output directory name. |
| `analysis_mode` | no | Row-level mode: `paired`, `merscope`, `xenium` or `atera`. Blank inherits `--analysis_mode`. |
| `enable_alignment` | no | Row-level alignment switch: `true` or `false`. Blank inherits `--enable_alignment`; only paired rows can run alignment. |
| `segmentation_source` | no | Where the row's cells come from: `native` (vendor segmentation), `native_proseg` (vendor segmentation plus ProSeg cells refined from the vendor masks; ATERA only, opt-in), `cellpose_only` or `cellpose_proseg`. Blank inherits `--segmentation_source`, then the platform default (`native` for ATERA, `cellpose_proseg` for XENIUM and MERSCOPE). ATERA accepts `native`, `native_proseg` and `cellpose_proseg` (Cellpose on DAPI + 18S, then tiled ProSeg; AT-7); XENIUM and MERSCOPE accept only their default for now. |
| `analysis_segmentation` | no | Row-level downstream branch set: `all`, `both`, `reseg`, `original_seg`, `proseg_mask`/`cellpose`, `proseg_hybrid`, `proseg_vendor`, or comma-separated combinations. `all` (the global default) expands to every layer the row's `segmentation_source` produces (XENIUM/MERSCOPE `cellpose_proseg`: `reseg`, `original_seg`, `proseg_mask`, `proseg_hybrid`; ATERA `cellpose_proseg`: `reseg`, `original_seg`, `proseg_mask`; ATERA `native_proseg`: `proseg_vendor`, `original_seg`; `native`: `original_seg`); `both` is `reseg,original_seg`, plus `proseg_vendor` on a `native_proseg` row. A layer named explicitly that the source lacks is an error; the members of `all` or `both` that it lacks are dropped, also in a mixed value such as `all,original_seg`. Blank inherits `--analysis_segmentation`. |
| `start_stage` | no | Row-level first stage. Blank inherits `--start_stage` unless `only_stage` applies. |
| `stop_stage` | no | Row-level final stage. Blank inherits `--stop_stage` unless `only_stage` applies. |
| `only_stage` | no | Row-level single-stage override. If set, it overrides that row's start/stop stage settings. |
| `mecr_enabled` | no | Row-level MECR switch. Blank inherits its species-dependent default (`true` for human, `false` for mouse). Set `true` for mouse to use the complete WMB reference. |
| `spatial_gene_analysis_enabled` | no | Row-level switch for the complete spatial-gene-analysis stage. Blank inherits `--spatial_gene_analysis_enabled`, which defaults to `true`. When `false`, clustering follows visualization directly. |
| `spatial_gene_analysis_transcript_analysis_enabled` | no | Row-level switch for the transcript analysis within spatial-gene analysis. Blank inherits `--spatial_gene_analysis_transcript_analysis_enabled`. Set this to `false` to retain cell-level autocorrelation without requiring tissue GeoJSON files (XENIUM and MERSCOPE rows need them; ATERA rows do not). |
| `cortical_depth_enabled` | no | Row-level cortical-depth switch. Blank inherits `--cortical_depth_enabled`. |
| `distance_from_object_enabled` | no | Row-level polygon-distance switch. Blank inherits `--distance_from_object_enabled`. |
| `distance_from_object_segmentations` | no | Comma-separated object-distance branches: `proseg`, `original`, and/or `cellpose`; optional `proseg_geometry_assignment` and `proseg_hybrid` are also accepted when present. Legacy names remain aliases. Blank uses the three defaults. |
| `gaston_enabled` | no | Row-level GASTON switch. Blank inherits `--gaston_enabled`, which defaults to `false`. |
| `gaston_segmentations` | no | Independent GASTON branch set: `reseg`, `original_seg`, `proseg_mask`, `proseg_hybrid`, a comma-separated subset, or `all`. Blank inherits the default `proseg_hybrid`; it never changes `analysis_segmentation`. |
| `gaston_use_gpu` | no | Train GASTON on CUDA. Blank inherits the profile setting (true on Dwight). |
| `gaston_n_restarts` | no | Restart count; seeds are `0..n-1`. |
| `gaston_epochs` | no | Epochs per restart. |
| `gaston_checkpoint_interval` | no | Training checkpoint interval. |
| `gaston_hidden_spatial` | no | Comma-separated positive spatial-network hidden widths, for example `"20,20"`. |
| `gaston_hidden_expression` | no | Comma-separated positive expression-network hidden widths. |
| `gaston_optimizer` | no | Optimizer passed to GASTON; defaults to `adam`. |
| `gaston_glmpca_dimensions` | no | GLM-PCA feature count. |
| `gaston_glmpca_penalty` | no | GLM-PCA penalty. |
| `gaston_glmpca_iterations` | no | Initial GLM-PCA iteration budget; whole acquisitions may continue to the 1,000-iteration convergence ceiling. |
| `gaston_domain_mode` | no | `auto` or `fixed`. |
| `gaston_num_domains` | no | Direct K override; required for fixed mode. |
| `gaston_min_domains` | no | Automatic K search lower bound. |
| `gaston_max_domains` | no | Automatic K search upper bound. |
| `gaston_domain_buckets` | no | Bucket count for likelihood calculation. |
| `gaston_auto_k_fallback` | no | Optional K used only when automatic knee detection returns no knee. |
| `gaston_write_spatialdata_table` | no | Import owned GASTON columns into the clustered SpatialData table. |
| `gaston_keep_seed_models` | no | Retain every seed model in published output. |
| `gaston_keep_checkpoints` | no | Checkpoint publication policy: `none`, `best`, or `all`. |
| `gaston_max_genes` | no | Maximum eligible non-control panel genes; defaults to `10000`. |
| `mender_enabled` | no | Row-level MENDER switch. Blank inherits `--mender_enabled`, which defaults to `false`. |
| `mender_segmentations` | no | One MENDER branch, a comma-separated subset, or `all`. Blank inherits `--mender_segmentations`, which defaults to `proseg_hybrid` (a source without it, such as any ATERA route, falls back to every layer it has). Group and explicit names follow the `analysis_segmentation` rule. |
| `clustering_squidpy_mode` | no | This row's clustering mode: `legacy` or `map_first`. Blank follows the run (`--clustering_squidpy_mode`, else `--clustering_squidpy_mode_human` / `_mouse`; both default to `map_first`, human since M8 and mouse since M9). Lets one run opt single datasets in or out of map-first annotation; a `legacy` row of either species logs a deprecation warning. ATERA rows are the exception: a blank column clusters in `legacy` mode whatever the run's mode, `map_first` is refused, and neither logs the warning (AT-11; see [ATERA rows](configuration.md#atera-rows)). The launch log lists every row's resolved mode, marking an ATERA row held in legacy mode `(ATERA)`. See [Map-first clustering runs](stages/annotation.md#map-first-clustering-runs-m5). |
| `mouse_section_regions` | no | Mouse `map_first` annotation: `auto` (infer the section's CCF divisions), `none` (no region pruning) or `;`-separated divisions (`Isocortex;HPF;TH;...`, from Isocortex, OLF, OB, HPF, CTXsp, STR, PAL, TH, HY, MB, P, MY, CB). Blank inherits `--annotation_mouse_section_regions` (`auto`). Parsed and checked now; the pipeline passes it to MAP from M5 (pipeline wiring: M5), until then use `merxen annotate --mouse-section-regions`. See [Mouse region step](stages/annotation.md#mouse-region-step-m6). |
| `merscope_dir` | required for MERSCOPE modes if no cache | Path to the raw MERSCOPE region export folder, a direct `.vzg2` archive, or a folder containing exactly one `.vzg2`. Canonical raw folders retain transcript points. A VZG2-only build recovers the Vizualizer image, original cell polygons, centroids, volumes, and cell-by-gene table, but not packed transcript coordinates. |
| `merscope_spatialdata_path` | required for MERSCOPE modes if no raw dir | Path to an existing (or desired) reusable MERSCOPE SpatialData zarr. If it exists, the build step is **skipped** unless `--force_spatialdata_build true` is passed to Nextflow. For a downstream-only restart, an explicit path overrides `${outdir}/${pair_id}/merscope/latest/latest_spatialdata.zarr` and must point to the durable enriched latest zarr required by that stage. |
| `merscope_image_prefix` | no | Prefix used to match z-plane image keys when more than one run is present. |
| `merscope_z_range` | no | Inclusive raw-image z-layer range as `start-end`. Set it explicitly and normally start at `1` (for example, `1-7`) to exclude the MERSCOPE plane-0 fiducial beads. The historical fallback is `0-6`; do not rely on it for standard MERSCOPE exports. With `merscope_bead_removal` on, it must start at `1` or later. Xenium is pre-projected and ignores this field. |
| `merscope_bead_removal` | no | Row-level switch for removing coverslip fiducial beads from the PolyT and DAPI planes before the max projection: `true` or `false` (also `yes`/`no`, `1`/`0`). Blank inherits `--merscope_bead_removal`, which defaults to `false`. When on, a row that projects raw TIFFs (`merscope_dir` set) needs `merscope_z_range` to start at plane `1` or later (plane `0` is read for detection only) and not end above `7`, and `merscope_dir` must be a directory with z-plane TIFFs (a `.vzg2` archive is refused); a row that only reuses a cached zarr projects nothing, so its z range is not checked. A cached `merscope_spatialdata_path` zarr built with another setting is refused, not reused, and so is the published source zarr when a later `start_stage` skips the build; see [the cache guard](stages/spatialdata-build.md#caching-and-how-to-rebuild). Ignored in Xenium-only rows. |
| `merscope_transform_path` | no | Override path to the `micron_to_mosaic_pixel_transform.csv`. If not set, MerXen looks inside `merscope_dir`. |
| `merscope_channels` | no | Comma-separated channel names for Cellpose. Defaults to `DAPI,PolyT`. |
| `merscope_voxel_layers` | no | ProSeg voxel layer count for MERSCOPE. Defaults to `7` (from `nextflow.config`). |
| `xenium_dir` | required for Xenium modes if no cache | Path to the raw Xenium export folder. |
| `xenium_spatialdata_path` | required for Xenium modes if no raw dir | Path to an existing (or desired) reusable Xenium SpatialData zarr. Cached and used as a downstream-only explicit override in the same way as the MERSCOPE path. |
| `xenium_channels` | no | Comma-separated channel names for Cellpose. Defaults to `DAPI,18S`. |
| `xenium_min_qv` | no | Minimum transcript quality value to retain. Defaults to `20`. |
| `xenium_voxel_layers` | no | ProSeg voxel layer count for Xenium. Defaults to `2`. |
| `xenium_spec_path` | no | Override path to `experiment.xenium` or `specs.json` used to derive the micron→pixel transform. |
| `atera_dir` | required for Atera rows if no cache | One **extracted** Atera ROI folder (`experiment.spatial`, `morphology_2d/`, the three zarr zips); see [staging](stages/spatialdata-build.md#required-files-and-staging). |
| `atera_spatialdata_path` | required for Atera rows if no raw dir | Persistent target of the Atera build. Reused only when it is complete and was built from the same inputs and options; a store built with other settings is refused unless `--force_spatialdata_build true`. |
| `atera_spec_path` | no | Replacement `experiment.spatial` for metadata only; the files still resolve against `atera_dir`. |
| `xenium_registered_images_csv` | no | CSV listing post-Xenium images (e.g. IF) of this section to register onto the Xenium mask grid, one row per image with its Xenium Explorer matrix. Enables the `register_images` stage for the row. See [Registered-image CSV](#registered-image-csv). |

### Registered-image CSV

`xenium_registered_images_csv` points to a CSV with one row per image:
`image_key`, `image_path`, `alignment_matrix`, and optional `channel_names`
(`;`-separated) and `registration_channel` (default `DAPI`; `none` disables
refinement). Relative paths resolve against the CSV's directory.

```csv
image_key,image_path,alignment_matrix,channel_names
post_xenium_if,if_slide1.ome.tiff,if_slide1_matrix.csv,DAPI;p62;AT8
```

Full details: [Image registration](stages/register-images.md#inputs).

### Atlas registration columns

Mouse rows only; see [Allen CCF registration](stages/ccf-registration.md).

| Column pattern | Description |
|----------------|-------------|
| `ccf_registration_enabled` | Row-level switch. Blank inherits `--ccf_registration_enabled` (default `false`). |
| `<platform>_ccf_hints_json` | Optional [hints file](stages/ccf-registration.md#correct-a-match) that corrects the match. Generic alias: `ccf_hints_json`. |
| `<platform>_ccf_orientation` | `auto`, `coronal` or `sagittal`. Blank inherits `--ccf_orientation` (default `auto`). Generic alias: `ccf_orientation`. |

### Cortical-depth annotation columns

A row with `ccf_registration_enabled=true` needs none of these columns for
cortical depth: its lines come from the atlas, unless the row provides its own.
Transcript spatial-gene analysis (on by default) and VALIS alignment still need
them ([Run](stages/ccf-registration.md#run)).

When cortical depth is enabled, each active platform must otherwise provide either a
combined role-labelled annotation GeoJSON or separate pial boundary GeoJSON
files. Gray/white matter boundaries are optional for pial-only mask/QC pieces.
Platform-specific columns are preferred; generic
columns are accepted when one row uses a single active platform or the same
annotation should be reused.

The default VALIS alignment backend has a stricter, independent requirement:
when a row runs `align`, both
`merscope_cortical_depth_annotation_geojson` and
`xenium_cortical_depth_annotation_geojson` must be present even if
`cortical_depth_enabled=false`. Each combined file must contain one or more
role-labelled pial lines and exactly one shared tissue-edge line. VALIS unions
the pial/edge pieces, subtracts every exclusion polygon, and ignores WM,
ribbon, and all other roles. A file made from the
[atlas lines](stages/ccf-registration.md#automatic-cortical-depth) needs no
tissue edge: its brain outline is the tissue. VALIS does not accept the separate-file aliases for
this mask. The legacy Spateo backend retains its previous behavior and does
not require these files.

| Column pattern | Description |
|----------------|-------------|
| `<platform>_cortical_depth_annotation_geojson` | Combined GeoJSON with role-labelled pial, tissue-edge, optional WM, and optional mask features. `<platform>` is `merscope` or `xenium`. Generic alias: `cortical_depth_annotation_geojson`. |
| `<platform>_pial_boundary_geojson` | Pial boundary polyline. Generic alias: `pial_boundary_geojson`. |
| `<platform>_wm_boundary_geojson` | Optional gray/white matter boundary polyline. Aliases include `grey_white_boundary_geojson`, `gray_white_boundary_geojson`, and `gm_wm_boundary_geojson`. |
| `<platform>_side_boundaries_geojson` | Tissue-edge polyline. New piece-aware annotations should contain exactly one edge line. Generic alias: `side_boundaries_geojson`. |
| `<platform>_exclusion_masks_geojson` | Optional exclusion polygons for tears, folds, vessels, or artefacts. Generic alias: `exclusion_masks_geojson`. |
| `<platform>_cortical_ribbon_geojson` | Optional complete ribbon polygon. Generic alias: `cortical_ribbon_geojson`. |
| `<platform>_cortical_depth_boundary_frame` | Optional frame of this platform's depth annotations: `native` (drawn on the section itself) or `aligned` (the pair's fixed-section frame). Blank inherits `--cortical_depth_boundary_frame` (default `native`). Generic alias: `cortical_depth_boundary_frame`. See [Coordinate frame](stages/cortical-depth.md#coordinate-frame). |

### Distance-from-object annotation columns

When object distance is enabled, each active platform must provide a registered
polygon GeoJSON. The viewer export contains a user-provided `object_type` and a
stable `object_id` for each polygon. Coordinates must already match the cells;
this stage performs no registration.

| Column pattern | Description |
|----------------|-------------|
| `<platform>_distance_object_annotation_geojson` | Registered object polygon GeoJSON for `merscope` or `xenium`. Aliases include `<platform>_distance_from_object_annotation_geojson`, `<platform>_object_annotation_geojson`, and `<platform>_plaque_annotation_geojson`. |
| `distance_object_annotation_geojson` | Generic single-platform/shared annotation path. The same `distance_from_object`, `object`, and `plaque` aliases are accepted. |

### Aliases

`merscope_zarr_path` is accepted as an alias for `merscope_spatialdata_path`
for backwards compatibility.

## Validation rules

From [workflows/main.nf](../workflows/main.nf):

- Every row must have a non-empty `pair_id`.
- In `analysis_mode=paired`, the row must provide **either**
  `merscope_dir` **or** `merscope_spatialdata_path`, and **either**
  `xenium_dir` **or** `xenium_spatialdata_path`.
- In `analysis_mode=merscope`, only MERSCOPE source/cache columns are
  required.
- In `analysis_mode=xenium`, only Xenium source/cache columns are required.
- In `analysis_mode=atera`, the row must provide `atera_dir` or
  `atera_spatialdata_path`. It runs the native segmentation route; stages and
  options it does not cover are refused when the row sets them (see
  [ATERA rows](configuration.md#atera-rows)); the global switches of those
  stages are ignored on ATERA rows with a log note. Preflight checks every row before
  any task starts, so one refused ATERA row stops the whole run, including the
  other rows of a mixed samplesheet.
- Blank row-level analysis, alignment, optional-analysis, or stage settings inherit the matching Nextflow
  parameter. Row-level `only_stage` overrides row-level `start_stage` and
  `stop_stage`; when a row sets either start/stop column, the global
  `--only_stage` fallback is ignored for that row.

The Python-side parser lives in
[src/merxen/io/samplesheet.py:52](../src/merxen/io/samplesheet.py#L52). It is
used by unit tests and can be invoked directly by scripts, but the Nextflow
workflow parses the CSV itself.

## Atera rows

One row per ROI: each Atera ROI has its own micron frame, so two ROIs of one
slide are unrelated datasets. Name the row by an alias, never by the run,
slide, region or instrument names of the ROI folder. An Atera row runs the
native segmentation route (the vendor cells; no Cellpose or ProSeg) through
clustering, and on to MENDER with `mender_enabled=true`:

```csv
pair_id,analysis_mode,atera_dir,atera_spatialdata_path,mender_enabled
EXAMPLE02,atera,$MERXEN_ATERA_RAW_ROOT/<dataset>/outs,/path/to/cache/EXAMPLE02_atera_source.zarr,true
```

`atera_spatialdata_path` is the build's source store; a restart from a later
stage always reads the published latest store of the row, never this path.
The stages, the analysis layer (`original_seg` only) and what is refused for
ATERA rows are listed under [ATERA rows](configuration.md#atera-rows).

(Write real paths in the samplesheet; `$MERXEN_ATERA_RAW_ROOT` stands for the
`.env` location here.) The build's options and the store it writes are
described in [Stage 1 — Atera](stages/spatialdata-build.md#atera).

## Minimal example

Paired mode with the default VALIS backend:

```csv
pair_id,analysis_mode,enable_alignment,merscope_dir,xenium_dir,merscope_cortical_depth_annotation_geojson,xenium_cortical_depth_annotation_geojson
EXAMPLE01,paired,true,/path/to/merscope/EXAMPLE01/region_R1,/path/to/xenium/EXAMPLE01,/path/to/EXAMPLE01_merscope.geojson,/path/to/EXAMPLE01_xenium.geojson
```

All other columns fall back to defaults.

Xenium-only mode:

```csv
pair_id,analysis_mode,enable_alignment,xenium_dir,xenium_spatialdata_path,xenium_channels,xenium_min_qv
EXAMPLE01,xenium,false,/path/to/xenium/EXAMPLE01,/path/to/cache/EXAMPLE01_xenium.zarr,"DAPI,18S",20
```

The row-level `analysis_mode` is enough to run this alongside paired or
MERSCOPE-only rows in the same file. MERSCOPE-only rows are analogous: provide
`merscope_dir` or `merscope_spatialdata_path` and set `analysis_mode=merscope`.

MERSCOPE-only row on a beaded coverslip, with bead removal on for this row
only (planes `1`-`6`, raw TIFFs):

```csv
pair_id,analysis_mode,merscope_dir,merscope_z_range,merscope_bead_removal
EXAMPLE05,merscope,/path/to/merscope/EXAMPLE05,1-6,true
```

Cortical-depth example for a Xenium-only row:

```csv
pair_id,analysis_mode,cortical_depth_enabled,xenium_spatialdata_path,xenium_pial_boundary_geojson,xenium_wm_boundary_geojson,xenium_exclusion_masks_geojson
EXAMPLE04,xenium,true,/path/to/cache/EXAMPLE04_xenium.zarr,/path/to/EXAMPLE04_pia.geojson,/path/to/EXAMPLE04_wm.geojson,/path/to/EXAMPLE04_exclusions.geojson
```

Object-distance example using an already cortical-annotated Xenium zarr:

```csv
pair_id,analysis_mode,distance_from_object_enabled,distance_from_object_segmentations,only_stage,xenium_spatialdata_path,xenium_distance_object_annotation_geojson
BLOCK_01,xenium,true,"proseg,original,cellpose",distance_from_object,/path/to/BLOCK_01_xenium.zarr,/path/to/BLOCK_01_xenium_objects.geojson
```

For paired cohorts, `pair_id` must be the tissue-block identifier used for the
near/far blocking factor. Give each block its own row and platform-specific
object GeoJSON.

GASTON-only example using previously published clustering outputs:

```csv
pair_id,analysis_mode,only_stage,gaston_enabled,gaston_segmentations,gaston_domain_mode,gaston_num_domains,xenium_spatialdata_path
BLOCK_02,xenium,gaston,true,proseg_hybrid,fixed,6,/path/to/BLOCK_02_xenium.zarr
```

The workflow resolves the expected clustered H5AD from `--outdir` and verifies
the clustered table in the latest zarr before launching any GASTON tasks.

## Full example

```csv
pair_id,analysis_mode,enable_alignment,analysis_segmentation,start_stage,stop_stage,only_stage,merscope_dir,merscope_spatialdata_path,merscope_image_prefix,merscope_z_range,merscope_transform_path,merscope_channels,xenium_dir,xenium_spatialdata_path,xenium_channels,xenium_min_qv,merscope_voxel_layers,xenium_voxel_layers,xenium_spec_path
EXAMPLE01,paired,true,both,,,,/path/to/merscope/EXAMPLE01,/path/to/cache/EXAMPLE01_merscope.zarr,,1-6,,"DAPI,PolyT",/path/to/xenium/EXAMPLE01,/path/to/cache/EXAMPLE01_xenium.zarr,"DAPI,18S",20,7,2,
EXAMPLE02,merscope,false,reseg,segment_nuclei,enrich,,/path/to/merscope/EXAMPLE02,,,,,"DAPI,PolyT",,,,,7,,
EXAMPLE03,xenium,false,original_seg,,,visualize,,,,,,,/path/to/xenium/EXAMPLE03,,"DAPI,18S",20,,2,
```

Row 1 uses cached SpatialData zarrs if they already exist. Row 2 runs only
MERSCOPE from nuclei and cell segmentation through enrichment. Row 3 runs only the Xenium
visualization stage, reading prior outputs from `--outdir`.

## Tips

- Quote any list-valued field that contains commas (`merscope_channels`,
  `xenium_channels`).
- Leave a field empty (`,,`) to fall back to the Nextflow default.
- Prefer absolute paths. Relative paths are resolved from the shell that ran
  `nextflow`, not from the work directory.
- When `.vzg2` is the only MERSCOPE source, use `only_stage=build`. Vizgen does
  not publish a decoder for VZG2 transcript-coordinate tiles, so
  transcript-dependent segmentation and QC cannot run without the original
  `detected_transcripts.csv` or `detected_transcripts.parquet`.
- A partial region export containing one `.vzg2` plus a sibling
  `detected_transcripts.csv` or `detected_transcripts.parquet` can run the full
  pipeline even when the mosaic TIFFs are absent. MerXen reads the image from
  VZG2 and the canonical transcript coordinates from the external table.
- Turn `merscope_bead_removal` on only for beaded coverslips: the build fails
  on a dataset in which it finds no beads. Do not pool corrected and
  uncorrected samples for PolyT/DAPI intensity features.
- Keep one samplesheet per batch. Nextflow runs all rows in parallel up to the
  executor limit.

## Manual-registration samplesheet

The standalone [manual landmark registration](stages/manual-registration.md)
workflows (`workflows/manual_registration_prepare.nf` and
`workflows/manual_registration_register.nf`) read a **different** sheet: one row
per image pair with `id`, `reference_image` and `moving_image` plus optional
scene, channel, pixel-size, preset, settings and label columns. None of the
columns above apply to it. The column table, defaults and validation are in
[Inputs and samplesheet](stages/manual-registration.md#inputs-and-samplesheet);
the template is `workflows/samplesheet.manual_registration.example.csv`.
