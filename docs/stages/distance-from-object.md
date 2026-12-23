# Distance from object

`distance_from_object` is an opt-in terminal analysis stage for registered
polygon objects such as amyloid plaques or tau tangles. It annotates cell
centroids with distance to the nearest polygon edge, creates grey-matter-only
near/far pseudobulks, and runs paired PyDESeq2 across tissue blocks.

No image registration is performed here. Object GeoJSON and cell coordinates
must already share the same registered coordinate system.

## Coordinate frame

The frame of the object GeoJSON is not configurable yet. Cells are read from
the table's `obsm['spatial']` when present, which for the native tables this
stage reads is the section's native frame. On an aligned MERSCOPE store (with
`*_aligned_nonrigid` elements after [alignment](alignment.md)), a table
without `obsm['spatial']` (such as `table_MOSAIK_cellpose` of the current
stores) would instead be read from the aligned shape element, so one run
would mix native and aligned cells against the same objects. That case is
refused with `BoundaryFrameMismatchError`; run the stage for `proseg` /
`original`, whose tables carry `obsm['spatial']`, or on a store without
aligned elements. Written-back tables keep their native element as their
SpatialData region. An explicit object-frame setting, as for
[cortical depth](cortical-depth.md#coordinate-frame), is a planned follow-up.

## Required inputs

Each active platform needs:

- a GeoJSON containing one Polygon or MultiPolygon feature per object;
- `object_type` (the user-provided class/name) and a unique `object_id` on each
  feature; and
- `cortical_depth_annotation` in each selected cell table, normally written by
  `compute_cortical_depth` with the values `grey_matter`, `white_matter`,
  `outside_brain`, `excluded` and, with atlas lines, `other_brain`.

The napari comparison viewer can create, validate, export, and reload the
object GeoJSON. Use the samplesheet columns
`merscope_distance_object_annotation_geojson` and
`xenium_distance_object_annotation_geojson`. The generic
`distance_object_annotation_geojson` alias is useful for single-platform rows.

When cortical depth and object distance are enabled in the same run, MerXen
automatically writes tissue annotations to all distance-analysis tables before
calculating distances. For a stage-only rerun, the selected tables must already
contain `cortical_depth_annotation`.

## Segmentation branches

The default is all three requested branches:

| Config name | SpatialData table | Shape layer |
|-------------|-------------------|-------------|
| `proseg` | `table_MOSAIK_proseg` | `MOSAIK_proseg` |
| `original` | `table_original` | vendor cell boundaries |
| `cellpose` | `table_MOSAIK_cellpose` | `MOSAIK_cellpose` |

The old distance-analysis names `reseg`, `original_seg`, and `proseg_mask`
remain accepted aliases for `proseg`, `original`, and `cellpose`,
respectively. `proseg_geometry_assignment` is a separate optional branch: it
means geometric assignment to `MOSAIK_proseg`, not the Cellpose prior.

## Distance and proximity rules

For every cell centroid, MerXen finds the nearest object polygon boundary.
It records both unsigned edge distance and signed distance (negative inside a
polygon), the nearest object ID/type, nearest boundary point, inside/outside
status, and a QC flag.

Default bins preserve the source analysis:

| Label | Rule |
|-------|------|
| `near` | inside an object, or edge distance `< 50 µm` |
| `middle` | `50 µm <= distance < 100 µm` |
| `far` | `100 µm <= distance <= 200 µm` |
| `beyond_max` | distance `> 200 µm` |

All bins remain in per-cell metadata. Only `grey_matter` cells labelled
`near` or `far` enter pseudobulk differential expression; middle,
beyond-range, white-matter, and outside-brain cells are excluded from DE.

## Paired pseudobulk design

Raw gene counts are summed separately for near and far cells within each
`pair_id`. Here `pair_id` is the biological tissue-block identifier and is the
paired blocking factor, not a technical replicate ID.

MERSCOPE and Xenium are analysed separately. Within each platform and
segmentation branch, only blocks having both a near and a far pseudobulk are
retained. PyDESeq2 uses:

```text
design:   ~ pair_id + proximity
contrast: proximity, near, far
```

No reclustering is performed and existing table annotations are preserved.

## Running

Run cortical annotation and object distance together:

```bash
nextflow run workflows/main.nf \
    --samplesheet samples.csv \
    --cortical_depth_enabled true \
    --distance_from_object_enabled true \
    --outdir ./results
```

Or rerun only object distance against previously annotated durable zarrs:

```bash
nextflow run workflows/main.nf \
    --samplesheet samples.csv \
    --distance_from_object_enabled true \
    --only_stage distance_from_object \
    --outdir ./results
```

## Outputs

Per pair and platform, `distance_from_object_out/` contains a normalized copy
of the registered object GeoJSON and, for each segmentation, a per-cell
Parquet sidecar, near/far pseudobulk H5AD and sample CSV, spatial QC plots, and
a JSON summary. When table writing is enabled, the distance columns are also
added to the existing SpatialData tables in place.

When cortical depth was skipped because the
[atlas registration](ccf-registration.md#automatic-cortical-depth) gave no
cortical lines, no cell is known to lie in grey matter. The stage then writes
only the summary, with `"status": "skipped"`, and the cohort analysis leaves
the section out.

After all pair-level tasks finish, each platform gets a cohort directory with
paired pseudobulk counts, sample metadata, PyDESeq2 CSV/Parquet results,
PNG/PDF volcano plots, and a summary recording completed or skipped branches.
Branches with fewer than `distance_from_object_min_pairs` complete blocks are
reported as skipped rather than producing invalid statistics.
The cohort branch list is the union of segmentations actually annotated for
that platform, including row-level samplesheet overrides, rather than a second
read of the global fallback parameter.
