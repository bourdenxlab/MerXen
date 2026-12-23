# Allen CCF registration

Matches one mouse section to the Allen Common Coordinate Framework (CCFv3,
2020 annotation) without any manual step. It works on Xenium and MERSCOPE, on
coronal and sagittal sections, on whole sections and on hemisections.

For every section the stage finds the plane (position and all three angles) and
a smooth, invertible in-plane warp. From these it writes:

- the region of every cell, at four levels of the Allen hierarchy;
- the CCF coordinate of every cell and every transcript;
- region borders for the interactive viewer;
- pia and white-matter lines, which let [cortical depth](cortical-depth.md) run
  without a hand-drawn annotation.

The stage is off by default and accepts mouse rows only.

## Set up the reference once

```bash
merxen prepare-ccf-reference --raw-dir /path/to/ccf_raw --output-dir /path/to/ccf_prepared --download
```

This downloads about 4.5 GB of public files, checks each against a pinned
checksum, and writes about 8.5 GB. It needs a GPU with about 7 GB free, or
`--device cpu`. The sources are the Allen CCF 2020 annotation and terms, the
CCF 2017 cortical coordinates, a Nissl volume aligned to the CCF, and the
CCF-registered cells of five MERFISH brains of the Allen Brain Cell Atlas.

The Allen data are free for non-commercial use under the
[Allen Institute terms](https://alleninstitute.org/terms-of-use/). They are
never part of this repository or of its containers.

## Run

```bash
nextflow run workflows/main.nf \
  --samplesheet samples.csv --species mouse --outdir results \
  --ccf_registration_enabled true \
  --ccf_reference_dir /path/to/ccf_prepared \
  --cortical_depth_enabled true \
  --spatial_gene_analysis_transcript_analysis_enabled false
```

The last switch is needed for rows without hand-drawn annotations: the
transcript patterns of [spatial gene analysis](spatial-gene-analysis.md) run
before the registration and need a pia and a tissue edge from the samplesheet.

The stage `register_ccf` runs after clustering, because it needs the WMB
subclass labels, and before cortical depth. The labels come from map-first
clustering, the mouse default, which has its own references. The run stops at
the start unless these parameters are set, usually in the site config
([annotation settings](../configuration.md#reference-based-annotation-in-development)):

| Parameter | Contents |
|-----------|----------|
| `annotation_wmb_h5ad_dir` | WMB-10Xv3 `*-raw.h5ad` files. |
| `annotation_wmb_metadata_dir` | WMB cell metadata and taxonomy tables. |
| `annotation_wmb_mapping_stats_path` | Allen precomputed statistics. |
| `annotation_wmb_selfmap_test_cells_path` | Cells held out of the marker training, while `annotation_resolvability` is on. |

To add the registration to finished results, append
`--start_stage register_ccf --stop_stage compute_cortical_depth`. Of the
parameters above, only the last one is then checked.

Re-running clustering rewrites its tables without the CCF columns. Run
`register_ccf` again afterwards.

## How it works

1. **Plane.** Reference cells give the probability of every cell type at every
   CCF position. The stage scores planes over the whole brain, in each
   orientation, by how well they explain the types of the section's cells, and
   refines the best ones. No starting guess is needed.
2. **Warp.** The plane and a smooth in-plane deformation are then refined
   together against the region annotation, the tissue outline and, with a small
   weight, the nuclear image. The deformation cannot fold, so every section
   point has exactly one CCF position and the reverse.
3. **Outline.** Edges where the scan cut through tissue are recognised and do
   not pull on the fit.
4. **Flagged tissue.** Folds, damage, debris and loose tissue are found, left
   out, and the section is fitted again without them ([below](#flagged-tissue)).
5. **Cortex.** The isocortex comes from the atlas. Its outer line follows the
   observed tissue edge; where the scan cut the surface off, the line is the
   atlas estimate and the cells below it are flagged.

## Flagged tissue

Some parts of a section should not get a region or a cortical depth. The stage
looks for them after a first fit and gives their cells a reason instead. The
tissue around them is labelled as usual.

| Reason | What is found | Evidence |
|--------|---------------|----------|
| `fold` | Tissue lying on itself, as where the cortex folded inwards. | A broad area whose nuclear image is brighter than its nuclei explain. |
| `debris` | Fibres, dust and glue spots on the tissue. | Small, sharp glare that nuclei do not explain. |
| `altered_tissue` | Scars, lesions, and flaps from another place. | Cell types that fit neither the atlas position nor any position nearby. |
| `extra_tissue` | A loose piece, such as a strip of a neighbouring section. | A separate piece of which most cells lie outside the atlas brain. |
| `manual` | An `exclude` polygon of the [hints file](#correct-a-match). | |

A flagged cell or transcript

- keeps its CCF coordinate, so its place can still be looked up;
- has the region `excluded` at every level and `ccf_parcellation_index` -1;
- has no cortical depth: `cortical_depth_annotation` is `excluded` and
  `cortical_depth_qc_flag` is `flagged_tissue`. The pia and white matter run on
  over a fold, debris or altered tissue, so the depth beside it does not change.

The last point applies to the [automatic lines](#automatic-cortical-depth), and
to a combined export of them from the viewer. A hand-drawn annotation does not
know the flagged areas, so its cells keep their depth: leave them out with
`ccf_excluded`.

The summary lists the number of areas, their size and their cells per reason
under `quality.flagged`, and the log has a warning. If more than 10 % of the
cells are flagged, the match gets the status `review`.

Look at the areas in the viewer (**Show Region Borders**). A flag means
"different from what the atlas and the nuclei explain", not "artefact": a real
lesion, infarct or tumour is flagged `altered_tissue` as well. To take a flag
back, draw a `keep` polygon in the hints file. Lines exported from the viewer
before that still hold the old area: load the new lines and export again. To switch the search off, use
`--ccf_flag_artifacts false`; `exclude` polygons still work.

## Accuracy

Measured on sections of reference brains left out of the reference, against
their published CCF coordinates:

| Sections | Median distance per cell |
|----------|--------------------------|
| Coronal | about 65-240 um, up to about 300 um at the olfactory tip |
| Sagittal | about 150-240 um |

About 80-95 % of the cells fall in the right division (such as Isocortex or
TH) and 55-90 % in the right structure (such as VISp or CA1). The published
coordinates have errors of their own, which these numbers include. Therefore:

- Results at division level are reliable; check small structures by eye.
- `ccf_border_distance_um` lets an analysis leave out cells near a border.
- The atlas is mirror-symmetric, so the stage cannot tell left from right.
  `ccf_ml_mm` separates the hemispheres of a section, but which one is the left
  is unknown (`hemisphere_known: false` in the summary).

## Quality status

| Status | Meaning |
|--------|---------|
| `pass` | No sign of a problem. |
| `review` | Look at the borders in the viewer. The summary lists the reasons: a low score, another plane that fits nearly as well, an outline that does not match, strong local deformation, or a plane that stopped at the limit of your position hint. |
| `fail` | The plane explains the cells no better than chance. The columns are written with this status, but no automatic cortical lines are, so cortical depth is skipped. |

The limits are provisional. They come from the held-out reference sections.

## Correct a match

Give the row a `ccf_hints_json` file and run the stage again. Every field is
optional:

```json
{
  "orientation": "coronal",
  "position_mm": 6.8,
  "position_tolerance_mm": 0.6,
  "landmarks": [{"xy_um": [3120.0, 4480.0], "ccf_mm": [6.8, 2.1, 7.3]}],
  "exclude": [[[0, 0], [900, 0], [900, 5000], [0, 5000]]],
  "keep": [[[4000, 4000], [4600, 4000], [4600, 4500], [4000, 4500]]]
}
```

| Field | Meaning |
|-------|---------|
| `orientation` | `coronal` or `sagittal`. |
| `position_mm` | Plane position: CCF AP for coronal sections, distance from the midline for sagittal ones. Needs `orientation`. |
| `position_tolerance_mm` | The plane stays this close to `position_mm`, also while the warp is fitted. If it stops at that limit, the cells disagree with the hint and the match gets the status `review`. |
| `landmarks` | Section points (microns) and their CCF position (AP, DV, ML in mm, from the anterior dorsal corner). A few good ones pull on the plane and the warp; a single wrong one is outvoted. |
| `exclude` | Polygons in section microns to ignore, such as part of a neighbouring section. Their cells take no part in the match, and the area they leave counts as unknown, not as empty glass. They are flagged with the reason `manual`. |
| `keep` | Polygons in which nothing is [flagged automatically](#flagged-tissue). |

`visualign.json` and `section_s001.png` open in QuickNII and VisuAlign, to
inspect the match there.

## Outputs

`${outdir}/<pair_id>/<platform>/register_ccf/register_ccf_out/`. The same files
are kept in the store's `ccf_registration/` folder, so a copied store can be
viewed with its borders.

| File | Contents |
|------|----------|
| `ccf_registration_summary.json` | Orientation, position, angles, quality values, status and reasons. |
| `ccf_transform.json`, `ccf_displacement.npz` | The mapping in both directions; load it with `merxen.ccf_registration.bundle.load_fit`. |
| `ccf_regions_<level>.geojson` | Region outlines in section microns, for `category`, `division`, `structure` and `substructure`. |
| `ccf_cortical_annotation.geojson` | Pia, white matter and cortical ribbon per hemisphere. Named `*.rejected.geojson` after a failed match. |
| `ccf_flagged_areas.geojson` | Outlines of the [flagged tissue](#flagged-tissue) with their reason; empty if there is none. |
| `visualign.json`, `section_s001.png` | QuickNII / VisuAlign export. |

Columns added to every cell table that has positions. The `*_aligned_nonrigid`
copy of a table lies in the frame of the paired section, where this match does
not apply: it takes the columns of its native table, cell by cell. A table
without either keeps no CCF columns of an earlier run. The prefix `ccf_`
belongs to this stage: any other table column that starts with it is removed.

| Column | Contents |
|--------|----------|
| `ccf_ap_mm`, `ccf_dv_mm`, `ccf_ml_mm` | CCF position in mm. |
| `ccf_parcellation_index` | Allen parcellation index; 0 outside the brain, -1 in flagged tissue. |
| `ccf_category`, `ccf_division`, `ccf_structure`, `ccf_substructure` | Region acronyms; `excluded` in flagged tissue. |
| `ccf_region_snapped` | The cell lies just outside the atlas brain and took the nearest region. |
| `ccf_border_distance_um` | Distance to the nearest region border; empty in flagged tissue and for a cell more than about 1 mm from the tissue. |
| `ccf_pia_estimated` | Cortical cell whose nearest pia is an atlas estimate, because the scan cut the surface off or `extra_tissue` or an `exclude` polygon lies there. |
| `ccf_excluded` | In [flagged tissue](#flagged-tissue). |
| `ccf_exclusion_reason` | `fold`, `debris`, `altered_tissue`, `extra_tissue`, `manual`, or `none`. |
| `ccf_match_status` | `pass`, `review` or `fail`. |

Transcripts gain `ccf_ap_mm`, `ccf_dv_mm`, `ccf_ml_mm` and
`ccf_parcellation_index`, which makes the transcripts about a quarter larger on
disk. `--ccf_annotate_transcripts false` leaves them out, and removes those of
an earlier run, which would no longer agree with the cells.

Use the saved mapping on other points of the section:

```python
from merxen.ccf_registration.bundle import load_fit
from merxen.ccf_registration.fit import ccf_to_section, section_to_ccf

fit, summary = load_fit("results/S1/xenium/register_ccf/register_ccf_out")
ccf_mm = section_to_ccf(fit, xy_um)
xy_um, off_plane_um = ccf_to_section(fit, ccf_mm)
```

`off_plane_um` is the distance of each CCF point from the section plane, in
microns.

## Automatic cortical depth

With both stages enabled, a row without its own annotation columns uses the
automatic lines. A hand-drawn annotation always wins, and such a row does not
wait for the registration, so it gets its depth even if the match fails. Depth
is computed for the isocortex only. Cells outside the cortex are labelled
`white_matter` or `other_brain` from the atlas.

A section without isocortex, or with a failed match, is skipped instead of
causing an error:

- `cortical_depth_skipped.json` gives the reason.
- Depth columns of an earlier run are removed from the tables, because their
  lines no longer apply.
- [Distance from object](distance-from-object.md) selects grey matter by these
  columns. It records `"status": "skipped"` and writes no pseudobulk. MENDER
  and GASTON still run.

A separate exclusion file, for example around a tear, can be combined with the
automatic lines and applies to both hemispheres. It must be drawn in the native
frame. A white-matter or ribbon file needs a pia with it.

To adjust the lines, open the store in the viewer, click **Load Pia/WM Lines**,
edit, export, and pass the file as `<platform>_cortical_depth_annotation_geojson`.
Other stages read the same column:

- **VALIS alignment** and **transcript spatial-gene analysis** take the atlas
  outline of the brain, minus the exclusions, as the tissue. You do not need to
  draw a tissue edge. One closed `side` line around the tissue replaces the
  outline, if that is wrong; an open one is ignored with a warning.

## Limits

- Mouse only, and only with WMB subclass labels (map-first annotation). Rows
  with `clustering_squidpy_mode=legacy` are refused at the start.
- The plane is flat. A section that was torn or folded into parts that moved
  independently needs `exclude` polygons.
- [Flagged tissue](#flagged-tissue) is careful, not complete. Two reviewers
  marked damage on five sections that were not used to set its limits. All 8
  areas the stage flagged there touched a marked one (1 of them only in part),
  but it found 6 of the 25 marks both reviewers made, and 4 of the 9 they were
  certain about. It misses faint fibres over intact cells, thin pleats, cracks,
  tufts of meninges, tissue pressed tightly against the section, and a flap of
  the other hemisphere at the midline. Add `exclude` polygons for these.
- Missing tissue has no cells to flag. Where the outer cortex is torn off, the
  pia follows the torn edge, and the depth of the cells below it is too small.
- Where the scan cut off the surface, the estimated pia can step by up to about
  200 um at the end of the cut. `ccf_pia_estimated` marks the cells below it.
- A plane that is slightly off shows first where regions change quickly from
  front to back, such as CA1 to CA3 in the ventral hippocampus.
- The automatic pia lies up to about 40 um outside the outermost cells.
