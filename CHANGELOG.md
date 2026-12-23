# Changelog

All notable changes to MerXen are recorded here. The format follows
[Keep a Changelog 1.1.0](https://keepachangelog.com/en/1.1.0/), and MerXen
uses [Semantic Versioning 2.0.0](https://semver.org/spec/v2.0.0.html).
[Versioning and releases](docs/versioning.md) says what counts as a major,
minor or patch change for this pipeline and how a release is made.

A commit or pull request that changes what the pipeline does, how it is
configured or what it writes adds its entry under [Unreleased] (CI checks pull
requests and the pre-push hook checks pushes to `main`; the `skip-changelog`
label, or `MERXEN_SKIP_CHANGELOG=1` for a push, exempts a change with nothing
users would notice). A release turns [Unreleased] into the release's section.

## [Unreleased]

### Highlights

- **Every cell keeps its labels.** Map-first annotation no longer withholds labels from a whole sample and segmentation because of the dataset gate, the panel's trust state or real-data QC. What those checks find is written into every cell's metadata (`qc_*` columns), and the previous answer is kept in new `*_strict` columns, so you choose later which cells and which label level to trust ([filtering cells by confidence](docs/annotation-filtering.md)). This changes the meaning of documented label-table columns: a major release.

### Added

- **Dataset QC on every cell.** The label table and the clustered table's `obs` gain `qc_dataset_level` (the gate's level, now advisory), `qc_dataset_max_level` (the deepest label level the dataset's QC supports), `qc_dataset_warnings` (every gate and QC reason as a token ending in `_fail` or `_warn`), `qc_panel_trust`, and the gate's numbers (`qc_frac_ge30`, `qc_broad_coverage_*` for human; `qc_g1_density_ratio` to `qc_g5_spillover_rate` for mouse) ([outputs](docs/outputs.md)).
- **The strict view.** `ct_<level>_status_strict`, `ct_final_level_strict`, `ct_final_name_strict` and `exclude_hard_strict` hold exactly what the enforced gate, panel trust and QC would have left (the label table version 1 meaning), and the resolve summary gains a `strict` block per sample.
- **`merxen.annotation.filtering.select_cells`.** One call picks the cells to analyse at a label level: by status, by whether the dataset's QC supports that level, by dataset warning tokens, by per-cell flags, or in the strict view ([filtering cells by confidence](docs/annotation-filtering.md)).
- **Status `unmappable`.** A cell with no reference call at all (no primary mapping for the sample; at `seaad_subclass`, no SEA-AD mapping) has this status instead of `not_attempted_gate`.
- **Allen CCF registration of mouse sections.** The new optional stage `register_ccf` matches a coronal or sagittal Xenium or MERSCOPE section to the Allen CCFv3 without a manual step, from its cell types, tissue outline and nuclear image. Every cell gains its region at four levels and its CCF coordinate, every transcript its coordinate and region, and the stage writes region borders, a two-way mapping and quality values. Turn it on with `--ccf_registration_enabled true` and `--ccf_reference_dir`, after running `merxen prepare-ccf-reference` once ([Allen CCF registration](docs/stages/ccf-registration.md)).
- **Folds, damage and loose tissue are flagged, not labelled.** `register_ccf` finds folds, debris, altered tissue and pieces of a neighbouring section from the nuclear image and the cell types. Their cells keep their CCF coordinate but get the region `excluded`, a reason (`ccf_exclusion_reason`) and no cortical depth; the tissue around them is labelled as usual. A `keep` polygon in the hints file takes a flag back, and `--ccf_flag_artifacts false` turns the search off ([flagged tissue](docs/stages/ccf-registration.md#flagged-tissue)).
- **Cortical depth without hand-drawn lines.** With the atlas registration on, a mouse row without its own annotation takes its pia, white-matter and ribbon lines from the atlas. A hand-drawn annotation still wins, and its depth does not wait for the registration. A section without isocortex or with a failed match is skipped, not failed: depth columns of an earlier run are removed, `distance_from_object` records `skipped`, and MENDER and GASTON still run. The registration changes no task input of rows that do not use it, so it does not re-run their cached tasks on `-resume`.
- **Scheduling plan.** Document the proposed overlap of CPU analysis with GPU segmentation, avoidable resource/grouping barriers, and maintenance resume safeguards. This is a plan only; runtime behavior is unchanged ([plan](docs/plans/workstation-task-scheduling-plan.md)).

### Changed

- **The dataset gate, panel trust and real-data QC are advisory.** With a `failed` or `broad_only` gate, a `refused` or `broad_only` panel, a real-data QC gate cap or a withheld level, every level is still resolved from the cell's own evidence: `ct_<level>_name` is filled, `ct_<level>_status` is the cell's own status (`not_attempted_gate` now appears only in the strict columns), and `exclude_hard` marks only off-table cells and cells implausible at every level. The label table is version 2. Downstream steps follow: the map-first hierarchy keeps leaves (`ct_leaf`, `subcluster_label`) and records the advisory gate in `uns` (`leaves_advisory_broad_only`); MENDER runs on every dataset with assigned states; cross-platform statistics are made at every level and tagged with the advisory restriction (`advisory_level`, reasons; MENDER's `cross_platform_advisory_reasons`); the report draws leaf dotplots and leaf composition for every dataset, its gate and panel banners say the labels are kept, and leaf composition rows of a dataset whose gate is not full are `advisory_gate_not_full` (was `withheld_for_comparison`); the end-of-run summary lists those datasets as "datasets with QC warnings (labels kept)". `mouse_gate.g1_effect`, `real_qc.registration_g1_effect` and `annotation_marker_consistency_broad_only` now only change the advisory level. The segmentation-comparison acceptance script reads label tables through the strict columns, so its results keep their meaning. A resumed run re-runs annotation RESOLVE and everything after it.
- **Refused panels are mapped.** A declared panel that is refused (gene IDs not resolved, or fewer resolved genes than `min_mapped_genes`) is mapped on the genes that resolve; its labels are kept and marked `qc_panel_trust = refused`, the advisory gate is `failed` and the strict view leaves its cells `not_attempted_gate`. Only a panel with no resolved gene gets no bundle and is not mapped; its cells are `unmappable`, `required_bundles.json` lists it under `unmappable`, the map manifest and resolve summary under `unmappable_panels`, and the end-of-run summary has a new "unmappable panels" line. A refused SEA-AD second vote stays out of the human vote (degraded mode `whb_only`), but its calls are written (`mmc_seaad_*`). `merxen annotate` maps a refused panel with or without `--allow-refused-panel`; the flag now only lets an unmappable panel through without an error. A resumed run re-runs every panel step once (cheap), builds and maps the bundles of panels that were refused, and leaves the other mappings cached.
- **Registration G1 only warns by default.** The dataset gate no longer fails a section whose cells sit on only slightly more transcripts than random points (density ratio below 1.5) or whose segmentation is shifted by more than 5 µm; the gate records G1's signal status `fail` and a warning reason instead, and the section keeps its labels. A sparse mouse section with no shift at all lost every label to this rule. New setting `mouse_gate.g1_effect` (`warning`, or `gate_failed` for the previous mouse behaviour); the human `real_qc.registration_g1_effect` default is `warning` again ([configuration](docs/configuration.md)). Because the annotation configuration changes, a resumed run re-runs its annotation steps.

### Fixed

- **The launch log no longer lists a mapmycells stage that does not run.** In `map_first` annotation (every mouse row, and human rows that select it) the standalone `mapmycells` stage is skipped unless `--annotation_mode_mapmycells_stage legacy`; the `selected stages` line and the preflight message now leave it out, and a row that starts or stops at `mapmycells` gets a warning saying where its MapMyCells calls are (`annotation_map/` and the `mmc_*` label-table columns).

- **Cortical depth ran for no row with several clustered segmentations.** With clustering and `compute_cortical_depth` (or `distance_from_object`) in the same run and more than one clustered segmentation, as with the default `analysis_segmentation = all`, cortical depth, distance from object, MENDER and GASTON of that row never started and no error said so. They now start once every segmentation is clustered.

- **Separate exclusion files with named tissue pieces.** Cortical depth and transcript spatial-gene analysis stopped with "piece_1 is missing a pial boundary annotation" when a combined annotation named its pieces otherwise and the row also had a separate exclusion file. The exclusions now apply to every piece of such a file.

### Upgrading

- **Reading labels written by this release:** `ct_<level>_name` is now filled where it used to be empty, `ct_<level>_status` no longer says `not_attempted_gate`, and `exclude_hard` no longer follows the dataset gate. To reproduce an analysis made on an earlier release, read `ct_<level>_status_strict`, `ct_final_level_strict`, `ct_final_name_strict` and `exclude_hard_strict` instead (or `select_cells(..., strict=True)`). Label tables written before this release still validate and are read as before.

## [1.1.1] - 2026-11-18

### Fixed

- **MERSCOPE transcript import.** Raw-folder builds now import supplied Parquet or CSV transcripts with the local reader if the preferred reader returns a store without points. Existing imported points are preserved. Still-missing imports fail before image projection, and unreadable required transcripts fail the build instead of being skipped, preventing an incomplete image-only store from reaching segmentation.

## [1.1.0] - 2026-11-18

### Highlights

- Map-first cell typing now covers the **hippocampal formation** on non-Atera human panels (provisional): set `anatomical_region = hippocampus` and map against a WHB reference of the 20 hippocampal-formation dissections plus SEA-AD, with the same label tables, reports and viewer bootstrap fields as frontal cortex.
- The viewer's bootstrap fields (raw calls, probabilities, five runners-up, acceptance) can now be written for map-first runs.
- Resuming an existing frontal, mouse or Atera annotation run after upgrading re-runs its later annotation steps once, with the same outputs (Atera: its whole hippocampal annotation, including the mapping). Bundles are not rebuilt.

### Added

- **Marker-consistency cap setting.** `annotation_marker_consistency_broad_only` sets the human marker-referee threshold below which the dataset gate is capped at `broad_only` (default 0.70; `0` keeps only the warning). Useful on panels where only a few marker groups can be scored. Only RESOLVE reads it; unset, nothing changes ([configuration](docs/configuration.md)).
- **Hippocampal-formation map-first annotation (provisional).** Non-ATERA human `map_first` rows with `anatomical_region = hippocampus` (for example the public Xenium hippocampus sections) are now annotated like frontal-cortex rows instead of being refused. They map on a new WHB primary, `whb_hippocampal_supc_clus` (the frontal builder on a WHB region reference of the 20 hippocampal-formation dissections, given by the new param `annotation_whb_hippocampal_region_precompute_source`), with its own held-out test set `whb_hippocampal_supc_clus_ho`, and on SEA-AD Multiregion as the second vote, whose self-map then runs on the hippocampal held-out cells. Gating is minimal: every supercluster is plausible and only the two sinks are flagged, and the frontal thresholds, floors and trust rules are reused without new calibration. Panels in the hippocampus are at most `provisional`: a family validated on frontal cortex (for example set a) is not `validated` there (its verdict is kept as a trust note), and the report shows a `PROVISIONAL region` banner. The outputs are those of the frontal route (`mmc_whb_*` / `mmc_seaad_*` label-table columns, MAP tidy files with five runners-up per level, bundles, report). The region is run-level: launch these rows on their own with `--annotation_human_region hippocampus --annotation_human_references whb_hippocampal_supc_clus,seaad_mr_panel`; preflight refuses a row whose region differs from the run's and a reference list that maps a region on another region's WHB primary. The public Xenium hippocampus samplesheet generators write `anatomical_region = hippocampus` on `map_first` rows (the DG lifespan option `map_first_frontal` is now `map_first`) ([hippocampal-formation runs](docs/stages/annotation.md#hippocampal-formation-runs-provisional)). The ATERA whole-panel hippocampal route is unchanged. Frontal launches keep the same `annotation_config.json`, reference sources and bundle build hashes, so no bundle rebuilds; on the frontal and mouse `map_first` route `ANNOTATE_REFERENCE_PREP` and `MAP` stay cached, and because annotation code changed a resumed run re-runs `ANNOTATE_RESOLVE`, the map-first hierarchy step (`COMPUTE_CPU`) and the annotation report once, with the same outputs. A resumed ATERA run re-runs its whole hippocampal annotation once: `HIPPOCAMPAL_REFERENCE`, `HIPPOCAMPAL_MAP` (the whole-panel mapping, up to 128 GB and 7 days), `HIPPOCAMPAL_RESOLVE` and `HIPPOCAMPAL_COMPUTE` all take a fingerprint of every file under `merxen/annotation`, which this change edits; its outputs are the same.
- **Viewer bootstrap fields for map-first runs.** `python -m merxen.io.annotation_predictions` also reads a map-first sample's MAP tidy files and label table (`--seaad-mmc`, `--whb-mmc`, `--labels`) and adds the `ct_seaad_subclass_*` and `ct_whb_supercluster_*` fields the viewer's "all predictions" layers and bootstrap cut-off read (raw call, conditional bootstrap fraction `bp`, aggregate probability, five runners-up) and the acceptance fields `name`, `assignment`, `accepted` and `resolution_status` from the label table, which is required; a map-first `name` is kept for cells not accepted (read it with `accepted`) and `resolution_status` holds the label-table statuses; table cells an atlas did not map keep missing values ([exploring saved bootstrap predictions](docs/annotation-bootstrap-display.md)).

## [1.0.2] - 2026-11-16

### Security

- **PyTorch in the alignment environment.** The `ALIGN` environment (`envs/environment.alignment.yml`) now installs torch 2.14.1 and torchvision 0.29.2 instead of 2.7.1 and 0.22.1, which fixes the PyTorch advisories GHSA-63cw-57p8-fm3p (code execution from untrusted checkpoint files), GHSA-rrmf-rvhw-rf47, GHSA-qfhq-4f3w-5fph, GHSA-vgrw-7cvw-pwgx and GHSA-887c-mr87-cxwp. The base and HITL GUI environments already used torch 2.14; the optional GASTON environment (`envs/environment.gaston.yml`, `containers/Dockerfile.gaston`) still pins PyTorch 2.0.1 and is not changed here. The alignment lock had not been regenerated since the base dependencies moved to torch 2.14 and cell_type_mapper 1.7.2, so it conflicted with them; it is now resolved for the environment's Python 3.12, leaves out the five git-hosted packages pip cannot install from a lock (pip takes them from the URLs their dependents declare, as in the base environment), and the environment file records the lock's checksum, so Nextflow builds a fresh `ALIGN` env on the next run with `--enable_alignment` ([development](docs/development.md#dependency-management)). The registration stack (NumPy, OpenCV, Kornia, SimpleITK, VALIS 1.2.0) keeps its versions. Because the env file and the `ALIGN` script changed, a resumed run with alignment re-runs `ALIGN` and the tasks that use its outputs (`ALIGN_QC`, `MATERIALIZE_ALIGNMENT` and, with map-first annotation, `ANNOTATE_PANEL` and its dependents) once, and VALIS's DISK/LightGlue feature matching now runs on torch 2.14, so registration transforms can differ slightly from runs on the old env. `ALIGN` also no longer exports `PYTORCH_CUDA_ALLOC_CONF=null` when `alignment_pytorch_cuda_alloc_conf` is unset (every profile but dwight): torch 2.14 aborts at import on that value.

## [1.0.1] - 2026-11-16

### Fixed

- **Interrupted tasks.** A task stopped or failed part-way no longer has its incomplete outputs reused on `-resume`. Before, a Cellpose task cut off while writing `transcripts_for_proseg.csv` was resumed as complete, and a partly written nuclei mask, ProSeg `latest_spatialdata.zarr` or build-step `*_spatialdata_path` store was reused in the same way. These steps now write a hidden `.<name>.merxen-incomplete` marker before they change those outputs and remove it after their last write; a resumed task that finds it deletes the outputs and runs the step again. The ProSeg CSV is written under a temporary name and renamed when complete. A run started at a later stage (`--start_stage`) refuses a published output that still has a marker, and the HITL seed refuses a marked source store or nuclei mask. Outputs left incomplete by earlier versions have no marker and still have to be deleted by hand ([resuming a run](docs/running-the-pipeline.md#resuming-a-run)).
- **Interrupted writes into the latest store.** ENRICH stopped part-way is now enriched again on resume, not skipped: before, a run cut off after `table_original` but before its record was written (or during the incremental nuclei layer) passed the element check and kept a store without its branch registry, model identities or alignment invalidation. ENRICH writes a `.latest_spatialdata.zarr.enrich.merxen-incomplete` marker beside the store. An element replacement stopped part-way (enrichment, mask image quantification, registration quality, clustering and the other write-backs) is rolled back to the previous element by the next writer of the store. The ATERA ProSeg stitch and Cellpose layer drop their recorded fingerprint before they write, so a stopped or `force` rebuild is not reused. ProSeg deletes and rebuilds `latest_spatialdata.zarr` under the store's write lock, and records its input files and settings: a store built before the Cellpose outputs were rebuilt, or with other ProSeg settings, is rebuilt instead of reused ([resuming a run](docs/running-the-pipeline.md#resuming-a-run)).

### Changed

- **Metro map.** The pipeline overview now shows the opt-in Atera Cellpose route: `RNA density` feeds a separate `Atera Cellpose` station, which feeds `ProSeg tiles` together with `Vendor masks` ([metro map](docs/metro-map.md)).
- **Hooks.** A push to `main` now runs the `Changelog` CI job's entry check in the pre-push hook (`scripts/run_ci_checks.sh`), since direct commits to `main` get no pull request. Push with `MERXEN_SKIP_CHANGELOG=1` when users would notice nothing ([versioning and releases](docs/versioning.md#changelog-entries)).

## [1.0.0] - 2026-11-13

The first tagged release of MerXen: `main` as of pull request #135, with release
versions added. Earlier versions (0.1.0, 0.2.0) were never released; the changes
before this release are in the merged
[pull requests](https://github.com/bourdenxlab/MerXen/pulls?q=is%3Apr+is%3Amerged)
#1–#135. The entries below are the changes made since the 0.2.0 version number
was set, mostly the reference-based cell-type annotation.

### Highlights

- **Three platforms.** MERSCOPE, Xenium (including Onboard Analysis below 2.0)
  and 10x Atera, paired or single-platform, human or mouse.
- **Segmentation from scratch.** Cellpose-SAM seeds ProSeg 3.2.0 on MERSCOPE
  and Xenium. Atera keeps its native vendor segmentation by default, with
  opt-in routes: Cellpose-prior ProSeg and tiled ProSeg seeded by the vendor
  mask. Optional steps: MERSCOPE fiducial-bead removal and Cellpose
  human-in-the-loop training with model reuse.
- **Registration.** VALIS DAPI alignment of adjacent sections with residual
  optic flow and per-cell quality, post-Xenium IF registration, and the
  standalone manual landmark registration workflows (with Zeiss CZI input).
- **Cell-type annotation is map-first.** MapMyCells against packaged references
  (WHB and SEA-AD for human, WMB for mouse), with resolvability, panel trust
  states, real-data QC and a per-pair annotation report. Legacy Leiden-then-label
  clustering is deprecated. pciSeq cell typing is optional; its batched,
  streaming mode is experimental and not yet validated.
- **Downstream analyses.** QC, cross-platform comparison, MENDER, GASTON,
  cortical depth, distance from object, MECR and spatial gene analysis.
- **Release versions.** Every launch logs its MerXen release and records it in
  `<outdir>/nextflow/merxen_versions.jsonl`, and this changelog lists the
  changes of every release ([versioning](docs/versioning.md)).

### Upgrading

- **From `main` at #135:** nothing changes but the version: a launch logs
  `MerXen 1.0.0` and appends to `<outdir>/nextflow/merxen_versions.jsonl`, and
  `merxen --version` reports it. Outputs are unchanged apart from the
  `merxen_version` stamps some of them already carried (annotation provenance
  and `report_run.json`, the manual-registration manifests, the OME-TIFF
  `Creator` tag), which change from 0.2.0 to 1.0.0.
- **From an older `main`:** read Changed below. Human and mouse clustering
  default to `map_first` and write the unsuffixed clustered tables, so a rerun
  into an existing results folder replaces the legacy tables. Keep a snapshot,
  or set `--clustering_squidpy_table_key_suffix mapfirst`, or set the mode to
  `legacy`. Launches need the local configuration files (`.env` and the site
  configs, [local configuration](docs/local-configuration.md)). QC totals of
  very large sections can differ slightly.
- **Real-data QC in RESOLVE only warns** for both species in 1.0.0: the
  species gates are still recorded as pending
  (`real_qc.seeded_families_warn_only_until_gate`), so no QC check lowers a
  dataset yet.

### Added

#### Release versions and this changelog

- **Release identity.** `workflows/nextflow.config` declares a Nextflow `manifest` whose `version` is the MerXen release, kept equal to `pyproject.toml` and `merxen.__version__` by `bump-my-version` ([versioning](docs/versioning.md)). `report.html` shows it.
- **Version record.** Every entry script (`main.nf` and the standalone workflows) logs `MerXen <version>` with `git describe` of the checkout it ran from (`-dirty` for uncommitted edits) and appends the same facts, one JSON line per launch, to `<outdir>/nextflow/merxen_versions.jsonl`, so a results folder resumed across releases lists every release that wrote to it. `-preview` writes nothing.
- **`merxen --version`** prints the installed release.
- **Changelog and releases.** This file follows Keep a Changelog. CI asks every pull request that changes the pipeline for an [Unreleased] entry (`skip-changelog` label to exempt), and checks that the versions in `pyproject.toml`, `src/merxen/__init__.py` and the Nextflow manifest agree. Merging a release PR into `main` tags the release `vX.Y.Z` and publishes a GitHub release with its changelog section (`.github/workflows/release.yml`).

#### Public Xenium hippocampus intake and pre-2.0 Xenium channel naming

- **Pre-2.0 Xenium builds.** The Xenium build names the single unnamed channel of a pre-2.0 `morphology_focus` / `morphology_mip` image `DAPI`, so DAPI-only Xenium data (Onboard Analysis below 2.0) segments with `xenium_channels=DAPI` without manual fixes ([spatialdata build](docs/stages/spatialdata-build.md#common-pitfalls)).
- **Public intake scripts.** `scripts/public_data/xenium_hippocampus/` fetches, prepares and writes samplesheets for two public fresh-frozen human hippocampus Xenium datasets (Zenodo 14879552 + 14879626, six sections; GEO GSE317381, four dentate-gyrus sections on a prototype 5K panel) for a supplementary Xenium-versus-Atera comparison. Fetch is a dry run by default; downloads resume and are verified. The dentate-gyrus preparation projects the deposited z-stack and synthesises `experiment.xenium` with recorded provenance. It also casts the binary `cell_id`, `feature_name` and `fov_name` columns of the deposited `transcripts.parquet` (re-written with Polars) to UTF-8 strings, as Xenium writes them; the cast is recorded in the provenance and fails on values that are not valid UTF-8.
- **New location variable.** `MERXEN_XENIUM_PUBLIC_ROOT` (`.env`) holds the raw and prepared public Xenium data.

#### Map-first annotation: per-row mode, label columns, statuses and reports

- **Per-row mode.** A `clustering_squidpy_mode` samplesheet column (`legacy` / `map_first`; blank follows the run), so one run can opt single datasets in or out. A header that only resembles the column is reported. In a run with any `map_first` row, legacy rows also take the MENDER barrier's `combine`, so they run MENDER where a legacy-only run's `join` would skip it.
- **Label columns.** Per-level labels with status, bootstrap probability and method agreement (`ct_<level>_name`, `ct_<level>_status`, `ct_<level>_raw`, `ct_consensus_tier`, …), plus the map-first hierarchy keys `ct_branch`, `ct_leaf` and `ct_mender_state`. See [outputs](docs/outputs.md).
- **Statuses and broad classes.**
  - A label can be `not_resolvable`: resolvability, a self-map of the reference on simulated cells, does not emit that level, class and depth bin for the dataset's composition.
  - New broad values: `Mixed/Unknown` (no confident level) and `Oligodendrocyte lineage` (OPC vs COP unresolved).
- **Panel trust states:** `refused`, `broad_only`, `validated` and `provisional`, per reference and panel, with banners and dataset-gate warnings.
- **Hierarchy.** `broad_class` and `hierarchical_cluster` now come from the mapped labels: mapped reference types are the leaves (`leaf_source = mapped`).
- **MENDER.** Map-first tables use the `exclude_from_features` policy: unassigned cells stay spatial nodes but add no neighbourhood state. Legacy tables keep `state`.
- **Annotation QC report** per pair and segmentation (`annotation_report/`).
- **Cortical depth.** A `boundary_frame` setting computes depth in the frame of the manual boundaries (the MERSCOPE frame fix).
- **New panels in RESOLVE.** Panels outside the validated families use resolvability version 7 (custom and unknown panels, Xenium Prime 5K), and RESOLVE now reads those bundles instead of stopping: it applies the version-7 ensemble decisions, writes the report-only label column `flag_nonneuronal_high_depth` (null for version-6 panels) and records the class-depth prediction in the resolve summary. Reading version 7 leaves version-6 outputs unchanged apart from that null column; the panel record and mouse gate changes of M13 below apply to every bundle version.

#### New-panel onboarding and simulation-based validation (M13)

- **Gate P.** `merxen annotation-panel-simulate --gate-p` and `scripts/acceptance/new_panel.py` validate a new panel family by simulation (plan §14, NP1–NP9). They write the NP1–NP9 report and per-(level, class) records under `<out-dir>/gate_p/`. See [gate P](docs/stages/annotation.md#gate-p-simulation-based-validation-of-a-panel-family-m13), its [command options](docs/configuration.md#gate-p-command-options-m13) and [outputs](docs/outputs.md#gate-p-outputs-m13).
  - Leave-one-donor-out held-out bundles for the two other frontal WHB donors, each drawing its own other-region test cells, built in a separate gate-P store. The production store is refused.
  - Mapping seeds 0 and 1, NP6 stress members (spill, LogNormal efficiency, cross-platform offsets, the lung stress for human Prime), the clean upper bound and NP9's identity re-runs.
  - `--species` is required. A mouse family needs its second WMB test draw (M13b C20, below), and no mouse family is scored before the MS1 / MS2 dry run passes.
  - Scored under the criteria revision of pre-registration §23.21 (R1, R2, R3 (c), R5, R6, R7), which the user approved on 2026-10-07 after the set a dry run failed: NP3 and NP6 weigh the test cells of each set's scope, `validated_min_depth` comes from one depth walk over NP3–NP7, NP5's t* part is a consequence check, and NP5 compares bins only where both sides hold 50 test cells (version 7: the ensemble re-derived per replicate). No threshold or target changed. `gate_p_report.json` and `gate_p_run.json` are at `schema_version` 2: the report counts only scored failures (`n_failed`) and marks the report-only tables.
  - Gate P stops before any leave-one-donor-out build (exit status 3 from `new_panel.py`) on too-small donor pools, unless `--gate-p-other-region shared` or `--gate-p-accept-small-pools` is given, and, outside a dry run, on a weak or collapsed parent that `--gate-p-accepted-parents` does not name.
  - `simulate_report.json` and `gate_p_run.json` record the code that ran (`code_commit`, `code_commit_source`). A `git archive` export has no `.git`, so the command reads the commit from a `COMMIT` file at the export's root, refusing a malformed one before any compute; a worktree is asked with git.
- **No family is promoted.** The set a dry run passed on the revised code (versions 6 and 7, `validated_max_level` supercluster; pre-registration §23.23). Gate P on the new-panel human MERSCOPE family did not pass: lineage fails NP7's 1% sink share in 7 of its 8 members (§23.25), so the family stays `provisional`. Its real-data onboarding was accepted, with coverage, flag-rate and gene-complexity warnings (§23.26). `scripts/acceptance/m3c_no_promotion.py` is expected to fail from the first gate-P PR on, which adds rows to the validated tables.
- **Promotion writer.** `diagnostics.write_simulation_family` adds a passing family's rows in its gate-P PR: the `validated_panels.csv` row (`validation_basis = simulation`), its `validated_panel_levels.csv` rows and its `validated_panel_genes.csv` rows. It refuses a family without a self-map, a `family_id` other than the panel's own, and rows for classes or levels RESOLVE does not read.
- **Cross-platform stress asset.** `ratio__xenium_v1_vs_merscope__human_brain_ffpe` (set a's measured Xenium / MERSCOPE offsets, with a keyed resample for the genes it does not cover, capped at ±2 log2) is registered as an in-house simulation input with provenance. The `sim_inputs` NOTICE now lists in-house assets.
- **NP5 depth profiles.** `scripts/annotation/build_np5_depth_profile.py` builds a new family's own NP5 profile from its `map_first` label tables, as an in-house `sim_inputs` asset of the new role `gate_p_profile` that only gate P reads (`--depth-profile-asset`; pre-registration §23.20). It takes the family's sections by name (`--sections`) and refuses a missing or unnamed section, a section whose dataset gate failed and a region other than frontal cortex. Gate P refuses the asset when its own PREP built another primary bundle than the one the tables were resolved with. The new-panel family's asset `np5_depth__human_merscope_aa25d5a241d0` is registered (§23.24).
- **Real-data QC in human RESOLVE** (plan §8.8). Every human sample now runs the downgrade-only QC:
  - checks: the marker referee, registration G1, paired concordance, flag rates, gene complexity, per-class coverage against simulation, the prefilter spot check and the factor re-measure;
  - outcomes: `pass`, `warn`, `fail`, `not_applicable` or `not_evaluable`, recorded in the provenance (`panel.real_data_qc`), the resolve summary (`real_qc`; `schema_version` 3) and the report's panel card (the `panel_real_qc` table);
  - effects: a check can only lower a dataset (cap its gate level, withhold a level, withhold the pair's supercluster-level cross-platform statistics). It never raises a trust state or changes a margin;
  - the seeded real-data families only warn until their species gate merges into `main`. `real_qc.seeded_families_warn_only_until_gate` is now a per-species record; the old bool still loads;
  - `real_qc.enabled = false` gives the QC-free run.
  See [configuration](docs/configuration.md) for the `real_qc` fields.
- **Registration checks reach RESOLVE.** In `map_first` runs the RESOLVE task now receives the QC stage's registration checks (`*_registration_qc.json`), so it waits for the QC stage of its pair and segmentation. Human RESOLVE uses them for registration G1; without a check G1 is `not_evaluable`.
- **Simulated genes in version-7 PREP.** A version-7 self-map also writes `resolvability_sim_genes.parquet`, each simulated cell's realised total and detected genes, for the gene-complexity check. Its version enters the version-7 `build_hash`, so version-7 bundles built before it are rebuilt into new build directories rather than reused (they stay readable, with the check `not_evaluable`). Version-6 bundles and their build hashes are unchanged.
- **Panel record and the mouse 10% rule.**
  - The panel record of the provenance (`panel`) is now built the same way for mouse as for human, with the panel family, family basis, validation basis, validated level and table digests, panel mode, validated shares and gene-ID diagnostics. Mouse records used to hold only the panel hash, trust state, reasons, banner and missing-gene count.
  - Without panel diagnostics (no primary run, no panel file, or diagnostics that do not fit the bundle), human and mouse records still carry the trust decision's fields, the panel mode and the validated shares; only the gene-ID fields stay empty. Human records used to leave all of these empty in that case.
  - A mouse panel family validated by simulation now warns (`unvalidated_share:<level>`) when more than `warn_unvalidated_share` (10%) of the confident labels at broad, class, nt or subclass fall outside its validated region, as the human gate does. The warning never changes the gate level.
- **Regression script.** `scripts/acceptance/m13_real_qc_regression.py` tabulates the real-data QC outcomes on the M8 human pairs, with the settings C17 ran with pinned so a re-run reproduces it.
- **The user's rulings of 2026-10-07** (pre-registration §23.19) change these defaults:
  - registration G1's fail rule fails the dataset gate (`real_qc.registration_g1_effect = gate_failed`, §8.8's effect) in every human RESOLVE, after the set a regression showed no false G1 failure; it was warn-only in M13 until then (D23 (b));
  - the gene-complexity check matches each native depth bin inside the grid by interpolating each test cell's simulated genes to the bin's native median total (`real_qc.gene_complexity_matching = interpolated`); the open top bin keeps its lower edge. At the lower edge the check showed a gap where there was none;
  - gate P reads NP2's weak and collapsed parents from PREP's bundle before any leave-one-donor-out build: outside a dry run, a parent that `--gate-p-accepted-parents` does not name stops the run there (exit status 3), so it goes back to the user before gate P runs; `--gate-p-run-with-unaccepted-parents` runs with NP2 pending. An accepted parent may be named by its lookup key, node label or node name;
  - the new-panel human MERSCOPE family's marker referee derives its marker sets with the `class` comparator (`real_qc.marker_referee_comparator_by_family`, keyed by the panel's family id); the 0.75 / 0.70 thresholds are unchanged. Every other family, the seeded set a sections included, keeps the `node` comparator (`real_qc.marker_referee_comparator`), which was `not_evaluable` on every set a sample.
- **Fixed: trust fail-safe of simulation families.** A panel family validated by simulation whose bundle has no self-map now stays `broad_only`, the provisional fail-safe, with the family verdict as a note. Before, it became `validated`, so promoting such a family would have changed what RESOLVE emits. Families validated on real data keep their state. No simulation family is listed yet, so no output changes.

#### Mouse AP axis and G4 windows (M6b; the exit is unmet)

- **AP estimate.** Mouse RESOLVE estimates each section's position on the AP axis from the subclass composition of its confident neurons against the 53 MERFISH-638850 sections of the region-share bundle (`mouse_ap.estimate_ap`) and records it under `mouse_gate.ap_estimate`. The estimate is reported, not gated: on held-out MERFISH sections it is within one section step on 53/53 Allen sections and on 38/38, 37/38 and 38/38 of the sections of the MERFISH 500, MS1 and MS2 gene sets.
- **G4 for every section.** With no `g4_window_sections`, G4 compares the section's class composition with the estimate's section and its two neighbours (`g4_ap_estimate`, on by default; warning only, OD-C4). Before, G4 was not evaluated unless sections were given. It is still not evaluated when the region-share bundle has no section composition or fewer than 100 neurons are confident. Mouse resolve summaries gain the `ap_estimate` key and a changed G4 note, and the mouse version-6 golden digests moved with them (the justification is next to them in `tests/test_annotation/test_resolve_v7.py`). Mouse runs use `map_first` by default (see Changed), so default mouse output carries these keys.
- **Report.** Item 10 reads the estimate (MO11's AP estimate and bin, and the anterior-section banner for AP < 6.0 mm) and the rule variant (MO10) from the gate and region records. Before, the report looked for flat keys no stage wrote, so those fields would have stayed pending.
- **Rule variants, inert.** `MouseRegionConfig.rule_variant = "m6b"` enables (a) OB–OLF coupling through AON-home tiles, (b) and (c) conditional never-drop nodes, (d) OB at 0.5% of the assigned tiles and (f) other tile settings; the default `v1` refuses the fields. `scripts/acceptance/mouse_ap_axis.py` scores them on MERFISH-638850 under pre-registration §24.
- **The exit is unmet.** No candidate is admissible: every rule, `v1` included, leaves the bin-mean T2 above 0.1% in some AP bin. `v1` stays the production rule, and MO10 scored on it fails (bin 3.0–4.5 mm harm 0.16–0.21% against 0.10%, largest section harm 0.59–0.76% against 0.30%, T2, and the missed-region clause at three sections). The choice of rule goes to the user.

#### Mouse acceptance scorer for gate M (M9)

- `scripts/acceptance/mouse_acceptance.py score` scores MO1–MO11 on MS1 and MS2 under the gate M protocol (pre-registration §25, and §24's amendment of 2026-10-14 for MO10's T2 clause) and writes `summary.json` and `summary.html`. See [mouse acceptance scorer](docs/stages/annotation.md#mouse-acceptance-scorer-gate-m-m9).
  - **Readings.** The registered readings are the defaults and are recorded in the summary. Another reading needs `--exploratory`, which stamps the summary "exploratory, not gate M".
  - **MO8.** The trace `peak_rss` is scored, with the memory probe's process-tree PSS beside it. A section whose MAP did not run with 4 processes is not scored.
  - **MO10.** Read from M6b-R's `mo10.json`.
  - **Exceptions.** `--exceptions` takes the user's written exceptions. A failure becomes `FAIL (excepted)` only inside an exception's scope.
  - **Provenance.** A bundle path that does not resolve inside `$MERXEN_REFERENCE_STORE` stops the scoring (exit status 3). An SSD1 path is refused without being read.
  - **Flip rule.** The verdict covers MO1–MO8 and MO10. MO9 [L], MO11 and H18 are reported. It reads `PASS` only when no problem is open.
  - **Missing is never a pass.** A MAP task without `peak_rss`, a task without `realtime`, a MAP process count recorded nowhere, a gene set missing from `mo10.json`, a run whose region rule cannot be shown to be the selected candidate's, and a negative control whose bundles cannot be checked are all not scored.
- `mouse_acceptance.py full-remap` runs the full pruned re-map of one MAP output, which MO2's full-re-map reading needs. It uses the run's own engine parameters, process count included.

#### Mouse real-data QC in RESOLVE, warn-only (M13b C22)

- **Mouse RESOLVE runs the real-data QC** of plan §8.8 on every sample (`real_qc.enabled`), after the mouse gate, statuses and flags. See [mouse real-data QC in RESOLVE](docs/stages/annotation.md#mouse-real-data-qc-in-resolve-m13b-warn-only).
  - The mouse gate's G1–G5 are recorded as checks (`registration_g1`, `marker_consistency`, `g3_implausibility`, `g4_composition`, `g5_spillover`, next to `dataset_gate`). The summary block's `gate_signals` gives each signal's status, values and reasons, and G4's MERFISH window with the AP estimate that chose it (`window_source`). The gate applied these signals itself; the QC never re-applies them.
  - Flag rates are evaluated. Checks that do not apply are `not_applicable` with the reason: on MS1 and MS2 (version 6, ≤ 1,000 genes, MERSCOPE only) these are paired concordance, the prefilter spot check, per-class coverage, the non-neuronal depth trend and the factor re-measure. Gene complexity is `not_evaluable` on version-6 bundles. A mouse pair with both platforms records paired concordance `not_evaluable`, because mouse RESOLVE computes no cross-platform composition in v1.
- **Warn-only.** Gate M is pending (D20 (b)), so every effect that would lower a mouse section becomes a warning, whatever the family and `real_qc.seeded_families_warn_only_until_gate`. No QC warning joins the mouse gate. Labels, statuses, flags, the gate and trust are exactly those of a run without the QC.
- **Records.** Mouse resolve summaries gain the per-sample `real_qc` block (with `gate_signals` and `effects_withheld`) and the pair's `real_qc_config`, at `schema_version` 3. The provenance gains `panel.real_data_qc`, with no downgrades. The mouse version-6 golden digests moved in the provenance only; the justification is next to them in `tests/test_annotation/test_resolve_v7.py`. Human RESOLVE output is byte-identical. Mouse runs use `map_first` by default (see Changed), so default mouse output carries these records.
- **Regression rows.** `scripts/acceptance/m13_real_qc_regression.py mouse --mouse-resolve <dataset>/<segmentation>=<annotation_resolve_out>` tabulates the MS1 and MS2 rows from mouse RESOLVE outputs. It also reports any QC effect a mouse sample applied. The rows stay pending until the gate M runs write those outputs.

#### Mouse gate P and the second WMB test draw (M13b C20)

- **Second WMB test draw.** `build_wmb_selfmap_testset` builds gate P's second disjoint WMB test draw as its own `wmb_selfmap_testset` bundle when `resolvability.gate_p_wmb_draw` is 2 (`reference.wmb_second_draw`). It repeats the self-map test set's design (≤ 10 cells per supertype and the non-neuronal extra) on 10Xv3 cells that are neither marker-training, self-map-list nor draw-1 cells, then tops each class up to 700 test cells pooled with draw 1's check half, taking at most 5% of any cluster's 10Xv3 cells. The bundle records draw 1's cell digest, the disjointness checks and the availability per class. The draw-2 rule enters only that bundle's `build_hash`: draw 1 and every production `build_hash` are unchanged, and `wmb_panel` refuses draw 2. `scripts/annotation/build_wmb_draw2.py` builds it next to draw 1 from the inputs of the `wmb_panel` PREP.
- **Built for MS1 and MS2** (2026-10-14) in `$MERXEN_REFERENCE_STORE`: draw 2 `947410bd` (MS1, draw 1 `6c31f20b`) and `d03f52b9` (MS2, draw 1 `c499a7ea`), 16,903 cells each. 26 of the 34 WMB classes reach 700 pooled test cells, and those classes hold 94.5% of the pooled cells. The 8 that do not are OB-CR Glut, HY Gnrh1 Glut, HY MM Glut, MH-LH Glut, MB Dopa, MB-HB Sero, Pineal Glut and OEC.
- **Mouse gate P.** `annotation-panel-simulate --gate-p --species mouse` (and `new_panel.py --species mouse`) now runs with `--gate-p-wmb-draw2 <bundle>`; without it a mouse family is still refused before any compute. Gate P checks the draw against PREP before any mapping: its files, panel and `build_hash` (the one PREP's test-set spec gives with draw 2), draw 1's cell digest, and its disjointness from draw 1 and from the marker-training cells. Both draws are mapped onto PREP's own `wmb_panel` as NP4's two groups. NP3's natural composition is the WMB 10Xv3 subclass composition. NP7 scores the single-wrong-node part only, without the vocab. NP6 takes the human offsets with every mouse gene resampled (A27 (a)). NP9's time adds draw 2's build. There is no mouse dry-run exemption, and the human D2 options and a forced version 7 are refused for mouse. NP4's per-donor spread from the ABC `donor_label` is reported only (`np4_donor_stats`, `np4_donor_spread`). `gate_p_draw2_availability.csv` replaces the human pool sizes. Human gate-P runs, records and results are unchanged.

### Changed

#### Human clustering is map-first by default

- Human runs now label cells with MapMyCells against the packaged reference bundles (WHB frontal cortex, with SEA-AD as the second vote), then build the hierarchy from those labels (`clustering_squidpy_mode_human = "map_first"`). This replaces the legacy Leiden-then-label flow. Mouse follows at M9 (next section).
- **Tables.** A human `map_first` run writes the unsuffixed clustered tables (`table_<segmentation>_clustering_squidpy`), so a rerun into an existing results directory replaces the legacy tables. Keep a snapshot first, or set `--clustering_squidpy_table_key_suffix mapfirst`.
- **Legacy MAPMYCELLS stage.** It no longer runs beside map-first for a flipped species. `annotation_mode_mapmycells_stage` now defaults to `skip` for a flipped species (human; mouse too since M9) and `legacy` otherwise.
- **Inputs.** Human runs need the reference-source and reference-store params; preflight checks them. See [configuration](docs/configuration.md) and [reference-based annotation](docs/stages/annotation.md).
- **Legacy mode.** Human `legacy` still runs, but it is deprecated and logs a warning.

#### Mouse clustering is map-first by default (M9, gate M)

- **The switch.** Mouse runs now label cells with MapMyCells against the WMB panel bundle, with the region step and the mouse gate, then build the hierarchy from those labels (`clustering_squidpy_mode_mouse = "map_first"`; `FLIPPED_SPECIES` and `DEFAULT_CLUSTERING_MODE` include mouse in Python and in `AnnotationDefaults.groovy`). Everything that follows the flip per species now does so for mouse as for human: the unsuffixed table keys, the default `skip` of the legacy MAPMYCELLS stage, the per-row `clustering_squidpy_mode` column and the preflight.
- **Gate M.** The mouse flip rule (MO1–MO8 and MO10) passes on MS1 and MS2 with the user's written exceptions: MO10's three missed-region rows (§24, U1), MO8's reference-prep memory peak on the two gate M panels (§25.1.1), and MO8's section time, MS1 1.56 h and MS2 2.30 h against 1.25 h (§25.4). Expect about 1.5–2.3 h of annotation task time per 4-segmentation section on a loaded host. MO9 [L] is reported, and MO11 is untested (both sections lie posterior of AP 6.0 mm).
- **Tables.** A mouse `map_first` run writes the unsuffixed clustered tables, so a rerun into an existing results directory or store replaces the legacy tables. Keep a snapshot first, or set `--clustering_squidpy_table_key_suffix mapfirst`.
- **The first mouse section's store belongs to another lab member**, who still uses its legacy tables. No unsuffixed mouse run may target that store without the agreement of both the user and that store's owner. Gate M wrote only suffixed tables there, with that agreement.
- **MAP processes.** Mouse MAP runs 4 MapMyCells processes by default, the count gate M measured (pre-registration §25.1): the `CLUSTERING_SQUIDPY_ANNOTATE_MAP` task's `cpus` follows the section's species, and a standalone `merxen annotate --species mouse` defaults to 4 (`MERXEN_ANNOTATION_MAP_N_PROCESSORS` still overrides both). Human keeps 6. MapMyCells' bootstrap depends on the process count. Mouse map records made without an explicit count now record 4 processes; this moved the mouse provenance digests of `tests/test_annotation/test_resolve_v7.py` (justified there).
- **Legacy mode.** Mouse `legacy` still runs, but it is deprecated and logs a warning, as human `legacy` does (`AnnotationSettings.deprecatedLegacyWarning`, which replaces `usesDeprecatedHumanLegacy`).
- **Row modes in the launch log.** The launch log lists each samplesheet row's resolved clustering mode ("Clustering mode per samplesheet row", also under `-preview`).
- **Unchanged.** The mouse MENDER segmentation stays `proseg_hybrid` (U8 keeps it). A section estimated at AP < 6.0 mm keeps the report's MO11 banner until the first real anterior section passes MO11. Mouse real-data QC stays warn-only until gate M merges into `main` (D20 (b)).
- Docs: [the mouse switch](docs/stages/annotation.md#the-mouse-switch-m9), [configuration](docs/configuration.md), [samplesheet](docs/samplesheet.md), [overview](docs/annotation-overview.md).

#### ATERA rows stay on legacy clustering (until AT-11)

- The map-first default of both species applies to MERSCOPE and XENIUM rows. ATERA rows (10x Atera, `docs/plans/atera-support-plan.md`) cluster in `legacy` mode whatever the species default or a global `--clustering_squidpy_mode`, a row that sets `clustering_squidpy_mode=map_first` is refused before any task starts, `--annotation_prepare_only` builds no reference bundle for them, and they log no deprecation warning. The launch log marks them `legacy (ATERA)`. map_first on Atera is milestone AT-11 ([ATERA rows](docs/configuration.md#atera-rows)).

#### Exact QC totals and top-gene dotplots on every platform

- **QC totals are exact.** QC sums each cell's counts in float64 and totals them in int64 on XENIUM and MERSCOPE as on ATERA. The float32 sums used before drift once a section passes 2^24 assigned counts, so `n_transcripts_assigned` and `pct_assigned` of large sections can differ slightly from older QC outputs ([QC](docs/stages/qc.md)).
- **Branch dotplots show the top 5 genes per subcluster** for every panel size and in both clustering modes, deduplicated and in subcluster order (in `map_first` mode the subclusters are a branch's mapped leaves). Legacy panels up to 400 genes used to plot every panel gene; `map_first` plotted every gene up to 300 genes and the 300 most variable above. The dotplot CSV tables hold every gene, and the selection is recorded in `uns["merxen_dotplot_gene_selection"]` (the branch H5AD in legacy mode, the clustered table in `map_first` mode) ([branch dotplots](docs/stages/clustering-squidpy.md#branch-dotplots-top-5-genes-per-cluster)).

#### The mouse region rule is M6b's selection (M6b-R)

- **Default rule.** `MouseRegionConfig` now defaults to `a+f:tile200,nn2`: 200 µm tiles, 2 confident neurons per tile, and OB counted as present with OLF when AON-home tiles hold at least 1% of the assigned tiles (`rule_variant = "m6b"`). It is the rule M6b selected under the T2 reading the user approved on 2026-10-14 ("T2 no higher than the Allen labels' own T2, with the same regions"; pre-registration §24; a loosening, approved in writing). The old rule is `MouseRegionConfig.v1()`.
- **What it changes.** On MS1 and MS2 the default rule infers the same regions and drop list as v1, so their re-mapped cells do not change.
- **MO10.** Scored on the selected rule, MO10 fails only its missed-region clause, at two MERFISH sections: .35 (STR) and .46 (CTXsp). Gate M carries a written exception for these.
- **Region-share bundle, revision 2.** The `wmb_region_share` builder also writes `region_structure_home.parquet`, the structure-level subclass homes that the OB–OLF coupling reads. The revision is in the bundle's `build_hash`, so the bundle is rebuilt once; a standalone `--store` lookup takes the current revision when an older bundle is still in the store. MAP refuses a bundle without the structure homes before mapping and says how to rebuild it.
- **Scoring script.** `scripts/acceptance/mouse_ap_axis.py`:
  - `summarise` reports the Allen labels' T2 beside T2 after pruning;
  - `summarise --t2-reading` (default `allen-relative`) picks the reading that decides admissibility, and both verdicts are reported;
  - `summarise --taxonomy-bundle` reads the tree from a given bundle;
  - `mo10` scores T2 under the selection's reading, reports it under both, and lists the failing parts.

#### Gate M scores the readings recorded on 2026-10-14

- **Both segmentations of MS2.** `mouse_acceptance.py score` scores MO2 (the subset and the full re-map), MO3, MO5 and MO6 on MS2 proseg_hybrid as well as on MS2 original_seg, and both must pass. This follows the corrected reading in pre-registration §25.2.1, a tightening. MS1 is scored on proseg_hybrid as before, and the astrocyte FPR is still scored on MS1 too. MO1, MO4 and MO7 keep the segmentation they name.
- **One full re-map per scored segmentation.** `--mo2-full` takes `DATASET/SEGMENTATION=DIR`. A bare `DATASET=DIR` is refused for a dataset scored on two segmentations. A full re-map that records another segmentation is not used. `full-remap` now records its MAP output's pair and segmentation.
- **MO8 exceptions are per part and per unit.** An MO8 exception must name its part and, for each part, the bundle (full build hash) or the section it covers. This lets the written MO8 exception of §25.1.1 cover the PREP peak of the two gate M panels and nothing broader.
- Docs: [mouse acceptance scorer](docs/stages/annotation.md#mouse-acceptance-scorer-gate-m-m9).

#### Host paths and sample names stay out of the repository

- **Local configuration.** Host locations live in gitignored files with tracked templates: `.env` (template `.env.example`) for Python, scripts, tests and notebooks, read through `merxen.local_config` (the environment first, then `.env`), and the Nextflow site configs `workflows/conf/site.config` and `workflows/conf/dwight.site.config` (templates `*.example`). A missing location stops with an error that names its variable; no script keeps a built-in host default. See [local configuration](docs/local-configuration.md).
- **Nextflow.** The host paths left `nextflow.config`, `conf/dwight.config` and `conf/dwight.annotation.config`. With the site configs in place, every profile resolves to the same configuration as before, apart from the new params `apptainer_container` and `apptainer_bind_paths`, `task_tmp_dir` (null outside Dwight) and the task variable `MERXEN_ALIAS_FILE` on Dwight. A standard, dwight or local launch without the Dwight site config stops at start-up (`MERXEN_DWIGHT_SITE_CONFIG=none` runs without host locations), and so does an apptainer launch without a container (`MERXEN_SITE_CONFIG=none`).
- **Aliases.** Tracked code, assets, tests, notebooks and docs name samples by aliases: HD1–HD4 (paired human donors), HD1_IF and HD3_IF (IF samples), HM1–HM4 (new-panel human MERSCOPE donors), MS1 and MS2 (mouse sections). The gitignored `.aliases.tsv` (template `.aliases.example.tsv`) maps them to the real names. Script keys and options take an alias or a real name. On a host with the table, script outputs that name a sample keep its real name; new PANEL and trust records and two annotation-report subtitles carry the aliases.
  - The mouse family ids are `mouse_ms1_500`, `mouse_ms2_815`, `mouse_ms1` and `mouse_ms2`; ids recorded earlier are read through the table.
  - The WMB marker-universe asset is `wmb_marker_universe_ms1_ms2.csv` (header `in_ms1,in_ms2`). Its build-hash entry is computed on the real names, so every stored `wmb_panel` bundle keeps its hash. Without a table PREP refuses; with `MERXEN_ALIAS_FILE=none` the alias form is hashed.
  - Renamed options: `mouse_corr_shadow.py --ms1-labels / --ms2-labels` and `mouse_ap_axis_inputs.py --ms1-panel / --ms2-panel`.
  - The HD1 notebooks are `notebooks/hd1_*.ipynb`.
- **Hooks.** `pre-commit install` adds the privacy hooks: staged lines and file names, commit messages, and pushed commits and branch names. CI checks pull-request titles, descriptions and commit messages.

### Fixed

#### Dwight reference store default is off SSD1

- The Dwight default of `annotation_reference_store` is `$MERXEN_REFERENCE_STORE` instead of the failing SSD1 disk, so no store default points at SSD1 (`annotation_reference_store_large` was already on the storage RAID). That store has no human bundles yet: a human run on Dwight finds none and would rebuild from the human sources, which stay on SSD1 and which the launch guard refuses, until the human sources are re-downloaded and the human bundles rebuilt on the storage RAID.
- `scripts/annotation_dev/run_template.sh` no longer overrides the stores.
- The command examples in `docs/cli.md` and `docs/stages/annotation.md` pass the storage-RAID store, and the mouse ones the storage-RAID WMB `gene.csv`, instead of SSD1 paths.

#### Dwight mouse reference sources are off SSD1

- The Dwight defaults of the mouse annotation sources (`annotation_wmb_h5ad_dir`, `annotation_wmb_metadata_dir`, `annotation_mouse_gene_table`, `annotation_wmb_selfmap_test_cells_path`, and now `annotation_merfish_ccf_metadata_path`) point at the verified download under `$MERXEN_REFERENCES_DIR` instead of the failing SSD1 disk. The paths are those of the MS2 `map_first` run, so the `wmb_panel` and `wmb_region_share` bundles it built stay reusable.
- `scripts/annotation_dev/launch_guard.sh` refuses a dev launch whose resolved configuration still reads from SSD1, and `scripts/annotation_dev/run_template.sh` is a launch script that calls it. The human sources keep their SSD1 defaults until they move (the reference store default has moved, see above).

### Acceptance

- The human acceptance (gate H) is scored in `results/acceptance/2026-09-30/` on HD1, HD2, HD3 and HD4, all four segmentations:
  - `summary.html`: stage B;
  - `rescore_2026-10-01/`: the user's decisions of 2026-10-01;
  - `segmentation_comparison/`: reseg vs proseg_hybrid.
- The protocol and the user's decisions are in `docs/acceptance/annotation-v1-preregistration.md` §18–§20.
- The mouse acceptance (gate M) is scored on MS1 and MS2 under the protocol of pre-registration §25, with the user's review decisions in §25.4. The re-score with the section-time exception gives 67 PASS and 7 FAIL (excepted), with no open problem; the user's review of the two original_seg reports (U9) is pending.

[Unreleased]: https://github.com/bourdenxlab/MerXen/compare/v1.1.1...HEAD
[1.1.1]: https://github.com/bourdenxlab/MerXen/compare/v1.1.0...v1.1.1
[1.1.0]: https://github.com/bourdenxlab/MerXen/compare/v1.0.2...v1.1.0
[1.0.2]: https://github.com/bourdenxlab/MerXen/compare/v1.0.1...v1.0.2
[1.0.1]: https://github.com/bourdenxlab/MerXen/compare/v1.0.0...v1.0.1
[1.0.0]: https://github.com/bourdenxlab/MerXen/releases/tag/v1.0.0
