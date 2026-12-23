// Appended by test_ccf_registration_workflow.py to the Groovy functions of
// workflows/main.nf: resolves and checks one row per case and prints
//     CASE <TAB> <case id> <TAB> <compact JSON>

def check(String id, Map row, Map overrides = [:]) {
    def value
    try {
        def runParams = params + overrides
        def settings = rowSampleSettings(row, runParams)
        def errors = []
        appendAteraPreflightChecks(errors, row, settings, runParams)
        appendCcfRegistrationPreflightChecks(errors, row, settings, runParams)
        appendCorticalDepthPreflightChecks(errors, row, settings, runParams)
        value = [
            stage_order: settings.stage_order,
            selected_stages: settings.selected_stages,
            settings_keys: settings.keySet().collect { it.toString() }.sort(),
            run_register_ccf: settings.run_register_ccf,
            errors: errors.collect { it.toString() },
        ]
    } catch (Throwable error) {
        value = [message: error.getMessage()]
    }
    println "\nCASE\t${id}\t" + groovy.json.JsonOutput.toJson(value)
}

// The checks the workflow block runs on every row, in full.
def checkAll(String id, Map row, Map overrides) {
    def value
    try {
        def runParams = params + overrides
        def settings = rowSampleSettings(row, runParams)
        runPreflightChecks(row, settings, runParams)
        value = [selected_stages: settings.selected_stages]
    } catch (Throwable error) {
        value = [message: error.getMessage()]
    }
    println "\nCASE\t${id}\t" + groovy.json.JsonOutput.toJson(value)
}

def showDepth(String id, Map row, String lines) {
    def config = corticalDepthConfigForPlatform(row, "P1", "XENIUM", ["proseg_mask"], params, lines)
    println "\nCASE\t${id}\t" + groovy.json.JsonOutput.toJson(config)
}

workflow {
    def reference = new File("reference")
    reference.mkdirs()
    new File(reference, "ccf_reference.json").text = "{}"
    def mouse = [species: "mouse", ccf_reference_dir: reference.absolutePath]
    def row = [pair_id: "P1", analysis_mode: "xenium", xenium_dir: "raw/P1"]
    def on = row + [ccf_registration_enabled: "true"]
    def depth = on + [cortical_depth_enabled: "true"]

    check("default", row, mouse)
    check("on", on, mouse)
    check("on_and_depth", depth, mouse)
    check("global_switch", row, mouse + [ccf_registration_enabled: true])
    check("human", on, mouse + [species: "human"])
    check("no_reference", on, mouse + [ccf_reference_dir: null])
    check("unprepared_reference", on, mouse + [ccf_reference_dir: "elsewhere"])
    check("bad_orientation", on + [ccf_orientation: "horizontal"], mouse)
    check("missing_hints", on + [xenium_ccf_hints_json: "none.json"], mouse)
    check("only_stage_while_off", row + [only_stage: "register_ccf"], mouse)
    check("depth_before_registration", depth + [only_stage: "compute_cortical_depth"], mouse)
    check("depth_by_hand", row + [cortical_depth_enabled: "true"], mouse)
    check("legacy", on + [clustering_squidpy_mode: "legacy"], mouse)
    check(
        "legacy_store",
        on + [clustering_squidpy_mode: "legacy", only_stage: "register_ccf"],
        mouse,
    )

    def drawn = new File("drawn.geojson")
    drawn.text = "{}"
    def tear = [xenium_exclusion_mask_geojson: drawn.absolutePath]
    def aligned = [cortical_depth_boundary_frame: "aligned"]
    check("tear", depth + tear, mouse)
    check("tear_aligned", depth + tear + aligned, mouse)
    check("side_aligned", depth + aligned + [xenium_side_boundary_geojson: drawn.absolutePath], mouse)
    check("wm_without_pia", depth + [xenium_wm_boundary_geojson: drawn.absolutePath], mouse)
    check("ribbon_without_pia", depth + [xenium_cortical_ribbon_geojson: drawn.absolutePath], mouse)

    // The Run section of docs/stages/ccf-registration.md, read by the test,
    // with local files for its placeholders.
    def documented = new groovy.json.JsonSlurper().parse(new File("documented.json"))
    def wmb = [annotation_reference_store: new File("store").absolutePath]
    ["annotation_wmb_h5ad_dir", "annotation_wmb_metadata_dir"].each { name ->
        def folder = new File(name)
        folder.mkdirs()
        wmb[name] = folder.absolutePath
    }
    ["annotation_wmb_mapping_stats_path", "annotation_wmb_selfmap_test_cells_path"].each { name ->
        def path = new File(name)
        path.text = ""
        wmb[name] = path.absolutePath
    }
    def command = documented.run + [ccf_reference_dir: reference.absolutePath]
    ["XENIUM", "MERSCOPE"].each { platform ->
        def plain = [
            pair_id: "P1",
            analysis_mode: platform.toLowerCase(),
            ("${platform.toLowerCase()}_dir".toString()): "raw/P1",
        ]
        checkAll("documented_${platform}", plain, command + wmb)
        // The page says that only the self-map cells are then checked.
        checkAll(
            "documented_later_${platform}",
            plain,
            command + documented.later + wmb.findAll { name, _path -> name.contains("selfmap") },
        )
    }
    checkAll("documented_without_wmb", row, command)
    checkAll(
        "documented_with_transcripts",
        row,
        command + wmb + [spatial_gene_analysis_transcript_analysis_enabled: true],
    )

    check(
        "atera",
        [pair_id: "P2", analysis_mode: "atera", atera_dir: "raw", ccf_registration_enabled: "true"],
        mouse,
    )

    showDepth("depth_config_off", row, "")
    showDepth("depth_config_automatic", on, "/out/lines.geojson")
    showDepth("depth_config_manual", on + [xenium_pial_boundary_geojson: "/mine/pia.geojson"], "/out/lines.geojson")
    showDepth(
        "depth_config_automatic_with_files",
        on + tear + [
            xenium_wm_boundary_geojson: "/mine/wm.geojson",
            xenium_cortical_ribbon_geojson: "/mine/ribbon.geojson",
        ],
        "/out/lines.geojson",
    )
    println "\nCASE\tregister_config\t" + groovy.json.JsonOutput.toJson(
        ccfRegistrationConfigForPlatform(on, "P1", "XENIUM", ["table_a"], params + mouse)
    )
}
