// Appended by test_ccf_registration_workflow.py to the Groovy functions of
// workflows/main.nf. Runs the channel code between clustering, REGISTER_CCF,
// cortical depth and distance-from-object (put in at the markers) on hand-made
// upstream results, and prints one line per emitted task input:
//     CASE <TAB> <channel>/<key> <TAB> <compact JSON>

def depthFolder(String pairId, boolean skipped) {
    def folder = new File("depth/${pairId}")
    folder.mkdirs()
    if (skipped) {
        new File(folder, "cortical_depth_skipped.json").text = "{}"
    }
    return folder.absolutePath
}

workflow {
    def drawn = [xenium_pial_boundary_geojson: "/mine/pia.geojson"]
    def objects = [xenium_distance_object_annotation_geojson: "/mine/objects.geojson"]
    def both = [
        active_platforms: ["XENIUM"],
        analysis_segmentations: ["proseg_hybrid"],
        distance_from_object_segmentations: ["proseg"],
        ccf_registration_enabled: true,
        run_register_ccf: true,
        run_compute_cortical_depth: true,
        run_distance_from_object: true,
        run_clustering_squidpy: false,
    ]
    // No key at all, as rowSampleSettings returns them for the feature off.
    def off = both.findAll { name, _value -> !name.toString().contains("ccf") }
    def fromPublished = both + [run_register_ccf: false]
    def distanceOnly = off + [run_compute_cortical_depth: false]
    // Clustered in this run, one result per segmentation.
    def clustered = both + [
        run_compute_cortical_depth: false,
        run_distance_from_object: false,
        run_clustering_squidpy: true,
    ]
    def segmentations = ["reseg", "original_seg", "proseg_mask", "proseg_hybrid"]
    def several = clustered + [
        analysis_segmentations: segmentations,
        required_clustering_segmentations: segmentations,
    ]
    def pair = several + [active_platforms: ["XENIUM", "MERSCOPE"]]
    def single = clustered + [required_clustering_segmentations: ["proseg_hybrid"]]
    def rows = [
        tuple("SEVERAL", [:], several),
        tuple("PAIR", [:], pair),
        tuple("SINGLE", [:], single),
        tuple("UNFINISHED", [:], several),
        tuple("AUTOMATIC", objects, both),
        tuple("AUTOMATIC_FAILED", objects, both),
        tuple("DRAWN", objects + drawn, both),
        tuple("DRAWN_FAILED", objects + drawn, both),
        tuple("OFF", objects + drawn, off),
        tuple("PUBLISHED", objects, fromPublished),
        tuple("LATER", objects, distanceOnly),
        tuple("LATER_SKIPPED", objects, distanceOnly),
    ]
    post_pciseq_sample_rows_ch = Channel.fromList(rows)
    downstream_zarrs_ch = Channel.fromList(
        rows.collectMany { row ->
            row[2].active_platforms.collect { platform ->
                tuple("${row[0]}|${platform}".toString(), row[0], platform, "/latest.zarr")
            }
        }
    )
    clustering_downstream_results_ch = Channel.fromList(
        ["SEVERAL", "PAIR", "SINGLE", "UNFINISHED"].collectMany { pairId ->
            def finished = [SINGLE: ["proseg_hybrid"], UNFINISHED: segmentations.take(3)]
            finished.getOrDefault(pairId, segmentations).collect { segmentation ->
                tuple(pairId, segmentation, "[]", "/clustering")
            }
        }
    )

    // @CLUSTERING

    register_ccf_inputs_ch.view { item ->
        def config = new groovy.json.JsonSlurper().parseText(item[3])
        "\nCASE\tregister/${item[0]}\t" + groovy.json.JsonOutput.toJson(config)
    }
    // The registrations of AUTOMATIC_FAILED and DRAWN_FAILED emitted nothing.
    register_ccf_results_ch = Channel.of("AUTOMATIC", "DRAWN").map { pairId ->
        tuple("${pairId}|XENIUM".toString(), pairId, "XENIUM", "/latest.zarr", "/work/${pairId}")
    }

    // @LINES

    cortical_depth_automatic_lines_ch.view { key, lines ->
        "\nCASE\tlines/${key}\t" + groovy.json.JsonOutput.toJson(lines)
    }

    def later = new File(
        "${params.outdir}/LATER_SKIPPED/xenium/compute_cortical_depth/compute_cortical_depth_out"
    )
    later.mkdirs()
    new File(later, "cortical_depth_skipped.json").text = "{}"
    compute_cortical_depth_results_ch = Channel.fromList(
        [["AUTOMATIC", true], ["DRAWN", false]].collect { pairId, skipped ->
            tuple(
                "${pairId}|XENIUM".toString(),
                pairId,
                "XENIUM",
                "/latest.zarr",
                depthFolder(pairId, skipped),
            )
        }
    )

    // @DISTANCE

    distance_from_object_inputs_ch.view { item ->
        def config = new groovy.json.JsonSlurper().parseText(item[4])
        "\nCASE\tdistance/${item[0]}\t" + groovy.json.JsonOutput.toJson(config)
    }
}
