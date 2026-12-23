"""REGISTER_CCF in workflows/main.nf: switches, preflight and task configs."""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from merxen.ccf_registration.config import CcfRegistrationConfig
from merxen.cortical_depth.config import CorticalDepthStageConfig
from merxen.distance_from_object.config import DistanceFromObjectStageConfig

_HERE = Path(__file__).parent
_WORKFLOWS = _HERE.parents[1] / "workflows"
_STAGE_PAGE = _HERE.parents[1] / "docs" / "stages" / "ccf-registration.md"


def _golden_module() -> ModuleType:
    """The golden test module, for its harness helpers (no sibling import)."""
    name = "_merxen_platform_config_golden"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, _HERE / "test_platform_config_golden.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _documented_params() -> dict[str, dict[str, Any]]:
    """The parameters of the commands in the Run section of the stage page."""
    run = _STAGE_PAGE.read_text().split("## Run\n", 1)[1].split("\n## ", 1)[0]

    def read(text: str) -> dict[str, Any]:
        found = re.findall(r"--(\w+) ([^\s`\\]+)", text)
        return {
            name: {"true": True, "false": False}.get(value, value)
            for name, value in found
        }

    command = run.split("```bash\n", 1)[1].split("```", 1)[0]
    later = re.search(r"`(--start_stage [^`]+)`", run)
    assert later is not None
    return {"run": read(command), "later": read(later.group(1))}


def _run_harness(folder: Path, tail: str) -> dict[str, Any]:
    """Run a harness after the functions of main.nf and return its cases."""
    nextflow = shutil.which("nextflow")
    if nextflow is None:
        pytest.skip("nextflow is unavailable")
    golden = _golden_module()
    (folder / "h.nf").write_text("\n".join([*golden.workflow_functions(), tail]))
    (folder / "lib").symlink_to(_WORKFLOWS / "lib", target_is_directory=True)
    config = str(_WORKFLOWS / "nextflow.config")
    result = subprocess.run(
        [nextflow, "run", "h.nf", "-c", config, "-ansi-log", "false"]
        + ["--outdir", "results"],
        cwd=folder,
        capture_output=True,
        text=True,
        env=golden.hermetic_env(),
        timeout=600,
        check=False,
    )
    assert result.returncode == 0, result.stdout[-3000:] + result.stderr[-2000:]
    rows = [
        line.split("\t", 2)[1:]
        for line in result.stdout.splitlines()
        if line.startswith("CASE\t")
    ]
    assert len({name for name, _ in rows}) == len(rows), "a key was emitted twice"
    return {name: json.loads(value) for name, value in rows}


@pytest.fixture(scope="module")
def cases(tmp_path_factory: pytest.TempPathFactory) -> dict[str, dict[str, Any]]:
    folder = tmp_path_factory.mktemp("ccf")
    (folder / "documented.json").write_text(json.dumps(_documented_params()))
    return _run_harness(folder, (_HERE / "harness" / "ccf_preflight.nf").read_text())


@pytest.fixture(scope="module")
def channels(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    main = (_WORKFLOWS / "main.nf").read_text()
    tail = (_HERE / "harness" / "ccf_channels.nf").read_text()
    for marker, start, end in (
        (
            "// @CLUSTERING",
            "    clustering_completion_expectations_ch =",
            "    register_ccf_results_ch =",
        ),
        (
            "// @LINES",
            "    cortical_depth_awaits_ccf_ch =",
            "    compute_cortical_depth_after_clustering_gate_ch =",
        ),
        (
            "// @DISTANCE",
            "    distance_from_object_after_cortical_gate_ch =",
            "    distance_from_object_annotation_results_ch =",
        ),
    ):
        assert main.count(start) == main.count(end) == tail.count(marker) == 1
        tail = tail.replace(marker, main[main.index(start) : main.index(end)])
    return _run_harness(tmp_path_factory.mktemp("ccf_channels"), tail)


def test_no_source_hashed_into_other_tasks_knows_the_registration() -> None:
    """An edit of a hashed file re-runs annotation or clustering on resume."""
    hashed: set[str] = set()
    for name in ("AnnotationReferences", "AnnotationReport"):
        text = (_WORKFLOWS / "lib" / f"{name}.groovy").read_text()
        for block in re.findall(r"_SOURCES = \[\n(.*?)\]\.asImmutable", text, re.S):
            hashed.update(re.findall(r'"(merxen/[^"]+)"', block))
    assert "merxen/config.py" in hashed

    for source in sorted(hashed):
        path = _WORKFLOWS.parent / "src" / source
        for file in path.rglob("*.py") if path.is_dir() else [path]:
            text = file.read_text() if file.suffix == ".py" else ""
            for word in ("ccf_registration", "CcfRegistration", "skip_without_annot"):
                assert word not in text, file


@pytest.mark.nextflow
def test_stage_is_off_by_default(cases: dict[str, dict[str, Any]]) -> None:
    assert "register_ccf" not in cases["default"]["stage_order"]
    assert cases["default"]["errors"] == []


@pytest.mark.nextflow
@pytest.mark.parametrize("case", ["on", "global_switch", "on_and_depth"])
def test_stage_runs_after_clustering(
    cases: dict[str, dict[str, Any]], case: str
) -> None:
    record = cases[case]
    selected = record["selected_stages"]
    assert record["run_register_ccf"]
    assert record["errors"] == []
    assert selected.index("register_ccf") > selected.index("clustering_squidpy")
    if case == "on_and_depth":
        assert selected[-2:] == ["register_ccf", "compute_cortical_depth"]


@pytest.mark.nextflow
@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("human", "mouse atlas"),
        ("no_reference", "set --ccf_reference_dir"),
        ("unprepared_reference", "prepare-ccf-reference"),
        ("bad_orientation", "got 'horizontal'"),
        ("missing_hints", "CCF hints file"),
        ("depth_before_registration", "run register_ccf first"),
        ("depth_by_hand", "pial boundary GeoJSON"),
        ("legacy", "map_first clustering"),
        ("tear_aligned", "exclusion file is in the aligned frame"),
        ("side_aligned", "side file is in the aligned frame"),
        ("wm_without_pia", "wm file but no pia"),
        ("ribbon_without_pia", "ribbon file but no pia"),
    ],
)
def test_preflight_explains_what_is_missing(
    cases: dict[str, dict[str, Any]], case: str, message: str
) -> None:
    assert any(message in error for error in cases[case]["errors"]), cases[case]


@pytest.mark.nextflow
@pytest.mark.parametrize("case", ["tear", "legacy_store"])
def test_preflight_accepts_a_tear_and_a_store_with_labels(
    cases: dict[str, dict[str, Any]], case: str
) -> None:
    assert cases[case]["errors"] == []


@pytest.mark.nextflow
def test_row_without_the_stage_keeps_its_settings_keys(
    cases: dict[str, dict[str, Any]],
) -> None:
    """VALIDATE_ANALYSIS_LAYER hashes the settings map: a new key re-runs it."""
    off = set(cases["default"]["settings_keys"])
    on = set(cases["on"]["settings_keys"])

    assert not [key for key in off if "ccf" in key]
    assert on - off == {"ccf_registration_enabled", "run_register_ccf"}
    assert off <= on


@pytest.mark.nextflow
@pytest.mark.parametrize("platform", ["XENIUM", "MERSCOPE"])
def test_documented_commands_pass_the_whole_preflight(
    cases: dict[str, dict[str, Any]], platform: str
) -> None:
    stages = ["register_ccf", "compute_cortical_depth"]
    run = cases[f"documented_{platform}"]
    assert "selected_stages" in run, run
    assert run["selected_stages"][-2:] == stages
    later = cases[f"documented_later_{platform}"]
    assert later == {"selected_stages": stages}


@pytest.mark.nextflow
def test_documented_command_needs_what_the_page_says(
    cases: dict[str, dict[str, Any]],
) -> None:
    page = _STAGE_PAGE.read_text()
    message = cases["documented_without_wmb"]["message"]
    for name in ("h5ad_dir", "metadata_dir", "mapping_stats", "selfmap_test_cells"):
        assert f"annotation_wmb_{name}" in message
        assert f"`annotation_wmb_{name}" in page
    message = cases["documented_with_transcripts"]["message"]
    assert "SPATIAL_GENE_ANALYSIS P1:XENIUM pial boundary GeoJSON" in message


@pytest.mark.nextflow
def test_only_rows_that_need_atlas_lines_wait_for_them(
    channels: dict[str, Any],
) -> None:
    lines = {
        name.removeprefix("lines/").removesuffix("|XENIUM"): value
        for name, value in channels.items()
        if name.startswith("lines/")
    }
    published = lines.pop("PUBLISHED")
    assert published.endswith(
        "/PUBLISHED/xenium/register_ccf/register_ccf_out/ccf_cortical_annotation.geojson"
    )
    assert lines == {
        "AUTOMATIC": "/work/AUTOMATIC/ccf_cortical_annotation.geojson",
        # Registered or not, a drawn pia is used at once.
        "DRAWN": "",
        "DRAWN_FAILED": "",
        "OFF": "",
    }


@pytest.mark.nextflow
def test_registration_starts_once_every_segmentation_is_clustered(
    channels: dict[str, Any],
) -> None:
    """Clustering reports once per segmentation, the rows wait once per pair."""
    configs = {
        name.removeprefix("register/"): value
        for name, value in channels.items()
        if name.startswith("register/")
    }
    clustered = {"SEVERAL|XENIUM", "PAIR|XENIUM", "PAIR|MERSCOPE", "SINGLE|XENIUM"}
    assert clustered <= set(configs)
    assert "UNFINISHED|XENIUM" not in configs
    assert len(configs["SEVERAL|XENIUM"]["label_table_keys"]) == 4


@pytest.mark.nextflow
def test_distance_learns_of_a_skipped_depth(channels: dict[str, Any]) -> None:
    configs = {
        name.removeprefix("distance/").removesuffix("|XENIUM"): value
        for name, value in channels.items()
        if name.startswith("distance/")
    }
    assert set(configs) == {"AUTOMATIC", "DRAWN", "LATER", "LATER_SKIPPED"}
    for name in ("AUTOMATIC", "LATER_SKIPPED"):
        assert configs[name]["cortical_depth_skipped"] is True
        config = DistanceFromObjectStageConfig.model_validate(configs[name])
        assert config.cortical_depth_skipped
    # The task hash of every other row must stay what it was.
    for name in ("DRAWN", "LATER"):
        assert "cortical_depth_skipped" not in configs[name]


@pytest.mark.nextflow
def test_stage_names_its_switch_and_refuses_atera(
    cases: dict[str, dict[str, Any]],
) -> None:
    assert "--ccf_registration_enabled" in cases["only_stage_while_off"]["message"]
    assert "ccf_registration_enabled" in json.dumps(cases["atera"])


@pytest.mark.nextflow
def test_only_automatic_lines_change_the_depth_config(
    cases: dict[str, dict[str, Any]],
) -> None:
    automatic = cases["depth_config_automatic"]
    assert automatic["annotation_path"] == "/out/lines.geojson"
    assert automatic["skip_without_annotation"] is True
    # The task hash of every other row must stay what it was.
    for case in ("depth_config_off", "depth_config_manual"):
        assert "skip_without_annotation" not in cases[case]
        assert cases[case]["annotation_path"] is None
    assert CorticalDepthStageConfig.model_validate(automatic).skip_without_annotation


@pytest.mark.nextflow
def test_automatic_lines_replace_other_boundary_files_but_not_a_tear(
    cases: dict[str, dict[str, Any]],
) -> None:
    config = cases["depth_config_automatic_with_files"]
    assert config["wm_boundary_path"] is None
    assert config["ribbon_path"] is None
    assert config["exclusion_path"].endswith("/drawn.geojson")


@pytest.mark.nextflow
def test_registration_config_matches_the_python_model(
    cases: dict[str, dict[str, Any]],
) -> None:
    config = CcfRegistrationConfig.model_validate(cases["register_config"])

    assert set(cases["register_config"]) <= set(CcfRegistrationConfig.model_fields)
    assert config.platform == "XENIUM"
    assert config.label_table_keys == ["table_a"]
