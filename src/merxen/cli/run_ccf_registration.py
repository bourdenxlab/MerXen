"""CLI commands of the Allen CCFv3 registration."""

from __future__ import annotations

from pathlib import Path

import click

from merxen.ccf_registration.config import CcfRegistrationConfig
from merxen.config import load_config_from_json


@click.command(name="prepare-ccf-reference")
@click.option(
    "--raw-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Folder of the public input files (about 4.5 GB).",
)
@click.option(
    "--output-dir",
    type=click.Path(path_type=Path, file_okay=False),
    required=True,
    help="Prepared reference folder (about 8.5 GB).",
)
@click.option(
    "--download/--no-download",
    default=False,
    show_default=True,
    help="Fetch missing public files. The Allen data are for non-commercial use.",
)
@click.option("--device", default="cuda", show_default=True)
def prepare_ccf_reference_command(
    raw_dir: Path, output_dir: Path, download: bool, device: str
) -> None:
    """Build the CCF reference that register-ccf reads. Run it once."""
    from merxen.ccf_registration.reference import prepare_reference

    manifest = prepare_reference(raw_dir, output_dir, download=download, device=device)
    click.echo(f"CCF reference ready: {manifest}")


@click.command(name="register-ccf")
@click.option(
    "--config",
    "config_path",
    type=click.Path(path_type=Path, exists=True, dir_okay=False),
    required=True,
    help="Path to JSON config validated against CcfRegistrationConfig.",
)
def register_ccf_command(config_path: Path) -> None:
    """Register one mouse section to the Allen CCFv3."""
    from merxen.ccf_registration.stage import run_ccf_registration

    cfg = load_config_from_json(config_path, CcfRegistrationConfig)
    assert isinstance(cfg, CcfRegistrationConfig)
    paths = run_ccf_registration(cfg)
    click.echo("CCF registration complete:")
    for key, value in paths.items():
        click.echo(f"- {key}: {value}")
