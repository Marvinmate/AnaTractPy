"""Lazy domain CLI; one parser contract for all scientific helpers."""
import argparse
from importlib import import_module
from pathlib import Path
import json
import sys

from . import __version__
from .records import COUNTS
from .argument_help import HELP

SHARED = {
    '--output-dir': {'required': True},
    '--output': {'required': True},
    '--subject': {'required': True},
    '--session': {'default': ''},
    '--source-tck': {'type': Path, 'required': True},
    '--lut-txt': {'required': True},
    '--segmentation': {'type': Path, 'required': True},
    '--global-mask': {'type': Path, 'required': True},
    '--mode': {'choices': ('intersection', 'endpoint'), 'required': True},
    '--labels-tsv': {'required': True},
    '--top-k': {'type': int, 'default': 30},
    '--phase': {'choices': ('prepare', 'finalize'), 'required': True},
    '--matrix-manifest': {'required': True},
    '--workdir': {'type': Path, 'required': True},
}

COMMANDS = {
    'contracts input': ('contracts', 'input_contract', [
        (['--root'], {}),
        (['--observations'], {'type': Path, 'help':'Ordered or unordered NDJSON subject/session manifest supplied by the workflow.'}),
        (['--settings'], {'required': True}),
        (['--participants'], {}),
        '--output-dir',
    ]),
    'contracts reconcile': ('contracts', 'reconcile_run', [
        (['--contract'], {'required': True}),
        (['--events'], {'required': True}),
        (['--run-subject'], {'choices': ('true', 'false'), 'required': True}),
    ]),
    'contracts publish': ('contracts', 'publish_slim', [
        (['--config'], {'required': True}),
        (['--source'], {'action': 'append', 'default': []}),
        '--output',
        (['--manifest'], {'required': True}),
    ]),
    'tractography classify': ('tractography', 'classify', [
        (['stage'], {'choices': ('prepare', 'correct', 'finalize')}),
        (['--subject'], {'default': ''}),
        '--session',
        (['--source-tck'], {'type': Path}),
        (['--atlas-dwi'], {'type': Path}),
        (['--lut-txt'], {'type': Path}),
        (['--classification-config'], {'type': Path}),
        (['--source-labels'], {'type': Path}),
        (['--grouped-atlas'], {'type': Path, 'default': Path('grouped_atlas.nii.gz')}),
        (['--policy'], {'type': Path, 'default': Path('classification_policy.json')}),
        (['--raw-assignments'], {'type': Path, 'default': Path('raw_assignments.txt')}),
        (['--corrected-assignments'], {'type': Path, 'default': Path('corrected_assignments.txt')}),
        (['--statistics'], {'type': Path, 'default': Path('classification_statistics.json')}),
        (['--edges-dir'], {'type': Path, 'default': Path('edges')}),
        (['--output-dir'], {'type': Path, 'default': Path('.')}),
    ]),
    'tractography extract': ('tractography', 'extract', [
        (['--candidate-tck'], {'required': True, 'type': Path}),
        (['--original-tractogram'], {'required': True, 'type': Path}),
        (['--source-mask'], {'required': True, 'type': Path}),
        (['--atlas'], {'required': True, 'type': Path}),
        (['--input-count'], {'required': True, 'type': int}),
        '--subject',
        '--session',
        (['--region'], {'required': True}),
        (['--lut'], {'required': True, 'type': Path}),
        (['--canonical-labels'], {'required': True, 'type': Path}),
    ]),
    'tractography hemisphere-masks': ('tractography', 'hemisphere_masks', [
        (['--reference'], {'required': True}),
        (['--left-region'], {'required': True}),
        (['--right-region'], {'required': True}),
        (['--left-output'], {'required': True}),
        (['--right-output'], {'required': True}),
        (['--report-output'], {'required': True}),
        (['--tolerance'], {'type': float, 'default': 1.0, 'help': 'Neutral band around the subject-specific midline, in mm.'}),
    ]),
    'tractography mask-inventory': ('tractography', 'mask_inventory', [
        (['--atlas'], {'type': Path, 'required': True}),
        (['--selectors'], {'type': Path, 'required': True}),
        (['--canonical-labels'], {'type': Path}),
        (['--parent-region'], {}),
        (['--atlas-labels'], {'type': Path, 'required': True}),
        (['--output-dir'], {'type': Path, 'required': True}),
    ]),
    'nuclei prepare': ('nuclei', 'prepare_assignment', [
        (['--labels'], {'type': Path, 'required': True}),
        '--segmentation',
        '--global-mask',
        '--source-tck',
        '--mode',
    ]),
    'nuclei collect': ('nuclei', 'collect_density', [
        '--subject',
        '--session',
        '--mode',
        '--segmentation',
        '--source-tck',
        (['--reference-b0'], {'type': Path, 'required': True}),
        '--global-mask',
        (['--manifest'], {'type': Path, 'required': True}),
        (['--endpoint-report'], {'type': Path, 'required': True}),
        (['--nucleus-dirs'], {'type': Path, 'nargs': '+', 'required': True}),
        (['--output-dir'], {'type': Path, 'required': True}),
    ]),
    'nuclei restore-header': ('nuclei', 'restore_header', [
        (['--segmentation'], {'required': True}),
        (['--mask'], {'required': True}),
        '--output',
    ]),
    'connectivity nuclei': ('nucleus_connectivity', 'nucleus_connectomes', [
        '--subject',
        '--session',
        (['--tractograms-dir'], {'required': True}),
        (['--atlas-dwi'], {'required': True}),
        '--lut-txt',
        '--labels-tsv',
        (['--nuclei-selector'], {'required': True}),
        '--output-dir',
        '--top-k',
        '--phase',
        (['--matrix-plan'], {'type': Path}),
    ]),
    'connectivity subject-summary': ('connectivity', 'subject_summary', [
        '--subject',
        '--session',
        '--lut-txt',
        '--labels-tsv',
        (['--analysis-region'], {'required': True, 'help': 'Anatomical source region selected from the canonical atlas labels, e.g. thalamus or hippocampus.'}),
        '--matrix-manifest',
        '--output-dir',
        '--top-k',
    ]),
    'connectivity validate': ('connectivity', 'validate', [
        '--subject',
        '--session',
        '--lut-txt',
        '--matrix-manifest',
        (['--report-json'], {'required': True}),
        (['--report-tsv'], {'required': True}),
        (['--fail-on-validation-error'], {'action': argparse.BooleanOptionalAction, 'default': True}),
    ]),
    'connectivity cohort-matrix': ('cohort_connectivity', 'cohort_matrix', [
        (['--nuclei-dirs'], {'nargs': '+', 'type': Path}),
        (['--nuclei-manifest'], {'type':Path,'help':'NDJSON records with root, meta, mapping and vector input paths. Optional --nuclei-dirs supplies relocated roots in record order.'}),
        (['--output-dir'], {'required': True, 'type': Path}),
        (['--top-n-nuclei'], {'type': int, 'default': 12}),
        (['--top-k'], {'type': int, 'default': 50}),
        (['--single-nucleus-top-k'], {'type': int, 'default': 10}),
        (['--presence-thresholds'], {'default': '0.50,0.75,0.90'}),
        (['--exclude-target-labels'], {'default': '209-224', 'help': 'Comma-separated target atlas labels/ranges to exclude. Example: 209-224 or 10,20,209-224. Background is always excluded automatically.'}),
        (['--positive-threshold'], {'type': float, 'default': 0.0}),
        '--phase',
        (['--matrix-workdir'], {'type': Path, 'required': True}),
    ]),
    'microstructure subject': ('microstructure', 'subject', [
        '--subject',
        '--session',
        (['--fa'], {'required': True}),
        (['--md'], {'required': True}),
        (['--rd'], {'required': True}),
        (['--ad'], {'required': True}),
        (['--cleaned-source-tck'], {'required': True}),
        (['--bundle-tractograms'], {'nargs': '*', 'default': []}),
        (['--bundle-density-maps'], {'nargs': '*', 'default': []}),
        (['--segmentation-dwi'], {'required': True}),
        (['--nuclei-root'], {'required': True}),
        (['--nucleus-inputs'], {'type':Path,'help':'JSON list of nucleus name, density, mask, tractogram and certified streamline_count, relative to --nuclei-root or absolute.'}),
        (['--global-density'], {'type':Path,'help':'Density of --cleaned-source-tck on the FA grid, computed by MRtrix tckmap.'}),
        '--output-dir',
        (['--map-phase'], {'choices': ('prepare', 'finalize'), 'required': True}),
        (['--map-workdir'], {'type': Path, 'required': True}),
    ]),
    'microstructure cohort': ('microstructure', 'cohort', [
        (['--input-manifest'], {'type': Path}),
        (['--input'], {'nargs': '+', 'required': False, 'type': Path, 'help': 'Subject FA/MD/RD/AD maps already projected to NIHPD.'}),
        (['--reference'], {'required': True, 'type': Path, 'help': 'NIHPD reference defining the expected cohort grid.'}),
        (['--output-dir'], {'required': True, 'type': Path}),
        '--phase',
        '--workdir',
        (['--min-coverage'], {'type': float, 'default': 0.9, 'help': 'Minimum fraction of subjects contributing a valid voxel for that voxel to enter the cohort mean. Must be in the interval (0, 1].'}),
    ]),
    'density cohort': ('density', 'cohort', [
        (['--input-manifest'], {'type': Path}),
        (['--input'], {'nargs': '+', 'required': False, 'help': 'Density maps encoded as subject|session|bundle|path'}),
        (['--output-dir'], {'required': True, 'type': Path}),
        '--phase',
        '--workdir',
    ]),
    'consensus cohort': ('consensus', 'cohort', [
        (['--input'], {'nargs': '+', 'required': True, 'help': 'subject|session|bundle_name|tractogram'}),
        (['--reference'], {'required': True, 'type': Path}),
        (['--presence-maps'], {'nargs': '+', 'required': True, 'type': Path}),
        (['--occurrence-map'], {'required': True, 'type': Path}),
        (['--loo-maps'], {'nargs': '+', 'required': True, 'type': Path}),
        (['--projected-tractograms'], {'nargs': '+', 'required': True, 'type': Path}),
        (['--output-dir'], {'required': True, 'type': Path}),
        (['--thresholds'], {'default': '0.50,0.75,0.90'}),
        (['--seed'], {'type': int, 'default': 20260814}),
    ]),
    'qc subject': ('qc', 'subject', [
        '--subject',
        '--session',
        (['--bundle-inventory-json'], {'required': True}),
        (['--thalamic-segmentation-json'], {'required': True}),
        (['--nuclei-inventory-json'], {'required': True}),
        (['--nuclei-connectomes-json'], {'required': True}),
        (['--connectivity-validation-json'], {'required': True}),
        (['--microstructure-json'], {'required': True}),
        (['--microstructure-csv'], {'required': True}),
        '--output-dir',
    ]),
    'qc cohort': ('qc', 'cohort', [
        (['--subject-qc'], {'nargs': '+', 'required': True}),
        (['--microstructure-csv'], {'nargs': '+', 'required': True}),
        '--output-dir',
    ]),
    'qc spatial': ('spatial_qc', 'spatial', [
        (['--input-manifest'], {'type': Path}),
        (['--tracts'], {'nargs': '+', 'default': None}),
        (['--subject-root'], {'required': False, 'help': 'Optional published subject root for standalone/manual QC.'}),
        (['--input'], {'nargs': '+', 'required': False, 'help': 'Channel-driven density maps encoded as subject|session|tract|path.'}),
        (['--session'], {'default': 'ses-baseline'}),
        '--output-dir',
        (['--thresholds'], {'default': '0.5,0.75,0.9'}),
    ]),
    'qc report': ('qc_report', 'report', [
        (['--spatial-decisions-tsv'], {}),
        (['--spatial-bundles-tsv'], {}),
        (['--cohort-subjects-tsv'], {'required': True}),
        (['--cohort-metrics-tsv'], {'required': True}),
        (['--spatial-subjects-tsv'], {'required': True}),
        (['--connectivity-dir'], {'required': False}),
        (['--connectograms-dir'], {'required': False}),
        '--output',
        (['--custom-content-dir'], {'type': Path, 'help': 'Directory of MultiQC custom-content tables and figures'}),
    ]),
    'visualization connectograms': ('visualization', 'connectograms', [
        (['--connectivity-dir'], {'required': True, 'type': Path}),
        (['--output-dir'], {'required': True, 'type': Path}),
        (['--top-edges'], {'type': int, 'default': 15, 'help': 'Maximum number of strongest surviving connections displayed per nucleus in each connectogram. Visualization only; cohort matrices are unchanged. Use 0 to disable this filtering.'}),
    ]),
}


COMMANDS.update({
    "tractography mask-ids": ("records", "mask_ids", [
        (["--input"], {"type": Path, "required": True, "help": "Selector dictionary generated for the atlas."}),
        (["--side"], {"required": True, "help": "Selector key (for example left or right)."}),
    ]),
    "nuclei record": ("records", "nucleus_record", [
        (["--folder"], {"type": Path, "required": True, "help": "Nucleus directory containing mask/density; receives record.json."}),
        (["--label-id"], {"type": int, "required": True}),
        (["--name"], {"required": True}),
        (["--status"], {"choices": ("success", "skipped"), "default": "success"}),
        (["--reason"], {"default": ""}),
        (["--count"], {"default": "", "help": "Streamline count when status is success."}),
        (["--stub"], {"action": "store_true", "help": "Write the schema fixture for a Nextflow stub task."}),
    ]),
    "tractography hemisphere-report": ("records", "hemisphere_report", [
        *[([f"--{key}"], {"required": True}) for key in (
            "id", "subject", "session", "region", "loop-cleaned-tck", "reference-b0", "left-region",
            "right-region", "filtered-tck", "removed-tck", "left-halfspace", "right-halfspace")],
        (["--angle"], {"type": json.loads, "required": True, "help": "Loop angle as the original JSON number."}),
        (["--tolerance"], {"type": json.loads, "required": True, "help": "Neutral band (mm)."}),
        *[([f"--{key.replace('_','-')}"], {"type": int, "required": True}) for key in COUNTS],
        (["--removed-percentage"], {"type": float, "required": True}),
        (["--report-json"], {"type": Path, "default": Path("hemisphere_filtering.json")}),
        (["--report-tsv"], {"type": Path, "default": Path("hemisphere_filtering.tsv")}),
    ]),
})

DESCRIPTIONS = {
    "contracts input": "Validate subject/session inputs, atlas geometry and the selection contract.",
    "contracts reconcile": "Reconcile subject events against the expected population.",
    "contracts publish": "Materialize the contracted slim subject publication and manifest.",
    "tractography classify": "Prepare, correct or finalize endpoint assignments to anatomical radiations.",
    "tractography extract": "Retain anatomically eligible endpoint connections from the candidate TCK.",
    "tractography hemisphere-masks": "Build subject-specific hemisphere masks in the reference grid.",
    "tractography mask-inventory": "Build and inventory masks for selected atlas labels.",
    "tractography mask-ids": "Read an ordered selector from a mask inventory.",
    "tractography hemisphere-report": "Write the ipsilateral endpoint classification report.",
    "nuclei prepare": "Prepare discrete nuclei assignments from a labeled segmentation.",
    "nuclei collect": "Collect nucleus density records and their assignment provenance.",
    "nuclei restore-header": "Apply the segmentation header to the computed discrete mask.",
    "nuclei record": "Write density and mask statistics for one thalamic nucleus.",
    "connectivity nuclei": "Prepare or finalize thalamic nucleus-to-target connectivity.",
    "connectivity subject-summary": "Summarize individual source-to-target matrices and ranks.",
    "connectivity validate": "Validate matrix dimensions, symmetry, values and labels.",
    "connectivity cohort-matrix": "Aggregate the declared participants' connectivity and presence matrices.",
    "microstructure subject": "Prepare or finalize density-weighted FA, MD, RD and AD statistics.",
    "microstructure cohort": "Aggregate NIHPD microstructure maps with the declared coverage policy.",
    "density cohort": "Aggregate anatomically aligned density maps by observation and bundle.",
    "consensus cohort": "Select balanced population consensus streamlines using leave-one-out scores.",
    "qc subject": "Compute subject-level QC metrics and decisions.",
    "qc cohort": "Compute robust group QC statistics for the selected population.",
    "qc spatial": "Compute leave-one-out spatial coverage and overlap decisions.",
    "qc report": "Prepare QC policy comparisons and MultiQC custom content.",
    "visualization connectograms": "Render cohort connectivity with the validated MNE circle layout.",
}


def command_name(command):
    return "anatractpy_" + command.replace(" ", "_").replace("-", "_")


FIXED_OUTPUTS = {
    "contracts reconcile": "In the working directory: observation_execution.json and observation_execution.tsv.",
    "tractography extract": "In the working directory: the extracted TCK/TRK and region and source extraction inventories.",
    "nuclei prepare": "In the working directory: rounded_segmentation.nii.gz, nuclei_manifest.tsv and endpoint_assignment.json.",
    "tractography mask-ids": "The ordered IDs are written to standard output.",
    "nuclei record": "The report is written as record.json inside --folder.",
}


def command_parser(command, prog):
    module, function, arguments = COMMANDS[command]
    parser = argparse.ArgumentParser(prog=prog, description=DESCRIPTIONS[command],
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter,
                                     epilog=FIXED_OUTPUTS.get(command))
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    for argument in arguments:
        flags, options = ([argument], SHARED[argument]) if isinstance(argument, str) else argument
        options = dict(options)
        if "help" not in options:
            options["help"] = HELP[flags[0].lstrip("-")]
        parser.add_argument(*flags, **options)
    parser.set_defaults(_parser=parser, _module=module, _function=function)
    return parser


def main(argv=None):
    """Run one scientific operation; optional module interface accepts its two-word name."""
    prog = Path(sys.argv[0]).name
    argsv = sys.argv[1:] if argv is None else list(argv)
    commands = {command_name(command): command for command in COMMANDS}
    command = commands.get(prog)
    if command is None:
        if argsv[:1] == ["--version"]:
            print(__version__)
            return
        if argsv in ([], ["--help"], ["-h"]):
            print("AnaTractPy", __version__)
            for key in sorted(COMMANDS):
                print(f"  {command_name(key):39s} {DESCRIPTIONS[key]}")
            return
        command = " ".join(argsv[:2])
        if command not in COMMANDS:
            raise SystemExit(f"Unknown operation: {command}. See --help.")
        argsv = argsv[2:]
        prog = command_name(command)
    args = command_parser(command, prog).parse_args(argsv)
    if command == "nuclei record" and not args.stub and args.status == "success" and not args.count:
        args._parser.error("--count is required for a successful density measurement")
    function = getattr(import_module("." + args._module, __package__), args._function)
    return function(args)
