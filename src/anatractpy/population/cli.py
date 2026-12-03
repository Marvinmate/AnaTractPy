"""Standalone CLIs for the population estimators; absolute paths are never required."""
import argparse
from importlib.metadata import version
from pathlib import Path
import sys

COMMANDS = {
    'anatractpy_population_inventory': ('inventory', 'Validate NIHPD inputs and construct the included/excluded population.', 'records execution roots archive-sources? participants previous settings reference mask out geometry? metrics?'),
    'anatractpy_population_inputs': ('inputs', 'Materialize the verified geometry or DTI dependency set.', 'manifest kind out'),
    'anatractpy_population_prepare': ('prepare', 'Resample a consecutive participant batch to 24 arclength samples.', 'geometry reference start count out'),
    'anatractpy_population_master': ('master', 'Construct the canonical stratified master and reference maps.', 'geometry batches reference mask seed out'),
    'anatractpy_population_match': ('match', 'Find exact participant matches for the stratified master anchors.', 'prepared queries? start count workers out'),
    'anatractpy_population_geometric_queries': ('geometric_queries', 'Construct arclength queries for the mean of direction-aligned participant matches.', 'prepared matches out'),
    'anatractpy_population_normative': ('normative', 'Reduce verified match batches into normative products.', 'prepared matches queries? geometric-matches? reference mask method workers out'),
    'anatractpy_population_microstructure': ('microstructure', 'Estimate matched-participant DTI values and emit track scalars.', 'prepared normative metrics reference out'),
    'anatractpy_consensus_geomean_population': ('geomean', 'Build the balanced historical leave-one-participant-out spatial consensus.', 'geometry reference seed archive historical-report? historical-tracks? certificates? out'),
    'anatractpy_consensus_centroid': ('centroid', 'Build centroid families from the balanced 50% spatial consensus.', 'geometry geomean out'),
    'anatractpy_population_bootstrap_reference': ('reference', 'Rasterize reference maps for whole-population bootstrap reconstruction.', 'prepared normative reference out'),
    'anatractpy_population_bootstrap_fixed': ('fixed', 'Evaluate a consecutive block of fixed-anchor bootstrap replicates.', 'prepared normative first count out'),
    'anatractpy_population_bootstrap_reconstruction': ('reconstruction', 'Rebuild normative masters for a consecutive bootstrap replicate batch.', 'prepared normative reference maps first count out'),
    'anatractpy_population_bootstrap_summary': ('summary', 'Reduce all fixed-anchor and full reconstruction bootstrap batches.', 'prepared normative fixed reconstructions out'),
    'anatractpy_population_render': ('render', 'Render the validated sagittal, coronal and axial 4 × 3 boards.', 'metrics geomean centroid display out'),
}
HELP = {
    'records':'Live JSON records, optional with archive input.',
    'execution':'Reconciled execution ledger for live records.',
    'archive-sources':'Explicit archive source descriptors referring to staged manifest, parameters, ledger or census; requires --records.',
    'roots':'One or more exported SUBJECT roots; mutually exclusive with live records as scientific inputs.',
    'previous':'Previously published population provenance to validate.',
    'participants':'Optional participant/session selection TSV.',
    'settings':'Scientific configuration JSON containing a single cohort identifier.',
    'reference':'NIHPD reference NIfTI defining the voxel grid.',
    'mask':'NIHPD brain mask aligned to the reference.',
    'geometry':'Verified geometry directory (optional output for inventory).',
    'metrics':'Verified DTI directory, or fitted FA/Stratified products for render (optional output for inventory).',
    'manifest':'Canonical JSON participant records (paths may be relative to this file).',
    'kind':'Dependency domain to stage.',
    'out':'New output directory for this operation.',
    'start':'First participant index (zero-based, canonical subject/session order).',
    'count':'Positive number of participants or replicates in this batch.',
    'batches':'All participant preparation batch directories, in any order.',
    'seed':'Validated population master or historical spatial-consensus seed.',
    'prepared':'Prepared population and master directory.',
    'matches':'All matching batch directories, in any order.',
    'workers':'Maximum number of concurrent participant workers or tckmap threads.',
    'method':'Normative representation to produce.',
    'queries':'Authenticated geometric mean and arclength queries, produced by anatractpy_population_geometric_queries.',
    'geometric-matches':'All matching batches from the geometric second pass.',
    'normative':'Stratified normative result directory.',
    'historical-report':'Optional historical cohort census and run parameters JSON.',
    'historical-tracks':'Individual historical consensus tractograms named by the report.',
    'certificates':'Directories of previously certified Geomean products.',
    'archive':'Optional single source archive for validated prior Geomean reuse.',
    'geomean':'Directory containing Consensus_Geomean_50.tck and calibrated provenance.',
    'centroid':'Centroid consensus directory.',
    'maps':'Reference bootstrap density directory.',
    'first':'First bootstrap replicate identifier (one-based).',
    'fixed':'All fixed-bootstrap block directories.',
    'reconstructions':'All full-bootstrap reconstruction batch directories.',
    'display':'Template T1 NIfTI in the validated NIHPD display frame.',
}


def positive(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError('Expected a positive integer')
    return number


def main(argv=None, command=None):
    name = command or Path(sys.argv[0]).name
    if name not in COMMANDS:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument('command', choices=sorted(COMMANDS))
        parser.add_argument('arguments', nargs=argparse.REMAINDER)
        options = parser.parse_args(argv)
        return main(options.arguments, options.command)
    operation, description, fields = COMMANDS[name]
    parser = argparse.ArgumentParser(prog=name, description=description)
    parser.add_argument('--version', action='version', version='%(prog)s '+version('anatractpy'))
    for field in fields.split():
        key = field.rstrip('?')
        optional = field.endswith('?') or key in {'records','execution','roots','participants','previous','archive','workers'}
        opts = dict(required=not optional, type=Path, help=HELP[key])
        if key in {'batches','matches','geometric-matches','fixed','reconstructions','roots','historical-tracks','certificates'}:
            opts['nargs'] = '+'
        if key in {'first','count','workers'}:
            opts['type'] = positive
        if key in {'start','seed'}:
            opts['type'] = int
        if key=='workers':
            opts['default'] = 1
        if key in {'kind','method'}:
            opts['type'] = str
            opts['choices'] = ('geometry','metrics') if key=='kind' else ('stratified','geometric')
        parser.add_argument('--'+key, **opts)
    args = parser.parse_args(argv)
    if operation=='inventory' and not (args.records or args.roots):
        parser.error('supply --records and its ledger, or --roots')
    if operation=='inventory' and args.archive_sources and (not args.records or args.roots or args.execution):
        parser.error('--archive-sources requires --records and is exclusive with --roots and --execution')
    from . import stages
    if operation=='inventory':
        stages.inventory_stage(args)
    elif operation=='inputs':
        stages.stage_inputs(args.manifest,args.kind,args.out)
    elif name.startswith('anatractpy_population_bootstrap_'):
        stages.bootstrap(args,operation)
    else:
        getattr(stages,operation)(args)


if __name__ == '__main__':
    main()
