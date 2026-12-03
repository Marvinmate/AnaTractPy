Scientific methods
==================

The primary unit is an observation for SUBJECT and historical COHORT, and a
distinct participant for the population estimators. Streamlines use physical
RAS millimetres. The registered image grid and its affine map voxels to physical
coordinates. The versioned analysis YAML and command arguments define all defaults.

Individual tractography
-----------------------

Extraction consumes a whole-brain tractogram, source mask and parcellation in
DWI space. A curve must have at least two vertices. Either endpoint may be the
source; the opposite endpoint must have a nonzero label outside the source.
MRtrix preselection and the exact endpoint check preserve the historical
half-even voxel rounding. There is no minimum length filter. The cleaning stage
uses scilpy and retains winding angle below 220 degrees. The hemisphere check uses
the two endpoints and a 1 mm midline tolerance. These anatomical criteria affect
which fibers enter every downstream denominator.

Radiation assignment consumes the resulting tracks, target lookup and classification
YAML. Ordered anatomical selectors assign ATR, STR, PTR and ITR. OTHER catches the
remaining valid assignments. The outputs preserve classified TCKs and counts.
Streamline counts depend on seeding, tracking and termination rules in the input
tractogram; interpret them as counts of reconstructed paths.

Nuclei and connectivity
-----------------------

FreeSurfer thalamic nuclei v13 provides anatomical labels in T1 space. The
pipeline transfers discrete labels to the configured DWI reference and reads
each selected nucleus. By default a streamline contributes through intersection
with the nucleus. Optional endpoint assignment requires exactly one endpoint in
the global thalamus. These rules can give different answers to an anatomical
question. An empty mask and a valid mask intersected by zero streamlines have
distinct inventory states. The FreeSurfer atlas is described by Iglesias et al.
in :doc:`references`.

MRtrix endpoint assignment uses the configured 2 mm radial search. A count
matrix element records the number of assigned streamlines for a label pair.
Transforms for display use log(1 + count). The default SUBJECT tables retain
30 top targets. COHORT excludes the configured target IDs 209–224 by default;
it retains 50 targets for the cohort and 10 for each single-nucleus report.
Label order, zero cells, missing nucleus vectors and ties affect interpretation.
This workflow has no histological reference for individual nucleus–cortex edges.

Diffusion metrics, density and projection
-----------------------------------------

The four tensor metrics are FA, MD, RD and AD. FA is unitless; diffusivities
retain the input units. Subject projection voxels satisfy density d > 0.
For metric m, the weighted mean is sum(d m) / sum(d). A zero denominator
yields NaN. Projection and anatomical masks have separate counts. Subject
dispersion uses the population standard deviation. Nucleus masks also support
unweighted summaries, which use the anatomical voxels. Cohort microstructure
maps retain finite positive observations and require at least ceil(0.90 N)
contributors by default. Retain the coverage map with the estimate.

Subject tracks and DTI maps are projected into the symmetric pediatric NIHPD
space using the ordered DWI/T1/template transformations. Discrete label and
continuous-image interpolation follow the individual module definitions. The DTI
module uses linear interpolation for both image resampling steps.
TCK coordinates require the matching point-transform conventions. Compare the
affine, voxel grid, orientation and effective transformations before pooling.
For participant i with density D_i(v), occurrence is the fraction of the
selected participants with D_i(v) > 0. Mean individual density is the sum
of D_i(v) divided by the applicable observation count. Occurrence, streamline
density and connectivity support measure different quantities.

Population estimators
---------------------

**Consensus_Geomean** balances real streamlines across participants. Compute
binary participant presence maps, project leave-one-out occurrence onto each
curve and score its finite samples by exp(mean(log(x + 0.000001))). An empty
sample set scores zero. At each threshold, retain qualifying tracks, take the
common per-participant quota and sample deterministically. This emits original
curves. A reused historical result must pass the archive's participant,
population, parameter, reference and ordering checks. The seed affects selection
even when counts agree.

**Consensus_Centroid** discovers a dictionary separately in each cohort from
the balanced 50% Geomean inputs. A deterministic 20% participant holdout is
excluded from dictionary discovery. Up to 64 curves per discovery participant
are resampled to 24 points. Within-participant and pooled QuickBundles stages
generate candidate families. Reorient aligned members, average first within
participant and then across contributing participants. Matching applies a strict
4 mm MDF and endpoint cap of 6 mm. For each retained family write the mean curve,
family ID and participant frequency. A pooled, multi-cohort dictionary defines
different families. See Garyfallidis et al. for the clustering primitive.

**Population_Mean_Stratified** draws a master of round(sum(n_i)/N) curves,
where n_i is the number in participant i. Stratify by endpoints, length and
midpoint (8 mm, 8 mm and 12 mm bins respectively); permute ties using the run
seed. A systematic draw preserves ordered source and local indices. Match each
24-point anchor to the nearest qualifying curve per participant in either orientation.
MDF is the smaller mean Euclidean pointwise distance under the two orientations;
the endpoint cap applies in the selected orientation. At threshold t retain
anchors supported by at least ceil(tN) participants. Publish the original selected
geometry with source identity and support. A missing bundle with a certified
zero count remains in its defined denominator.

**Population_Mean_Geometric** takes the first-pass, orientation-aligned matches,
averages matched coordinates across contributing participants, and re-evaluates
support against the fitted geometry. Its retained track coordinates and support can
differ from the stratified product. Its default distance and endpoint limits are
4 and 6 mm. Fitted curves can pass outside an anatomical mask; inspect the mask
and distance QC.

**Population_Mean_FA** retains the stratified TCK order and coordinates. Sample
each participant's own registered diffusion maps along the matched 24-point
curve with trilinear interpolation. A participant contributes one mean per
metric and anchor if all sampled values are valid; FA also has its range checked.
Compute the across-participant mean and sample SD with explicit coverage. A single
contributor has undefined sample SD. Write TSV statistics and per-vertex display
scalars with TCK-compatible TSF separators. Gray denotes FA below 0.30, yellow
[0.30, 0.35), green [0.35, 0.40), blue at least 0.40 and white missing. The
TSF display sentinel -1 carries missingness, not a physical FA measurement.

Uncertainty and QC
------------------

The fixed-anchor bootstrap draws N participant indices with replacement, or
equivalently multinomial multiplicities. For each of the 1,000 draws, recompute
weighted support from the fixed participant-by-anchor matrix. The reconstruction
bootstrap performs 50 participant resamples, reselects the master and rematches
geometry. The resampling stream uses seed + 201 and the master seed for replicate
r is seed + 5000 + r (one-based). It measures sampling variation of this algorithm.
Keep replicate IDs, seeds, matching limits, population definition and interval
summaries together. Fixed-anchor stability and reconstruction stability answer
different questions.

Spatial QC checks aligned grids, field of view, image coverage and mask excursions;
the subject and cohort reports summarize counts, warnings, exclusions and missing
measurements. Inspect the tables, the original images and the three planes before
interpreting a group difference. Tractography, anatomical labeling, registration
and population sampling each introduce uncertainty. The consensus policy, the
stratified master, the fitted mean and the project-specific bootstrap protocol
are NeuroLines/AnaTractPy methods. Literature citations identify their software
and anatomical components.
