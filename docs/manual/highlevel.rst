High-level commands and Python API
==================================

AnaTractPy 0.7.1 provides 31 high-level commands.
The 42 historical scientific entry points remain available.

Command reference
-----------------

bootstrap
~~~~~~~~~

.. code-block:: text

    usage: anatractpy bootstrap [-h] [--fixed FIXED]
                                [--reconstruction RECONSTRUCTION]
                                [--block-size BLOCK_SIZE]
                                input output
    
    Historical fixed and reconstruction bootstrap from a stratified population-
    mean run
    
    positional arguments:
      input
      output
    
    options:
      -h, --help            show this help message and exit
      --fixed FIXED
      --reconstruction RECONSTRUCTION
      --block-size BLOCK_SIZE

centroid
~~~~~~~~

.. code-block:: text

    usage: anatractpy centroid [-h] input output
    
    Historical equal-participant centroids from a consensus run
    
    positional arguments:
      input
      output
    
    options:
      -h, --help  show this help message and exit

classify
~~~~~~~~

.. code-block:: text

    usage: anatractpy classify [-h] [--force] input atlas output
    
    Direct atlas endpoint assignment in shared RAS+ mm; no radial search
    
    positional arguments:
      input
      atlas
      output
    
    options:
      -h, --help  show this help message and exit
      --force

cluster
~~~~~~~

.. code-block:: text

    usage: anatractpy cluster [-h] [--distance DISTANCE] [--points POINTS]
                              input output
    
    QuickBundles geometric clustering, input order
    
    positional arguments:
      input
      output               New output directory
    
    options:
      -h, --help           show this help message and exit
      --distance DISTANCE  QuickBundles threshold in mm (default: 4)
      --points POINTS      Arclength samples (default: 24)

compare
~~~~~~~

.. code-block:: text

    usage: anatractpy compare [-h] [--mdf MDF] [--endpoint ENDPOINT]
                              [--batch-size BATCH_SIZE]
                              a b
    
    Tractograms must already share physical RAS+ mm space
    
    positional arguments:
      a                     Query tractogram (TCK)
      b                     Reference tractogram (TCK)
    
    options:
      -h, --help            show this help message and exit
      --mdf MDF             Exclusive MDF threshold in mm (default: 4)
      --endpoint ENDPOINT   Inclusive cap for each endpoint in mm (default: 6)
      --batch-size BATCH_SIZE
                            Query block size (default: 16384)

connectogram
~~~~~~~~~~~~

.. code-block:: text

    usage: anatractpy connectogram [-h] [--top-k TOP_K] [--labels LABELS]
                                   [--force]
                                   matrix output
    
    Render positive undirected edges; self connections omitted
    
    positional arguments:
      matrix
      output           PNG, SVG or PDF
    
    options:
      -h, --help       show this help message and exit
      --top-k TOP_K    Union of strongest K edges per node; 0 displays all
                       (default: 12)
      --labels LABELS  Optional TSV with id and name columns
      --force

connectome
~~~~~~~~~~

.. code-block:: text

    usage: anatractpy connectome [-h] [--force] input atlas output
    
    Count both-endpoint assignments in an aligned integer atlas; no radial search
    
    positional arguments:
      input       Input TCK
      atlas       3D integer label NIfTI, same RAS+ mm space
      output      Labeled symmetric CSV
    
    options:
      -h, --help  show this help message and exit
      --force

connectome-mean
~~~~~~~~~~~~~~~

.. code-block:: text

    usage: anatractpy connectome-mean [-h] [--pattern PATTERN]
                                      [--thresholds THRESHOLDS]
                                      [--positive-threshold POSITIVE_THRESHOLD]
                                      input output
    
    Equal-participant mean and connection prevalence; same atlas and matrix
    definitions
    
    positional arguments:
      input                 Directory containing one labeled CSV per participant
      output                New output directory
    
    options:
      -h, --help            show this help message and exit
      --pattern PATTERN
      --thresholds THRESHOLDS
                            Comma-separated inclusive prevalence fractions
      --positive-threshold POSITIVE_THRESHOLD
                            Connection must exceed this value to count as present

consensus
~~~~~~~~~

.. code-block:: text

    usage: anatractpy consensus [-h] --reference REFERENCE [--pattern PATTERN]
                                [--seed SEED]
                                input output
    
    One TCK per participant, already in common template space; external MRtrix
    tools required
    
    positional arguments:
      input
      output
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
      --pattern PATTERN
      --seed SEED

convert
~~~~~~~

.. code-block:: text

    usage: anatractpy convert [-h] [--reference REFERENCE] [--drop-metadata]
                              [--force]
                              input output
    
    positional arguments:
      input
      output
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
                            Reference NIfTI for TCK to TRK; already in same space
      --drop-metadata       Allow loss of TRK point/streamline scalars
      --force

density
~~~~~~~

.. code-block:: text

    usage: anatractpy density [-h] --reference REFERENCE [--force] input output
    
    Input TCK and reference must already share physical RAS+ mm space
    
    positional arguments:
      input                 Input TCK
      output                Output NIfTI (.nii or .nii.gz)
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
                            3D reference NIfTI
      --force

density-mean
~~~~~~~~~~~~

.. code-block:: text

    usage: anatractpy density-mean [-h] --reference REFERENCE [--pattern PATTERN]
                                   input output
    
    One aligned map per participant; no registration or harmonization
    
    positional arguments:
      input
      output                New output directory
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
      --pattern PATTERN

endpoints
~~~~~~~~~

.. code-block:: text

    usage: anatractpy endpoints [-h] --reference REFERENCE [--force] input output
    
    Input TCK and reference must already share physical RAS+ mm space
    
    positional arguments:
      input                 Input TCK
      output                Output NIfTI (.nii or .nii.gz)
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
                            3D reference NIfTI
      --force

extract
~~~~~~~

.. code-block:: text

    usage: anatractpy extract [-h] [--force] --mask MASK
                              [--mode {intersection,endpoint,both-endpoints}]
                              input output
    
    positional arguments:
      input                 Input TCK in RAS+ mm
      output                Output TCK
    
    options:
      -h, --help            show this help message and exit
      --force               Replace an existing output (never the input)
      --mask MASK           Positive 3D NIfTI mask, already in the same physical
                            space
      --mode {intersection,endpoint,both-endpoints}

filter
~~~~~~

.. code-block:: text

    usage: anatractpy filter [-h] [--force] [--min-length MIN_LENGTH]
                             [--max-length MAX_LENGTH]
                             input output
    
    positional arguments:
      input                 Input TCK in RAS+ mm
      output                Output TCK
    
    options:
      -h, --help            show this help message and exit
      --force               Replace an existing output (never the input)
      --min-length MIN_LENGTH
                            Inclusive minimum length, mm
      --max-length MAX_LENGTH
                            Inclusive maximum length, mm

info
~~~~

.. code-block:: text

    usage: anatractpy info [-h] [--format {text,json,tsv}] [--eager] input
    
    Inspect tractogram metadata and geometry.
    
    positional arguments:
      input                 Input TCK or TRK tractogram.
    
    options:
      -h, --help            show this help message and exit
      --format {text,json,tsv}
                            Output format (default: text).
      --eager               Load all streamlines into memory.

match
~~~~~

.. code-block:: text

    usage: anatractpy match [-h] [--mdf MDF] [--endpoint ENDPOINT]
                            [--batch-size BATCH_SIZE] [--output OUTPUT] [--force]
                            a b
    
    Tractograms must already share physical RAS+ mm space
    
    positional arguments:
      a                     Query tractogram (TCK)
      b                     Reference tractogram (TCK)
    
    options:
      -h, --help            show this help message and exit
      --mdf MDF             Exclusive MDF threshold in mm (default: 4)
      --endpoint ENDPOINT   Inclusive cap for each endpoint in mm (default: 6)
      --batch-size BATCH_SIZE
                            Query block size (default: 16384)
      --output OUTPUT       Optional TSV with one row per query
      --force               Replace existing TSV, never an input

merge
~~~~~

.. code-block:: text

    usage: anatractpy merge [-h] [--force] inputs [inputs ...] output
    
    positional arguments:
      inputs
      output
    
    options:
      -h, --help  show this help message and exit
      --force

microstructure
~~~~~~~~~~~~~~

.. code-block:: text

    usage: anatractpy microstructure [-h] [--mask MASK] [--missing {strict,omit}]
                                     metric density
    
    Statistics on an aligned scalar and density map
    
    positional arguments:
      metric
      density
    
    options:
      -h, --help            show this help message and exit
      --mask MASK           Optional aligned binary mask
      --missing {strict,omit}

microstructure-mean
~~~~~~~~~~~~~~~~~~~

.. code-block:: text

    usage: anatractpy microstructure-mean [-h] --reference REFERENCE
                                          [--pattern PATTERN]
                                          [--min-coverage MIN_COVERAGE]
                                          [--positive-only]
                                          input output
    
    One aligned map per participant; no registration or harmonization
    
    positional arguments:
      input
      output                New output directory
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
      --pattern PATTERN
      --min-coverage MIN_COVERAGE
                            Minimum valid fraction (default: 0.9)
      --positive-only       Treat nonpositive scalar values as missing

nuclei
~~~~~~

.. code-block:: text

    usage: anatractpy nuclei [-h] [--force] --labels LABELS input atlas output
    
    Direct atlas endpoint assignment in shared RAS+ mm; no radial search
    
    positional arguments:
      input
      atlas
      output
    
    options:
      -h, --help       show this help message and exit
      --force
      --labels LABELS  Comma-separated positive nucleus label IDs

occurrence
~~~~~~~~~~

.. code-block:: text

    usage: anatractpy occurrence [-h] --reference REFERENCE [--force]
                                 [--pattern PATTERN]
                                 input output
    
    Input TCK and reference must already share physical RAS+ mm space
    
    positional arguments:
      input                 Directory of one TCK per participant
      output                Output NIfTI (.nii or .nii.gz)
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
                            3D reference NIfTI
      --force
      --pattern PATTERN     File selection pattern (default: *.tck)

population-mean
~~~~~~~~~~~~~~~

.. code-block:: text

    usage: anatractpy population-mean [-h] --reference REFERENCE
                                      [--pattern PATTERN] [--seed SEED] --mask
                                      MASK [--method {stratified,geometric,both}]
                                      [--thresholds THRESHOLDS] [--mdf MDF]
                                      [--endpoint ENDPOINT] [--workers WORKERS]
                                      input output
    
    One TCK per participant, already in common template space; external MRtrix
    tools required
    
    positional arguments:
      input
      output
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
      --pattern PATTERN
      --seed SEED
      --mask MASK           Aligned binary brain mask
      --method {stratified,geometric,both}
      --thresholds THRESHOLDS
      --mdf MDF
      --endpoint ENDPOINT
      --workers WORKERS

qc
~~

.. code-block:: text

    usage: anatractpy qc [-h] [--reference REFERENCE] input
    
    Geometric QC; optional FOV check, not anatomical validation
    
    positional arguments:
      input
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE

render
~~~~~~

.. code-block:: text

    usage: anatractpy render [-h] [--reference REFERENCE]
                             [--max-streamlines MAX_STREAMLINES] [--seed SEED]
                             [--force]
                             input output
    
    Three orthogonal RAS projections, not slice intersections
    
    positional arguments:
      input
      output
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
      --max-streamlines MAX_STREAMLINES
      --seed SEED
      --force

resample
~~~~~~~~

.. code-block:: text

    usage: anatractpy resample [-h] [--force] [--points POINTS] input output
    
    positional arguments:
      input            Input TCK in RAS+ mm
      output           Output TCK
    
    options:
      -h, --help       show this help message and exit
      --force          Replace an existing output (never the input)
      --points POINTS  Number of arclength samples (default: 24)

sample
~~~~~~

.. code-block:: text

    usage: anatractpy sample [-h] [--fa FA] [--md MD] [--rd RD] [--ad AD]
                             [--interpolation {linear,nearest}]
                             [--stat {mean,median,std,min,max,pointwise}]
                             [--missing {strict,omit}] [--force]
                             input files [files ...]
    
    Sample stored streamline vertices from aligned 3D NIfTI maps
    
    positional arguments:
      input
      files                 IMAGE OUTPUT.tsv or OUTPUT.tsv with named metrics
    
    options:
      -h, --help            show this help message and exit
      --fa FA
      --md MD
      --rd RD
      --ad AD
      --interpolation {linear,nearest}
      --stat {mean,median,std,min,max,pointwise}
      --missing {strict,omit}
      --force

split
~~~~~

.. code-block:: text

    usage: anatractpy split [-h] --size SIZE input output
    
    positional arguments:
      input
      output       New output directory
    
    options:
      -h, --help   show this help message and exit
      --size SIZE  Maximum streamlines per chunk

stats
~~~~~

.. code-block:: text

    usage: anatractpy stats [-h] [--format {text,json,tsv}] [--eager] input
    
    Compute detailed streamline statistics.
    
    positional arguments:
      input                 Input TCK or TRK tractogram.
    
    options:
      -h, --help            show this help message and exit
      --format {text,json,tsv}
                            Output format (default: text).
      --eager               Load all streamlines into memory.

streamfa
~~~~~~~~

.. code-block:: text

    usage: anatractpy streamfa [-h] [--reference REFERENCE] [--points POINTS]
                               [--no-png]
                               input fa output
    
    Sample an aligned FA map along each streamline and export classes, TSF, TSV
    and PNG views.
    
    positional arguments:
      input                 Input TCK in RAS+ mm
      fa                    Aligned 3D FA NIfTI
      output                New output directory
    
    options:
      -h, --help            show this help message and exit
      --reference REFERENCE
                            Optional aligned anatomical NIfTI for the PNG
                            background
      --points POINTS       Uniform arclength samples per streamline (default 24)
      --no-png              Only export quantitative and tractogram products

transform
~~~~~~~~~

.. code-block:: text

    usage: anatractpy transform [-h] --affine AFFINE [--inverse] [--force]
                                input output
    
    positional arguments:
      input
      output
    
    options:
      -h, --help       show this help message and exit
      --affine AFFINE  Plain text 4x4 source RAS mm to target RAS mm matrix
      --inverse
      --force

Python API
----------

MatchResult
~~~~~~~~~~~

.. code-block:: python

    MatchResult(query: pathlib.Path, reference: pathlib.Path, indices: numpy.ndarray, distances: numpy.ndarray, flipped: numpy.ndarray, reference_count: int, mdf: float, endpoint: float) -> None

::

    One nearest eligible reference per query; indices are zero-based.

Tractogram
~~~~~~~~~~

.. code-block:: python

    Tractogram(path, *, lazy=True)

::

    Inspect TCK and TRK tractograms in RAS+ millimetres.

TractogramResult
~~~~~~~~~~~~~~~~

.. code-block:: python

    TractogramResult(source, factory)

::

    A re-iterable lazy geometry result; write with save().

bootstrap_population
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    bootstrap_population(population, output, *, fixed=1000, reconstruction=50, block_size=100)

::

    Released fixed-anchor and full-reconstruction bootstrap on a population-mean run.

centroid_population
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    centroid_population(consensus_dir, output)

::

    Historical equal-participant centroids from a certified balanced T50 consensus.

classify_streamlines
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    classify_streamlines(source, atlas, output, *, force=False)

::

    One row per streamline; endpoints in stored order, undirected pair separate.

cluster
~~~~~~~

.. code-block:: python

    cluster(source, output, *, distance=4.0, points=24)

::

    QuickBundles on arclength-resampled curves, in input order.
    
    Produces cluster assignments and centroid geometry, not a population-balanced
    atlas. No endpoint cap. The full resampled array is held in memory.

compare
~~~~~~~

.. code-block:: python

    compare(a, b, *, mdf=4.0, endpoint=6.0, batch_size=16384)

::

    Bidirectional coverage and harmonic mean (not Dice or Jaccard).

connectogram
~~~~~~~~~~~~

.. code-block:: python

    connectogram(matrix, output, *, top_k=12, labels=None, force=False)

::

    Render union of strongest positive edges per node; diagonal omitted.

connectome
~~~~~~~~~~

.. code-block:: python

    connectome(source, atlas, output, *, force=False)

::

    Undirected endpoint counts; background/out-of-grid endpoints unassigned.
    
    Input and atlas must already share physical RAS+ mm space. No radial
    endpoint search or anatomical registration. Diagonal counted once.

connectome_mean
~~~~~~~~~~~~~~~

.. code-block:: python

    connectome_mean(sources, output, *, pattern='*.csv', thresholds=(0.5, 0.75, 0.9), positive_threshold=0.0)

::

    Equal-weight mean and prevalence of aligned, nonnegative matrices.
    
    The caller asserts one matrix per participant, identical atlas semantics,
    weighting and acquisition/processing conventions. No harmonization.

consensus_spatial
~~~~~~~~~~~~~~~~~

.. code-block:: python

    consensus_spatial(sources, output, *, reference, pattern='*.tck', seed=42)

::

    Historical balanced LOSO spatial consensus (fixed 50/75/90%).

convert
~~~~~~~

.. code-block:: python

    convert(source, output, *, reference=None, drop_metadata=False, force=False)

::

    Convert TCK/TRK geometry, explicitly authorizing TRK scalar loss.

density
~~~~~~~

.. code-block:: python

    density(source, output, *, reference, force=False)

::

    Count each streamline once per crossed voxel; no registration.

density_mean
~~~~~~~~~~~~

.. code-block:: python

    density_mean(sources, output, *, reference, pattern='*.nii*')

::

    Average valid nonnegative density maps, including zeros; no count normalization.

endpoints
~~~~~~~~~

.. code-block:: python

    endpoints(source, output, *, reference, force=False)

::

    Count both endpoints, including two in the same voxel; direction independent.

extract
~~~~~~~

.. code-block:: python

    extract(source, *, mask, mode='intersection')

::

    Keep TCK curves touching a positive mask voxel or meeting endpoint criteria.
    
    Input and mask must already share physical RAS+ mm space. Intersection
    includes stored vertices and positive-length segment crossings; isolated
    boundary contacts between vertices do not count.

filter_length
~~~~~~~~~~~~~

.. code-block:: python

    filter_length(source, *, min_length=None, max_length=None)

::

    Select curves with inclusive length bounds, in millimetres.

load
~~~~

.. code-block:: python

    load(path, *, lazy=True)

::

    Load a TCK or TRK tractogram.

match
~~~~~

.. code-block:: python

    match(query, reference, *, mdf=4.0, endpoint=6.0, batch_size=16384)

::

    Directional many-to-one matching; MDF < mdf and both endpoints <= endpoint.
    
    Files must already be aligned. Matching uses 24 arclength samples and
    the existing native engine. No registration or biological inference.

merge
~~~~~

.. code-block:: python

    merge(sources)

::

    Concatenate TCK curves in input order; no deduplication or registration.

microstructure_mean
~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    microstructure_mean(sources, output, *, reference, pattern='*.nii*', min_coverage=0.9, positive_only=False)

::

    Average one scalar map per participant; NaN denotes missing, zero is valid by default.

microstructure_stats
~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

    microstructure_stats(metric, density, *, mask=None, missing='strict')

::

    Mean on positive density support, or supplied binary mask, and density-weighted mean.

nuclei_connections
~~~~~~~~~~~~~~~~~~

.. code-block:: python

    nuclei_connections(source, atlas, output, *, labels, force=False)

::

    Counts of undirected endpoint pairs incident on explicitly selected nucleus labels.

occurrence
~~~~~~~~~~

.. code-block:: python

    occurrence(sources, output, *, reference, pattern='*.tck', force=False)

::

    Fraction of supplied participants with >=1 streamline in a voxel.
    
    One input file per participant, same bundle and coordinate space. A valid
    empty file contributes zero presence and remains in the denominator.
    Non-BIDS participant identity and cohort membership are caller assertions.

population_mean
~~~~~~~~~~~~~~~

.. code-block:: python

    population_mean(sources, output, *, reference, mask, method='stratified', thresholds=(0.5, 0.75, 0.9), mdf=4.0, endpoint=6.0, workers=1, seed=42, pattern='*.tck')

::

    Run the released estimator directly with auto-generated inputs; keep prepared caches for bootstrap.

qc_tractogram
~~~~~~~~~~~~~

.. code-block:: python

    qc_tractogram(source, *, reference=None)

::

    Geometry summary with optional vertex FOV and streamline excursion counts.

render_tractogram
~~~~~~~~~~~~~~~~~

.. code-block:: python

    render_tractogram(source, output, *, reference=None, max_streamlines=2000, seed=42, force=False)

::

    Three orthogonal RAS projections; optional central reference slices, not a 3D renderer.

resample
~~~~~~~~

.. code-block:: python

    resample(source, *, points=24)

sample
~~~~~~

.. code-block:: python

    sample(source, image=None, output=None, *, maps=None, interpolation='linear', stat='mean', missing='strict', force=False)

::

    Sample stored vertices, not arc-length-weighted values.
    
    Nonfinite/out-of-grid samples are missing, never zero-filled. Strict
    statistics require every vertex to be valid; omit uses finite vertices.

save
~~~~

.. code-block:: python

    save(source, output, *, force=False)

split
~~~~~

.. code-block:: python

    split(source, output, *, size)

::

    Split TCK into consecutive chunks of at most size streamlines.

streamfa
~~~~~~~~

.. code-block:: python

    streamfa(source, fa, output, *, reference=None, points=24, png=True)

::

    Export strict per-streamline FA means, classes and optional PNG projections.
    
    TCK and FA must already be registered in the same physical frame. No registration
    or harmonization is performed. Missing/out-of-range samples invalidate the mean.

transform
~~~~~~~~~

.. code-block:: python

    transform(source, *, affine, inverse=False)

::

    Apply a 4x4 source-RAS-mm to target-RAS-mm affine to TCK coordinates.

