"""NeuroLines cohort connectivity operations."""
from __future__ import annotations
from .io import read_json, save_labeled_heatmap, streamline_cmap

import json
from pathlib import Path
import numpy as np
import pandas as pd




CMAP = streamline_cmap()


def parse_thresholds(text):
    values = []

    for x in text.split(","):
        x = x.strip()

        if x:
            values.append(float(x))

    if not values or any(not np.isfinite(value) or not 0 <= value <= 1 for value in values):
        raise ValueError('Presence thresholds must be finite fractions in [0,1]')
    if len({threshold_name(value) for value in values}) != len(values):
        raise ValueError('Presence thresholds collide in output names')
    return values


def threshold_name(x):
    value = x * 100

    if float(value).is_integer():
        return str(int(value))

    return f"{value:.15g}".replace(".", "p")


def load_subject(subject_dir: Path, vectors=None):
    """Load ordered nucleus vectors; standalone callers may use the 2.0 layout."""
    if vectors is None:
        vectors = sorted((subject_dir / "single_nucleus").glob("*_vector.tsv"))
    result = {}

    for path in vectors:

        nucleus = path.name.removesuffix("_vector.tsv")

        df = pd.read_csv(path, sep="\t")

        required = {"region_id", "region_name", "count"}

        if not required.issubset(df.columns):
            raise RuntimeError(
                f"{path}: expected columns {sorted(required)}"
            )

        df = df[
            ["region_id", "region_name", "count"]
        ].copy()

        df["region_id"] = pd.to_numeric(
            df["region_id"],
            errors="raise",
        ).astype(int)

        df["region_name"] = df[
            "region_name"
        ].astype(str)

        df["count"] = pd.to_numeric(
            df["count"],
            errors="raise",
        )
        if not np.isfinite(df['count'].to_numpy(dtype=float)).all() or (df['count'] < 0).any():
            raise ValueError(f'Invalid streamline counts in {path}; missing is not zero')
        if df['region_id'].duplicated().any():
            raise ValueError(f'Duplicate target labels in {path}')

        result[nucleus] = df

    if not result:
        raise RuntimeError(
            f"No nucleus vectors for {subject_dir}"
        )

    return result


def parse_excluded_labels(spec: str) -> set[int]:
    """
    Parse configurable atlas-label exclusions.

    Accepted examples:

        ""
        "209-224"
        "10,20,209-224"
        "1-5,17,100-110"

    Ranges are inclusive.

    Label 0 / background is handled separately and does not need to be
    supplied by the user.
    """

    excluded = set()

    if spec is None:
        return excluded

    if isinstance(spec, (list, tuple)):
        spec = ",".join(str(value) for value in spec)
    spec = str(spec).strip()

    if not spec:
        return excluded

    for token in spec.split(","):

        token = token.strip()

        if not token:
            continue

        if "-" in token:

            parts = token.split("-", 1)

            if len(parts) != 2:
                raise ValueError(
                    f"Invalid exclusion range: {token}"
                )

            start = int(parts[0].strip())
            end = int(parts[1].strip())

            if end < start:
                raise ValueError(
                    f"Invalid exclusion range: {token}"
                )

            excluded.update(
                range(start, end + 1)
            )

        else:

            excluded.add(
                int(token)
            )

    return excluded


def load_target_mapping(
    nuclei_dirs,
    exclude_spec,
):
    """
    Build the target-atlas universe from the complete atlas mapping.

    This is intentionally NOT reconstructed from non-zero nucleus
    vectors because such vectors omit target regions with zero
    streamlines.

    The first subject defines the reference mapping and every other
    subject is validated against it.

    Target selection:
        - background is always excluded;
        - user-defined IDs are excluded through
          --exclude-target-labels;
        - every other atlas label is retained, including labels with
          zero streamline count in the cohort.
    """

    mappings = []

    for mapping_path in nuclei_dirs:
        if mapping_path.is_dir():
            mapping_path = mapping_path / "atlas_label_mapping.tsv"

        if not mapping_path.exists():

            raise FileNotFoundError(
                f"Missing atlas mapping: {mapping_path}"
            )

        df = pd.read_csv(
            mapping_path,
            sep="\t",
        )

        required = {
            "region_id",
            "region_name",
        }

        if not required.issubset(
            df.columns
        ):

            raise RuntimeError(
                f"{mapping_path}: expected columns "
                f"{sorted(required)}"
            )

        df = df[
            [
                "region_id",
                "region_name",
            ]
        ].copy()

        df["region_id"] = pd.to_numeric(
            df["region_id"],
            errors="raise",
        ).astype(int)

        df["region_name"] = (
            df["region_name"]
            .astype(str)
            .str.strip()
        )

        df = (
            df
            .drop_duplicates(
                subset=["region_id"]
            )
            .sort_values(
                "region_id"
            )
            .reset_index(
                drop=True
            )
        )

        mappings.append(
            (
                mapping_path,
                df,
            )
        )

    reference_path, reference = mappings[0]

    ref_pairs = list(
        zip(
            reference["region_id"],
            reference["region_name"],
        )
    )

    for mapping_path, current in mappings[1:]:

        current_pairs = list(
            zip(
                current["region_id"],
                current["region_name"],
            )
        )

        if current_pairs != ref_pairs:

            raise RuntimeError(
                "Atlas mappings differ across subjects:\n"
                f"reference: {reference_path}\n"
                f"current:   {mapping_path}"
            )

    excluded_user = parse_excluded_labels(
        exclude_spec
    )

    target_names = {
        int(row.region_id):
            str(row.region_name)
        for row in reference.itertuples()
    }

    all_ids = [
        int(x)
        for x in reference[
            "region_id"
        ].tolist()
    ]

    background_ids = {
        int(row.region_id)
        for row in reference.itertuples()
        if (
            int(row.region_id) == 0
            or str(row.region_name)
                .strip()
                .lower()
                == "background"
        )
    }

    excluded_existing = (
        excluded_user
        & set(all_ids)
    )

    requested_missing = (
        excluded_user
        - set(all_ids)
    )

    target_ids = [
        rid
        for rid in all_ids
        if (
            rid not in background_ids
            and rid not in excluded_user
        )
    ]

    print()
    print(
        "============================================"
    )
    print(
        "TARGET ATLAS CONTRACT"
    )
    print(
        "============================================"
    )

    print(
        f"Mapping labels total       : {len(all_ids)}"
    )

    print(
        "Background labels excluded : "
        f"{sorted(background_ids)}"
    )

    print(
        "User exclusion specification: "
        f"{exclude_spec!r}"
    )

    print(
        "User labels excluded       : "
        f"{sorted(excluded_existing)}"
    )

    if requested_missing:

        print(
            "WARNING: requested exclusions absent "
            "from mapping: "
            f"{sorted(requested_missing)}"
        )

    print(
        f"Final target labels        : {len(target_ids)}"
    )

    print()
    print(
        "Excluded user target labels:"
    )

    for rid in sorted(
        excluded_existing
    ):

        print(
            f"  {rid}: "
            f"{target_names[rid]}"
        )

    print()
    print(
        "First final targets:"
    )

    for rid in target_ids[:10]:

        print(
            f"  {rid}: "
            f"{target_names[rid]}"
        )

    print()

    if not target_ids:

        raise RuntimeError(
            "No target atlas labels remain after exclusions."
        )

    return (
        target_ids,
        target_names,
        {
            "mapping_label_count":
                len(all_ids),

            "background_excluded":
                sorted(background_ids),

            "user_exclusion_spec":
                str(exclude_spec),

            "user_excluded_labels":
                sorted(excluded_existing),

            "requested_missing_labels":
                sorted(requested_missing),

            "target_count":
                len(target_ids),
        },
    )


def rank_nuclei(subjects, hemisphere, top_n):
    """Rank total counts, breaking ties by the anatomical nucleus name."""
    prefix = "Left-" if hemisphere == "left" else "Right-"
    names = sorted({n for subject in subjects for n in subject if n.startswith(prefix)})
    scores = []
    for name in names:
        if any(name not in subject for subject in subjects):
            raise ValueError(f'Missing nucleus vector {name}; absence is not an anatomical zero')
        counts = np.asarray([float(subject[name]["count"].sum()) for subject in subjects])
        scores.append(dict(nucleus=name, cohort_streamline_count=float(np.sum(counts)),
                           mean_streamlines_per_subject=float(np.mean(counts)),
                           median_streamlines_per_subject=float(np.median(counts)),
                           subjects_with_streamlines=int(np.count_nonzero(counts > 0)),
                           subject_count=len(subjects)))
    ranking = pd.DataFrame(scores).sort_values(["cohort_streamline_count", "nucleus"],
                    ascending=[False, True], kind="stable").reset_index(drop=True)
    ranking.insert(0, "rank", np.arange(1, len(ranking) + 1))
    ranking["selected"] = ranking["rank"] <= min(int(top_n), len(ranking))
    return ranking, ranking.loc[ranking["selected"], "nucleus"].tolist()


def build_subject_matrix(subject, nuclei, target_ids):
    """Accumulate each vector in canonical target order, including repeated contributions."""
    positions = {target: i for i, target in enumerate(target_ids)}
    targets = pd.Index(list(positions))
    columns = np.fromiter(positions.values(), dtype=np.intp)
    rows = {name: i for i, name in enumerate(nuclei)}
    matrix = np.zeros((len(nuclei), len(target_ids)), dtype=np.float64)
    for name in nuclei:
        if name not in subject:
            raise ValueError(f'Missing nucleus vector {name}; absence is not an anatomical zero')
        frame = subject[name]
        index = targets.get_indexer(frame["region_id"].to_numpy(dtype=np.int64))
        keep = index >= 0
        np.add.at(matrix[rows[name]], columns[index[keep]], frame["count"].to_numpy(dtype=np.float64)[keep])
    return matrix


def matrix_df(
    values,
    nuclei,
    target_ids,
    target_names,
):
    columns = [
        f"{rid}:{target_names[rid]}"
        for rid in target_ids
    ]

    df = pd.DataFrame(
        values,
        index=nuclei,
        columns=columns,
    )

    df.index.name = "nucleus"

    return df


def save_heatmap(df, output, title, log1p=False):
    values = np.log1p(df.values) if log1p else df.values
    save_labeled_heatmap(output, values, df.index,
        [str(x).split(":", 1)[-1] for x in df.columns], title,
        "log1p(mean streamline count)" if log1p else "Mean streamline count",
        figsize=(22, 7), cmap=CMAP, x_fontsize=7, y_fontsize=10)


def export_single_nucleus_topk(
    *,
    cohort_mean,
    selected_nuclei,
    target_ids,
    target_names,
    top_k,
    hemisphere,
    output_dir,
    matrix_workdir,
):
    matrices_dir = output_dir / "single_nucleus" / "matrices"
    figures_dir = output_dir / "single_nucleus" / "figures"

    matrices_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    k = min(int(top_k), len(target_ids))
    outputs = {}

    for row_index, nucleus in enumerate(selected_nuclei):
        row = np.asarray(
            cohort_mean[row_index, :],
            dtype=float,
        )

        order = np.argsort(
            -row,
            kind="stable",
        )
        top_idx = order[:k]

        nucleus_target_ids = [
            target_ids[i]
            for i in top_idx
        ]

        nucleus_values = row[top_idx].reshape(1, -1)

        df = matrix_df(
            nucleus_values,
            [nucleus],
            nucleus_target_ids,
            target_names,
        )

        safe_nucleus = nucleus.replace("/", "_")

        raw_file = (
            matrices_dir
            / f"{safe_nucleus}_top{k}.tsv"
        )
        log_file = (
            matrices_dir
            / f"{safe_nucleus}_top{k}_log1p.tsv"
        )
        raw_figure = (
            figures_dir
            / f"{safe_nucleus}_top{k}.png"
        )
        log_figure = (
            figures_dir
            / f"{safe_nucleus}_top{k}_log1p.png"
        )

        df.to_csv(
            raw_file,
            sep="\t",
        )

        np.log1p(df).to_csv(
            log_file,
            sep="\t",
        )

        save_heatmap(df, raw_figure,
                     f"Cohort {hemisphere.title()} {nucleus} × Top {k} cortical targets",
                     False)
        save_heatmap(df, log_figure,
                     f"Cohort {hemisphere.title()} {nucleus} × Top {k} cortical targets log1p",
                     True)

        outputs[nucleus] = {
            "top_k": k,
            "matrix": str(
                raw_file.relative_to(output_dir)
            ),
            "matrix_log1p": str(
                log_file.relative_to(output_dir)
            ),
            "figure": str(
                raw_figure.relative_to(output_dir)
            ),
            "figure_log1p": str(
                log_figure.relative_to(output_dir)
            ),
            "target_ids": nucleus_target_ids,
        }

    return outputs


def read_cohort_matrix(path):
    matrix = np.load(path, allow_pickle=False)
    return matrix[..., 0] if matrix.ndim == 3 and matrix.shape[-1] == 1 else matrix


def process_hemisphere(
    *,
    hemisphere,
    subjects,
    target_ids,
    target_names,
    top_n,
    top_k,
    single_nucleus_top_k,
    thresholds,
    positive_threshold,
    output_dir,
    phase,
    matrix_workdir=None,
):

    ranking_dir = (
        output_dir
        / "nucleus_ranking"
    )

    ranking_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ranking_file = (
        ranking_dir
        / f"{hemisphere}_nuclei_ranking.tsv"
    )

    if phase == "prepare":
        ranking, selected_nuclei = rank_nuclei(subjects, hemisphere, top_n)
        ranking.to_csv(ranking_file, sep="\t", index=False)
        hemisphere_dir = matrix_workdir / hemisphere
        hemisphere_dir.mkdir(parents=True, exist_ok=True)
        # A C-contiguous disk-backed stack preserves NumPy's reduction order
        # without retaining N observation matrices in RAM.
        stacks = np.lib.format.open_memmap(
            hemisphere_dir / "observations.npy", mode="w+", dtype=np.float64,
            shape=(len(subjects), len(selected_nuclei), len(target_ids)),
        )
        for index, subject in enumerate(subjects):
            values = build_subject_matrix(subject, selected_nuclei, target_ids)
            stacks[index] = values
            np.save(hemisphere_dir / f"subject_{index:05d}.npy", values)
        np.save(hemisphere_dir / "target_scores.npy", stacks.sum(axis=(0, 1)))
        # Standard scilpy 4-D mean can batch exact integer streamline counts.
        # Fractional/excessive inputs retain the historical sequential CLI path:
        # this avoids changing floating-point ties for non-count matrices.
        if len(subjects) >= 3 and all(np.equal(values := stacks[i], np.floor(values)).all() and
               np.max(values, initial=0) * len(subjects) < 2 ** 53
               for i in range(len(subjects))):
            np.save(hemisphere_dir / "batch.npy", stacks.transpose(1, 2, 0)[:, :, None, :])
        stacks.flush()
        del stacks
        (hemisphere_dir / "observations.npy").unlink()
        return None

    hemisphere_dir = matrix_workdir / hemisphere
    ranking = pd.read_csv(ranking_file, sep="\t")
    selected_nuclei = ranking.loc[ranking["selected"].eq(True), "nucleus"].tolist()
    if not (hemisphere_dir / "target_scores.npy").is_file():
        raise ValueError(f"Missing prepared target scores for {hemisphere}")
    cohort_mean, presence = [read_cohort_matrix(hemisphere_dir / name) for name in ("mean.npy", "presence.npy")]
    matrix_shape = (len(selected_nuclei), len(target_ids))
    if cohort_mean.shape != matrix_shape or presence.shape != matrix_shape:
        raise ValueError(f"Invalid scilpy matrix shape for {hemisphere}")

    single_nucleus_outputs = export_single_nucleus_topk(
        cohort_mean=cohort_mean,
        selected_nuclei=selected_nuclei,
        target_ids=target_ids,
        target_names=target_names,
        top_k=single_nucleus_top_k,
        hemisphere=hemisphere,
        output_dir=output_dir,
        matrix_workdir=matrix_workdir,
    )

    target_scores = np.load(hemisphere_dir / "target_scores.npy", allow_pickle=False)

    k = min(
        int(top_k),
        len(target_ids),
    )

    order = np.argsort(
        -target_scores,
        kind="stable",
    )

    top_idx = order[:k]

    top_target_ids = [
        target_ids[i]
        for i in top_idx
    ]

    top_mean = cohort_mean[
        :,
        top_idx,
    ]

    matrices_dir = (
        output_dir
        / "matrices"
    )

    figures_dir = (
        output_dir
        / "figures"
    )

    connectogram_dir = (
        output_dir
        / "connectogram_inputs"
    )

    filtered_dir = (
        connectogram_dir
        / "filtered_log_matrices"
    )

    for directory in (
        matrices_dir,
        figures_dir,
        connectogram_dir,
        filtered_dir,
    ):
        directory.mkdir(
            parents=True,
            exist_ok=True,
        )

    n_actual = len(
        selected_nuclei
    )

    top_df = matrix_df(
        top_mean,
        selected_nuclei,
        top_target_ids,
        target_names,
    )

    top_file = (
        matrices_dir
        / (
            f"cohort_{hemisphere}_top{n_actual}x{k}.tsv"
        )
    )

    top_log_file = (
        matrices_dir
        / (
            f"cohort_{hemisphere}_top{n_actual}x{k}_log1p.tsv"
        )
    )

    top_df.to_csv(
        top_file,
        sep="\t",
    )

    np.log1p(
        top_df
    ).to_csv(
        top_log_file,
        sep="\t",
    )

    save_heatmap(top_df,
                 figures_dir / f"cohort_{hemisphere}_top{n_actual}x{k}.png",
                 f"Cohort {hemisphere.title()} Top {n_actual} nuclei × Top {k} targets",
                 False)
    save_heatmap(top_df,
                 figures_dir / f"cohort_{hemisphere}_top{n_actual}x{k}_log1p.png",
                 f"Cohort {hemisphere.title()} Top {n_actual} nuclei × Top {k} targets log1p",
                 True)

    complete_df = matrix_df(
        cohort_mean,
        selected_nuclei,
        target_ids,
        target_names,
    )

    presence_df = matrix_df(
        presence,
        selected_nuclei,
        target_ids,
        target_names,
    )

    complete_file = (
        connectogram_dir
        / (
            f"cohort_{hemisphere}_"
            f"top{n_actual}_nuclei_x_all_targets.tsv"
        )
    )

    presence_file = (
        connectogram_dir
        / (
            f"cohort_{hemisphere}_"
            f"top{n_actual}_nuclei_presence.tsv"
        )
    )

    complete_df.to_csv(
        complete_file,
        sep="\t",
    )

    presence_df.to_csv(
        presence_file,
        sep="\t",
    )

    threshold_outputs = {}

    for threshold_index, threshold in enumerate(thresholds):

        label = threshold_name(
            threshold
        )

        filtered = read_cohort_matrix(matrix_workdir / hemisphere / f"filtered_{threshold_index}.npy")
        if filtered.shape != cohort_mean.shape:
            raise ValueError(f"Invalid scilpy filtered matrix for {hemisphere}")

        filtered_log = np.log1p(
            filtered
        )

        filtered_df = matrix_df(
            filtered,
            selected_nuclei,
            target_ids,
            target_names,
        )

        filtered_log_df = matrix_df(
            filtered_log,
            selected_nuclei,
            target_ids,
            target_names,
        )

        mean_path = (
            filtered_dir
            / (
                f"cohort_{hemisphere}_"
                f"top{n_actual}_presence{label}.tsv"
            )
        )

        log_path = (
            filtered_dir
            / (
                f"cohort_{hemisphere}_"
                f"top{n_actual}_presence{label}_log1p.tsv"
            )
        )

        filtered_df.to_csv(
            mean_path,
            sep="\t",
        )

        filtered_log_df.to_csv(
            log_path,
            sep="\t",
        )

        threshold_outputs[label] = {
            "matrix": str(
                mean_path.relative_to(
                    output_dir
                )
            ),
            "matrix_log1p": str(
                log_path.relative_to(
                    output_dir
                )
            ),
        }

    return {
        "selected_nuclei": selected_nuclei,
        "ranking": str(
            ranking_file.relative_to(
                output_dir
            )
        ),
        "top_matrix": str(
            top_file.relative_to(
                output_dir
            )
        ),
        "all_targets_matrix": str(
            complete_file.relative_to(
                output_dir
            )
        ),
        "presence_matrix": str(
            presence_file.relative_to(
                output_dir
            )
        ),
        "thresholds": threshold_outputs,
        "single_nucleus": single_nucleus_outputs,
        "n_targets": len(
            target_ids
        ),
    }


def cohort_matrix(args):
    if args.top_n_nuclei <= 0:
        raise ValueError(
            "--top-n-nuclei must be > 0"
        )
    if args.top_k <= 0:
        raise ValueError(
            "--top-k must be > 0"
        )
    if args.single_nucleus_top_k <= 0:
        raise ValueError(
            "--single-nucleus-top-k must be > 0"
        )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )
    thresholds = parse_thresholds(
        args.presence_thresholds
    )
    matrix_workdir = args.matrix_workdir.resolve()
    settings = {
        'top_n_nuclei': args.top_n_nuclei,
        'top_k': args.top_k,
        'single_nucleus_top_k': args.single_nucleus_top_k,
        'exclude_target_labels': args.exclude_target_labels,
        'presence_thresholds': thresholds,
        'positive_threshold': args.positive_threshold,
    }
    contract_path = matrix_workdir / 'prepared_contract.json'
    if args.phase == 'prepare':
        descriptor = getattr(args, "nuclei_manifest", None)
        if descriptor:
            with Path(descriptor).open() as source:
                records = [json.loads(line) for line in source if line.strip()]
            roots = list(args.nuclei_dirs or [])
            if roots and len(roots) != len(records):
                raise ValueError("Nucleus manifest and staged observation count differ")
            inputs = []
            for i, row in enumerate(records):
                directory = Path(roots[i] if roots else row["root"]).resolve(strict=True)
                meta = row["meta"]
                if roots:
                    receipt = directory / row.get("metadata", "thalamic_nuclei_connectomes.json")
                    staged = read_json(receipt)["meta"]
                    if (staged["subject"], staged.get("session") or "") != (meta["subject"], meta.get("session") or ""):
                        raise ValueError(f"Staged nucleus connectomes do not match the declared observation at index {i}")
                inputs.append((directory, meta, [directory / f for f in row["vectors"]], directory / row["mapping"]))
        elif args.nuclei_dirs:
            inputs = []
            for directory in args.nuclei_dirs:
                directory = directory.resolve(strict=True)
                metadata = read_json(directory / 'thalamic_nuclei_connectomes.json')['meta']
                inputs.append((directory, metadata, None, directory / 'atlas_label_mapping.tsv'))
        else:
            raise ValueError("Prepare requires --nuclei-manifest or --nuclei-dirs")
        inputs.sort(key=lambda row:row[0])
        observations = [dict(subject=m['subject'], session=m.get('session',''), input=str(d)) for d,m,_,_ in inputs]
        identities = [(o['subject'],o['session']) for o in observations]
        if len(set(identities)) != len(inputs) or len({row[0] for row in inputs}) != len(inputs):
            raise ValueError('Duplicate subject/session nuclei connectomes')
        subjects = [load_subject(d, vectors) for d, _, vectors, _ in inputs]
        target_ids, target_names, target_contract = load_target_mapping(
            [row[3] for row in inputs], exclude_spec=args.exclude_target_labels)
        matrix_workdir.mkdir(parents=True, exist_ok=True)
        contract_path.write_text(json.dumps({
            'observations': observations,
            'target_ids': target_ids,
            'target_names': target_names,
            'target_contract': target_contract,
            'settings': settings,
        }, indent=2) + '\n')
    else:
        if args.nuclei_dirs:
            raise ValueError('Finalize consumes prepared matrices; omit --nuclei-dirs')
        prepared = read_json(contract_path)
        if prepared['settings'] != settings:
            raise ValueError('Connectivity settings differ from the prepared matrices')
        observations = prepared['observations']
        subjects = None
        target_ids = prepared['target_ids']
        target_names = {int(key): value for key, value in prepared['target_names'].items()}
        target_contract = prepared['target_contract']
    left, right = [
        process_hemisphere(hemisphere=side, subjects=subjects, target_ids=target_ids,
                           target_names=target_names, top_n=args.top_n_nuclei, top_k=args.top_k,
                           single_nucleus_top_k=args.single_nucleus_top_k, thresholds=thresholds,
                           positive_threshold=args.positive_threshold, output_dir=output_dir,
                           phase=args.phase, matrix_workdir=matrix_workdir)
        for side in ("left", "right")
    ]
    if args.phase == "prepare":
        return
    selected = {
        "criterion": (
            "sum of streamline counts across all cortical "
            "targets and all cohort subjects"
        ),
        "top_n_requested": args.top_n_nuclei,
        "left": left["selected_nuclei"],
        "right": right["selected_nuclei"],
    }
    (
        output_dir
        / "selected_nuclei.json"
    ).write_text(
        json.dumps(
            selected,
            indent=2,
        )
        + "\n"
    )
    report = {
        "observation_unit": "subject/session",
        "observations": observations,
        "n_observations": len(observations),
        "subject_count": len(observations),
        "target_count": len(
            target_ids
        ),
        "target_contract": target_contract,
        "top_n_nuclei": args.top_n_nuclei,
        "top_k_targets": args.top_k,
        "single_nucleus_top_k": args.single_nucleus_top_k,
        "presence_thresholds": thresholds,
        "positive_threshold": args.positive_threshold,
        "selection_criterion": (
            "cohort total streamline count per nucleus"
        ),
        "left": left,
        "right": right,
    }
    (
        output_dir
        / "cohort_connectivity_summary.json"
    ).write_text(
        json.dumps(
            report,
            indent=2,
        )
        + "\n"
    )
    print()
    print("============================================")
    print("GENERIC COHORT CONNECTIVITY")
    print("============================================")
    print(f"Subjects       : {len(observations)}")
    print(f"Targets        : {len(target_ids)}")
    print(f"Top N nuclei   : {args.top_n_nuclei}")
    print(f"Top K targets  : {args.top_k}")
    print(f"Single nucleus Top K: {args.single_nucleus_top_k}")
    print()
    print("LEFT selected nuclei:")
    for nucleus in left["selected_nuclei"]:
        print(" ", nucleus)
    print()
    print("RIGHT selected nuclei:")
    for nucleus in right["selected_nuclei"]:
        print(" ", nucleus)
