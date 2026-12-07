"""Protocol diversity across the Perturbation Evaluation Atlas.

Pure data functions: read the Atlas exports, assign each protocol-context pair to
a prediction task, and summarize how often papers evaluating the same task share
an evaluation protocol.

A *protocol* is one Atlas matrix column. Its identity is the ``__``-separated
tuple of evaluation choices listed in :data:`analyses.vocabulary.ATLAS_AXES`
plus an optional cross-perturbation suffix, which is treated as part of the
metric.
"""

from __future__ import annotations

import csv
import hashlib
import io
import itertools
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from analyses.vocabulary import ATLAS_AXES as AXES
from analyses.vocabulary import TARGET_CONTEXT_LABELS

ATLAS_FILES = (
    "data/papers.csv",
    "data/protocols.csv",
    "data/protocol_contexts.csv",
    "data/manifest.json",
    "public/data/datasets.json",
)
ELIGIBILITY_CONFIG = Path(__file__).resolve().parents[2] / "configs/evaluation/atlas-protocol-eligibility.json"


def pinned_atlas_revision(config: Path = ELIGIBILITY_CONFIG) -> str:
    """Atlas revision pinned for the ranking-sensitivity analysis, so both analyses read the same Atlas."""

    return json.loads(config.read_text())["atlas"]["revision"]


@dataclass(frozen=True)
class AtlasInputs:
    papers: list[dict[str, str]]
    protocols: list[dict[str, str]]
    contexts: list[dict[str, str]]
    manifest: dict
    dataset_names: dict[str, str]
    sha256: dict[str, str]
    revision: str


def read_atlas(atlas_repo: Path, revision: str | None) -> AtlasInputs:
    """Read Atlas exports at a git ``revision``, or from the working tree when ``None``."""

    payloads: dict[str, bytes] = {}
    for path in ATLAS_FILES:
        if revision is None:
            payloads[path] = (atlas_repo / path).read_bytes()
        else:
            payloads[path] = subprocess.run(
                ["git", "show", f"{revision}:{path}"], cwd=atlas_repo, check=True, capture_output=True
            ).stdout
    rows = {p: list(csv.DictReader(io.StringIO(b.decode("utf-8")))) for p, b in payloads.items() if p.endswith(".csv")}
    return AtlasInputs(
        papers=rows["data/papers.csv"],
        protocols=rows["data/protocols.csv"],
        contexts=rows["data/protocol_contexts.csv"],
        manifest=json.loads(payloads["data/manifest.json"]),
        dataset_names={d["id"]: d["short_name"] for d in json.loads(payloads["public/data/datasets.json"])},
        sha256={p: hashlib.sha256(b).hexdigest() for p, b in payloads.items()},
        revision=revision or "working-tree",
    )


def intervention_label(compositions_json: str) -> str | None:
    """Collapse a context's Intervention Compositions to one modality and order.

    Contexts pooling singletons and combinations of one kind are assigned to the
    combination task. Contexts mixing intervention kinds return ``None``.
    """

    compositions = json.loads(compositions_json)
    kinds = {kind for composition in compositions for kind in composition}
    if len(kinds) != 1:
        return None
    (kind,) = kinds
    order = "combination" if max(sum(c.values()) for c in compositions) > 1 else "single"
    return f"{kind.capitalize()} {order}"


def task_label(context: Mapping[str, str]) -> str | None:
    """Prediction task of one protocol-context row, or ``None`` when excluded.

    Excluded: no target-context data, dose or time generalization, and contexts
    mixing intervention kinds. These strata are too sparse to summarize.
    """

    tcd = TARGET_CONTEXT_LABELS.get(context["target_context_data"])
    if tcd is None or context["dose_generalization"] or context["time_generalization"]:
        return None
    intervention = intervention_label(context["intervention_compositions"])
    if intervention is None:
        return None
    return f"{intervention}, {tcd}"


def has_target_gene(group: str | None) -> bool:
    """Whether ``group`` perturbs target genes (false for chemical or biological tasks)."""

    if group is None:
        return True
    return not group.startswith(("Chemical ", "Biological "))


RAW_MATRIX_SLOTS = 7
"""Minimum number of ``__``-separated base slots in an Atlas ``matrix_column`` (7 for ``pseudobulk``,
``cell_composition``, and ``gene_var``; 8 when a disambiguating sub-object slot follows ``population`` for
``differential_expression``, ``single_cell``, or ``gene_other_stat``)."""
SUBOBJECT_POPULATIONS = frozenset({"differential_expression", "single_cell", "gene_other_stat"})
SUBOBJECT_SLUGS = frozenset(
    {
        "de-score",
        "de-ranking",
        "deg-set",
        "deg-direction",
        "marginal",
        "joint",
        "skewness",
        "excess_kurtosis",
        "zero_count",
    }
)
TARGET_NOT_APPLICABLE = "target-not_applicable"


@dataclass(frozen=True)
class ParsedMatrixColumn:
    """Structured slots of a 7- or 8-slot v4 Atlas ``matrix_column`` string."""

    population: str
    subobject: str
    space: str
    centering: str
    feature: str
    target: str
    weighting: str
    metric: str

    def with_target(self, target: str) -> str:
        head = [self.population, self.subobject] if self.subobject else [self.population]
        return "__".join([*head, self.space, self.centering, self.feature, target, self.weighting, self.metric])


def parse_matrix_column(column: str) -> ParsedMatrixColumn | None:
    """Parse both 7-slot and 8-slot (sub-object-disambiguated) Atlas ``matrix_column`` strings."""

    parts = column.split("__")
    has_subobject = (
        len(parts) >= RAW_MATRIX_SLOTS + 1
        and parts[0] in SUBOBJECT_POPULATIONS
        and parts[1] in SUBOBJECT_SLUGS
    )
    offset = 1 if has_subobject else 0
    if len(parts) < RAW_MATRIX_SLOTS + offset:
        return None
    return ParsedMatrixColumn(
        population=parts[0],
        subobject=parts[1] if has_subobject else "",
        space=parts[1 + offset],
        centering=parts[2 + offset],
        feature=parts[3 + offset],
        target=parts[4 + offset],
        weighting=parts[5 + offset],
        metric="__".join(parts[6 + offset :]),
    )


def normalize_column_for_group(column: str, group: str | None = None) -> str:
    """Collapse ``target_gene_policy`` to ``target-not_applicable`` on non-genetic tasks."""

    if has_target_gene(group):
        return column
    parsed = parse_matrix_column(column)
    if parsed is None:
        return column
    return parsed.with_target(TARGET_NOT_APPLICABLE)


def _normalized_papers(group: str, papers: Mapping[str, Iterable[str]]) -> dict[str, set[str]]:
    return {work: {normalize_column_for_group(col, group) for col in cols} for work, cols in papers.items()}


def choice_parts(column: str, group: str | None = None) -> tuple[str, ...]:
    """Project a 7- or 8-slot Atlas ``matrix_column`` onto the 6 taxonomy choices in :data:`AXES`.

    When present, the disambiguating sub-object slot (``de-score``/``de-ranking``/``deg-set``/``deg-direction``
    on ``differential_expression``, ``marginal``/``joint`` on ``single_cell``, or ``skewness``/``excess_kurtosis``/
    ``zero_count`` on ``gene_other_stat``) stays attached to ``representation`` so that left-to-right cumulative
    prefixes in :func:`consensus_decay` refine monotonically to :func:`normalize_column_for_group` and ``metric``
    remains a pure mathematical comparison operator plus cross-perturbation/axis qualifiers.

    Base feature panel and target-gene handling together form ``feature_selection`` on genetic tasks;
    non-genetic tasks have no perturbed target gene, so ``feature_selection`` uses the base panel alone there.
    """

    parsed = parse_matrix_column(column)
    if parsed is None:
        return tuple(column.split("__"))
    representation = f"{parsed.population}__{parsed.subobject}" if parsed.subobject else parsed.population
    feature = f"{parsed.feature}__{parsed.target}" if has_target_gene(group) else parsed.feature
    return (representation, parsed.space, parsed.centering, feature, parsed.weighting, parsed.metric)


def protocol_prefix(column: str, level: int, group: str | None = None) -> str:
    """Protocol identity using the first ``level`` axes; the last level is the full column."""

    if level >= len(AXES):
        return normalize_column_for_group(column, group)
    return "__".join(choice_parts(column, group)[:level])


def papers_by_task(atlas: AtlasInputs, by_dataset: bool = False) -> dict[str, dict[str, set[str]]]:
    """Map task (optionally ``task | dataset``) to work_id -> set of protocol columns."""

    column = {row["protocol_id"]: row["matrix_column"] for row in atlas.protocols}
    groups: dict[str, dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
    for context in atlas.contexts:
        task = task_label(context)
        if task is None:
            continue
        key = f"{task} | {context['dataset']}" if by_dataset else task
        groups[key][context["work_id"]].add(normalize_column_for_group(column[context["protocol_id"]], task))
    return {k: dict(v) for k, v in groups.items()}


def all_papers(atlas: AtlasInputs) -> dict[str, set[str]]:
    papers: dict[str, set[str]] = defaultdict(set)
    for row in atlas.protocols:
        papers[row["work_id"]].add(row["matrix_column"])
    return dict(papers)


def corpus_summary(atlas: AtlasInputs) -> pd.DataFrame:
    """Size of the annotated corpus: works with protocol records by publication role, records and protocols."""

    per_work = Counter(row["work_id"] for row in atlas.protocols)
    works = set(per_work)
    roles = defaultdict(int)
    for paper in atlas.papers:
        if paper["work_id"] in works:
            roles[paper["publication_role"]] += 1
    records = [
        ("works", len(works)),
        *((f"works_{role}", count) for role, count in sorted(roles.items())),
        ("protocol_records", len(atlas.protocols)),
        ("protocol_context_records", len(atlas.contexts)),
        ("distinct_protocols", len({row["matrix_column"] for row in atlas.protocols})),
        ("min_protocols_per_work", min(per_work.values(), default=0)),
        ("max_protocols_per_work", max(per_work.values(), default=0)),
    ]
    return pd.DataFrame(records, columns=["quantity", "value"])


def pair_sharing(papers: Mapping[str, Iterable[str]]) -> float:
    """Fraction of unordered paper pairs sharing at least one protocol (NaN for fewer than two papers)."""

    sets = [set(s) for s in papers.values() if s]
    pairs = list(itertools.combinations(sets, 2))
    return sum(bool(a & b) for a, b in pairs) / len(pairs) if pairs else float("nan")


def pair_sharing_within(
    groups: Mapping[str, Mapping[str, set[str]]], attribute: Mapping[str, str], name: str
) -> pd.DataFrame:
    """Pair sharing among papers of a task that share a work attribute (e.g. publication year or role)."""

    records = []
    for group, papers in groups.items():
        normalized = _normalized_papers(group, papers)
        values: dict[str, dict[str, set[str]]] = defaultdict(dict)
        for work, cols in normalized.items():
            values[attribute.get(work, "")][work] = cols
        for value, subset in sorted(values.items()):
            records.append({"group": group, name: value, "papers": len(subset), "pair_sharing": pair_sharing(subset)})
    return pd.DataFrame.from_records(records)


def consensus_decay(groups: Mapping[str, Mapping[str, set[str]]]) -> pd.DataFrame:
    """Pair sharing and distinct-protocol counts as taxonomy axes are added."""

    records = []
    for group, papers in groups.items():
        for level in range(1, len(AXES) + 1):
            coarse = {p: {protocol_prefix(c, level, group) for c in cols} for p, cols in papers.items()}
            records.append(
                {
                    "group": group,
                    "level": level,
                    "axis": AXES[level - 1],
                    "papers": len(coarse),
                    "distinct_protocols": len(set().union(*coarse.values())),
                    "pair_sharing": pair_sharing(coarse),
                }
            )
    return pd.DataFrame.from_records(records)


def axis_value(column: str, axis: int, group: str | None = None) -> str:
    """Value of one taxonomy axis; the metric axis keeps the cross-perturbation suffix."""

    return choice_parts(column, group)[axis]


def single_axis_agreement(groups: Mapping[str, Mapping[str, set[str]]]) -> pd.DataFrame:
    """Pair sharing when protocols are compared on one taxonomy axis at a time.

    Unlike :func:`consensus_decay`, this does not depend on the order in which axes are added.
    """

    records = []
    for group, papers in groups.items():
        for i, axis in enumerate(AXES):
            values = {p: {axis_value(c, i, group) for c in cols} for p, cols in papers.items()}
            records.append(
                {
                    "group": group,
                    "axis": axis,
                    "distinct_values": len(set().union(*values.values())),
                    "pair_sharing": pair_sharing(values),
                }
            )
    return pd.DataFrame.from_records(records)


def protocol_usage(papers: Mapping[str, set[str]]) -> pd.DataFrame:
    """Number of papers using each protocol, most used first."""

    counts: dict[str, int] = defaultdict(int)
    for cols in papers.values():
        for c in cols:
            counts[c] += 1
    frame = pd.DataFrame(sorted(counts.items(), key=lambda kv: (-kv[1], kv[0])), columns=["protocol", "papers"])
    frame["rank"] = range(1, len(frame) + 1)
    return frame


def rank_frequency(groups: Mapping[str, Mapping[str, set[str]]]) -> pd.DataFrame:
    """Each protocol's rank within its group and the fraction of the group's papers using it."""

    frames = []
    for group, papers in groups.items():
        normalized = _normalized_papers(group, papers)
        usage = protocol_usage(normalized)
        frames.append(usage.assign(group=group, paper_fraction=usage["papers"] / len(normalized)))
    return pd.concat(frames, ignore_index=True)[["group", "rank", "protocol", "papers", "paper_fraction"]]


def task_summary(groups: Mapping[str, Mapping[str, set[str]]]) -> pd.DataFrame:
    records = []
    for group, papers in groups.items():
        normalized = _normalized_papers(group, papers)
        usage = protocol_usage(normalized)
        records.append(
            {
                "group": group,
                "papers": len(normalized),
                "protocols": len(usage),
                "single_paper_protocol_fraction": (usage["papers"] == 1).mean(),
                "most_common_protocol_paper_fraction": usage["papers"].iloc[0] / len(normalized),
                "pair_sharing": pair_sharing(normalized),
            }
        )
    return pd.DataFrame.from_records(records).sort_values("papers", ascending=False, ignore_index=True)


def _pop_summarization_choice(protocol: Mapping[str, str]) -> str:
    """Population summarization mode across all reported protocols (Fig. 1 section 2.4)."""
    pop = protocol["population"]
    if pop == "gene_other_stat":
        parsed = parse_matrix_column(protocol.get("matrix_column", ""))
        if parsed is not None and parsed.subobject:
            return f"gene_other_stat:{parsed.subobject}"
        obs = json.loads(protocol["observed_representation"]) if protocol.get("observed_representation") else {}
        for step in reversed(obs.get("steps") or []):
            if step.get("operation") == "compute_gene_other_stat" and step.get("statistic"):
                return f"gene_other_stat:{step['statistic']}"
        return "gene_other_stat"
    if pop not in ("differential_expression", "DE"):
        if pop == "PBULK":
            return "pseudobulk"
        if pop == "SC":
            return "single_cell"
        return pop
    obs = json.loads(protocol["observed_representation"]) if protocol.get("observed_representation") else {}
    inp = (obs.get("input_state") or {}).get("population", "differential_expression")
    if inp in ("pseudobulk", "PBULK"):
        return "pseudobulk"
    if inp in ("single_cell", "SC"):
        return "single_cell"
    return "other_de"


def _effect_isolation_choice(protocol: Mapping[str, str]) -> str:
    """Perturbation effect isolation (contrast operator + reference, Fig. 1 section 2.5)."""
    pop = protocol["population"]
    ref = protocol["reference_population"]
    cent = protocol["centering"]
    return f"differential_expression:{ref}" if pop in ("differential_expression", "DE") else f"{cent}:{ref}"


def _taxonomy_metric_choice(column: str) -> str:
    """Stage-3 metric choice for Fig. 2C (retaining marginal/joint and DE-object family from Fig. 1 sections 3.2–3.5)."""
    parsed = parse_matrix_column(column)
    if parsed is None:
        return column
    if parsed.population in ("differential_expression", "single_cell") and parsed.subobject:
        return f"{parsed.subobject}__{parsed.metric}"
    return parsed.metric


def taxonomy_choice_agreement(atlas: AtlasInputs, groups: Mapping[str, Mapping[str, set[str]]]) -> pd.DataFrame:
    """Single-choice and full-protocol pair sharing aligned with Figure 1 sections 2.2–2.5 and 3."""
    proto_by_id = {row["protocol_id"]: row for row in atlas.protocols}
    task_work_protos: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(lambda: defaultdict(list))
    for ctx in atlas.contexts:
        t = task_label(ctx)
        if t is not None and t in groups and ctx["protocol_id"] in proto_by_id:
            task_work_protos[t][ctx["work_id"]].append(proto_by_id[ctx["protocol_id"]])

    records = []
    for group, papers in groups.items():
        is_gen = has_target_gene(group)
        parsed_by_work = {
            w: [p for c in cols if (p := parse_matrix_column(c)) is not None]
            for w, cols in papers.items()
        }
        fsw = {
            w: {
                (f"{p.feature}__{p.target}__{p.weighting}" if is_gen else f"{p.feature}__{p.weighting}")
                for p in plist
            }
            for w, plist in parsed_by_work.items()
        }
        emb = {w: {p.space for p in plist} for w, plist in parsed_by_work.items()}
        pop = {}
        for w, plist in task_work_protos[group].items():
            vals = {_pop_summarization_choice(pr) for pr in plist if _pop_summarization_choice(pr) != "other_de"}
            if vals:
                pop[w] = vals
        eff = {w: {_effect_isolation_choice(pr) for pr in plist} for w, plist in task_work_protos[group].items()}
        met = {w: {_taxonomy_metric_choice(c) for c in cols} for w, cols in papers.items()}

        for axis, mapped in [
            ("fsw", fsw),
            ("emb", emb),
            ("pop", pop),
            ("eff", eff),
            ("met", met),
            ("full", _normalized_papers(group, papers)),
        ]:
            records.append(
                {
                    "group": group,
                    "axis": axis,
                    "distinct_values": len(set().union(*mapped.values())) if mapped else 0,
                    "pair_sharing": pair_sharing(mapped),
                }
            )
    return pd.DataFrame.from_records(records)


def marginal_choice_prevalence(atlas: AtlasInputs) -> pd.DataFrame:
    """Marginal prevalence of each evaluation choice across all reported protocols (Fig. 2D)."""
    from collections import Counter

    active_works = {ctx["work_id"] for ctx in atlas.contexts}
    protos = [row for row in atlas.protocols if row["work_id"] in active_works]
    parsed_cols = [p for row in protos if (p := parse_matrix_column(row["matrix_column"])) is not None]
    total = len(protos)

    def _op(p: Mapping[str, str]) -> str:
        if p["population"] in ("differential_expression", "DE"):
            return "DE"
        if p["centering"] in ("control-centered", "pert-centered"):
            return "CENT"
        if p["centering"] == "uncentered" and p["reference_population"] == "none":
            return "NONE"
        return "OTHER"

    def _ref(p: Mapping[str, str]) -> str:
        r = p["reference_population"]
        if r == "none":
            return "NONE"
        if r == "control":
            return "CTRL"
        if r == "training_perturbations":
            return "TRAIN"
        return "OTHER"

    specs: list[tuple[str, Counter[str], list[tuple[str, set[str]]], str]] = [
        (
            "fsw",
            Counter(p.feature.split("-")[0].lower() for p in parsed_cols),
            [("DEGs", {"deg"}), ("All genes", {"all"}), ("HVGs", {"hvg"})],
            "Other",
        ),
        (
            "emb",
            Counter(p.space.lower() for p in parsed_cols),
            [("Gene expression", {"gene_expression", "gex"}), ("PCA", {"pca"})],
            "Other",
        ),
        (
            "pop",
            Counter(_pop_summarization_choice(p) for p in protos),
            [("Pseudobulk", {"pseudobulk"}), ("Single-cell", {"single_cell"})],
            "Other",
        ),
        (
            "eff_op",
            Counter(_op(p) for p in protos),
            [("None", {"NONE"}), ("Centering", {"CENT"}), ("DE test", {"DE"})],
            "Other",
        ),
        (
            "eff_ref",
            Counter(_ref(p) for p in protos),
            [("None", {"NONE"}), ("Control", {"CTRL"}), ("Training perturbations", {"TRAIN"})],
            "Other",
        ),
        (
            "met",
            Counter(p.metric for p in parsed_cols),
            [
                ("Pearson", {"pearson"}),
                ("MSE", {"mse", "MSE", "squared-error"}),
                ("R\u00b2", {"r2"}),
                ("Top-k overlap", {"topk-overlap"}),
                ("MAE", {"mae", "MAE"}),
            ],
            "Other",
        ),
    ]
    records = []
    for bar, counter, top_map, other_lbl in specs:
        used = 0
        for order, (label, keys) in enumerate(top_map):
            cnt = sum(counter[k] for k in keys)
            used += cnt
            records.append(
                {
                    "bar": bar,
                    "order": order,
                    "segment": label,
                    "count": cnt,
                    "total": total,
                    "fraction": cnt / total if total else 0.0,
                }
            )
        rem = total - used
        if rem > 0:
            records.append(
                {
                    "bar": bar,
                    "order": len(top_map),
                    "segment": other_lbl,
                    "count": rem,
                    "total": total,
                    "fraction": rem / total if total else 0.0,
                }
            )
    return pd.DataFrame.from_records(records)
