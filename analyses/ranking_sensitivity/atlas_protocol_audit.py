"""Build the frozen Atlas-derived protocol eligibility audit.

The audit intentionally separates three questions:

1. Is an operational protocol family reported by at least two independent works?
2. Is that family inside the deliberately limited ranking-sensitivity scope?
3. Which scPertEval extension, if any, is required to execute it?

Differential-expression callers are audited separately. Their literature frequency
does not silently expand the executable protocol universe.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import subprocess
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .cross_perturbation import decompose

CONFIG_PATH = Path("configs/evaluation/atlas-protocol-eligibility.json")
RETRIEVAL_GROUPS = frozenset({"identity_matching", "perturbation_discrimination"})
CLASSIFIER_METRICS = frozenset(
    {
        "auroc",
        "auprc",
        "f1",
        "macro-f1",
        "precision",
        "recall",
    }
)
TRANSLATION_INVARIANT_DISTANCES = frozenset({"mae", "mse"})


@dataclass(frozen=True)
class Family:
    """One operationally distinct protocol family and its literature evidence."""

    family_id: str
    identity: Mapping[str, str]
    rows: tuple[Mapping[str, str], ...]

    @property
    def work_ids(self) -> tuple[str, ...]:
        return tuple(sorted({row["work_id"] for row in self.rows}))

    @property
    def protocol_ids(self) -> tuple[str, ...]:
        return tuple(sorted({row["protocol_id"] for row in self.rows}))


def load_config(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def read_atlas_csv(atlas_repo: Path, revision: str, source_path: str) -> tuple[list[dict[str, str]], str]:
    """Read a CSV at ``revision`` (or from the working tree when ``'working-tree'``) and return its SHA-256."""

    if revision == "working-tree":
        payload = (atlas_repo / source_path).read_bytes()
    else:
        completed = subprocess.run(
            ["git", "show", f"{revision}:{source_path}"],
            cwd=atlas_repo,
            check=True,
            capture_output=True,
        )
        payload = completed.stdout
    rows = list(csv.DictReader(io.StringIO(payload.decode("utf-8"))))
    return rows, hashlib.sha256(payload).hexdigest()


def validate_input(rows: Sequence[Mapping[str, str]], config: Mapping[str, Any]) -> None:
    if not rows:
        raise ValueError("Atlas protocol export is empty")
    missing = sorted(set(config["atlas"]["required_columns"]) - set(rows[0]))
    if missing:
        raise ValueError(f"Atlas protocol export lacks required columns: {missing}")


def canonical_metric(row: Mapping[str, str], config: Mapping[str, Any]) -> str:
    family = row["wide_display_family"]
    return config["metric_equivalence_overrides"].get(family, family)


def target_operation(row: Mapping[str, str], config: Mapping[str, Any]) -> str:
    policy = row["target_gene_policy"]
    try:
        return config["target_policy"][policy]
    except KeyError as error:
        raise ValueError(f"Unmapped target_gene_policy: {policy!r}") from error


def _single_cell_comparison(row: Mapping[str, str]) -> str:
    if row.get("population") != "single_cell":
        return ""
    explicit = str(row.get("single_cell_comparison", "") or "")
    if explicit:
        return explicit
    fam = str(row.get("metric_family", "") or "")
    if fam in {"marginal_distribution", "joint_distribution"}:
        return fam
    return "joint_distribution"


def _gene_other_stat(row: Mapping[str, str]) -> str:
    if row.get("population") != "gene_other_stat":
        return ""
    explicit = str(row.get("gene_other_stat", "") or "")
    if explicit:
        return explicit
    if row.get("observed_representation"):
        obs = json.loads(row["observed_representation"])
        for step in reversed(obs.get("steps") or []):
            if step.get("operation") == "compute_gene_other_stat" and step.get("statistic"):
                return str(step["statistic"])
    col_parts = str(row.get("matrix_column", "")).split("__")
    if len(col_parts) >= 2 and col_parts[0] == "gene_other_stat":
        return col_parts[1]
    return ""


def _de_polarity(row: Mapping[str, str], metric: str) -> str:
    if row.get("population") != "differential_expression":
        return ""
    explicit = str(row.get("de_polarity", "") or "")
    if explicit:
        return explicit
    if metric == "direction-concordance":
        return "signed"
    raw = str(row.get("de_definition", "") or "")
    if not raw:
        return "signed_classes" if metric == "macro-f1" else "unsigned"
    definition = json.loads(raw)
    evaluated_object = str(definition.get("evaluated_object", "") or "")
    target_class = str(definition.get("target_class", "") or "")
    if evaluated_object == "signed_classes":
        return f"signed_classes:{target_class}" if target_class else "signed_classes"
    return "unsigned"


def operational_identity(row: Mapping[str, str], config: Mapping[str, Any]) -> dict[str, str]:
    derived = dict(row)
    metric = canonical_metric(row, config)
    derived["single_cell_comparison"] = _single_cell_comparison(row)
    derived["gene_other_stat"] = _gene_other_stat(row)
    derived["de_polarity"] = _de_polarity(row, metric)
    derived["metric_family"] = metric
    derived["target_operation"] = target_operation(row, config)
    group = str(row.get("cross_perturbation_group", ""))
    comp_axis = str(row.get("comparison_axis", ""))
    default_axis = (
        "across_conditions"
        if group
        else (
            "across_cells_and_features_per_condition"
            if row.get("population") == "single_cell"
            else "across_features_per_condition"
        )
    )
    if not group and comp_axis and comp_axis != default_axis:
        group = "pooled_response" if comp_axis == "across_conditions_and_features" else f"axis:{comp_axis}"
    derived["cross_perturbation_group"] = group
    return {field: derived.get(field, "") for field in config["identity"]["fields"]}


def _is_translation_invariant_pbulk(metric_family: str, cross_perturbation_group: str) -> bool:
    """Whether subtracting a shared fold control centroid cancels identically in ``(P - c) - (G - c)``."""
    if cross_perturbation_group not in {"", *RETRIEVAL_GROUPS}:
        return False
    try:
        return decompose(metric_family).score_function in TRANSLATION_INVARIANT_DISTANCES
    except ValueError:
        return False


def canonicalize_operational_identity(identity: Mapping[str, str], config: Mapping[str, Any]) -> dict[str, str]:
    """Normalize operationally equivalent taxonomy encodings onto one canonical identity."""
    canonical = {field: str(identity.get(field, "")) for field in config["identity"]["fields"]}
    if canonical["weight_reference"] == "perturbation-versus-rest":
        canonical["weight_reference"] = "pert-rest"
    if (
        canonical["weight_source"] == "de_statistic"
        and canonical["weight_reference"] == "pert-rest"
        and canonical["metric_family"] in {"mse", "r2"}
        and canonical["weight_transform"]
        in {
            "absolute t-score; min-max normalize; square; sum-normalize",
            "abs-minmax-square",
        }
    ):
        canonical["weight_transform"] = "abs-minmax-square-sum-normalize"

    if canonical["population"] == "differential_expression":
        canonical["centering"] = "uncentered"
        canonical["reference_population"] = "control"
    elif (
        canonical["population"] == "pseudobulk"
        and canonical["centering"] == "control-centered"
        and _is_translation_invariant_pbulk(canonical["metric_family"], canonical["cross_perturbation_group"])
    ):
        canonical["centering"] = "uncentered"
        canonical["reference_population"] = "none"
    elif canonical["centering"] == "uncentered":
        canonical["reference_population"] = "none"

    if canonical["feature_set"] == "all" and canonical["target_operation"] == "force_include_target":
        canonical["target_operation"] = "no_target_operation"

    if canonical["feature_set"] == "hvg" and canonical["feature_k_bin"] == "":
        canonical["feature_k_bin"] = ">1000"
    elif canonical["feature_set"] == "heg" and canonical["feature_k_bin"] == "":
        canonical["feature_k_bin"] = "251-1000"

    if (
        canonical["cross_perturbation_group"] in {"", *RETRIEVAL_GROUPS}
        and canonical["evaluation_sampling"] == "other"
    ):
        canonical["evaluation_sampling"] = ""

    if canonical["feature_universe_set"] in {"all", "hvg"}:
        canonical["feature_universe_set"] = ""
        canonical["feature_universe_k"] = ""
        canonical["feature_universe_ranking"] = ""

    if (
        canonical["feature_set"] == "deg"
        and canonical["feature_k_bin"] != ""
        and canonical["feature_ranking_basis"] in {"", "other"}
    ):
        canonical["feature_ranking_basis"] = "effect"

    if (
        canonical["population"] == "differential_expression"
        and canonical["metric_family"] == "set-overlap-at-truth-size"
        and canonical["feature_set"] in {"deg", "all"}
        and canonical["feature_k_bin"] == ""
    ):
        canonical["feature_set"] = "deg"
        canonical["feature_k_bin"] = "truth-set-sized"
        if canonical["feature_ranking_basis"] in {"", "other"}:
            canonical["feature_ranking_basis"] = "effect"

    if (
        canonical["population"] == "differential_expression"
        and canonical["metric_family"] in CLASSIFIER_METRICS
        and canonical["feature_set"] == "deg"
        and canonical["feature_k_bin"] == ""
    ):
        canonical["feature_set"] = "all"
        canonical["feature_ranking_basis"] = ""
        canonical["feature_k_bin"] = ""

    if (
        canonical["feature_set"] == "deg"
        and canonical["feature_k_bin"] == ""
        and canonical["feature_ranking_basis"] in {"", "other", "effect"}
    ):
        canonical["feature_ranking_basis"] = "significance"

    if (
        canonical["population"] == "differential_expression"
        and canonical["metric_family"] == "topk-overlap"
        and canonical["feature_set"] == "all"
        and canonical["feature_k_bin"] == ""
    ):
        canonical["feature_set"] = "deg"
        canonical["feature_ranking_basis"] = "effect"
        canonical["feature_k_bin"] = "51-250"

    return canonical


def _family_id_for_identity(identity: Mapping[str, str]) -> str:
    digest = hashlib.sha256(json.dumps(dict(identity), sort_keys=True).encode()).hexdigest()[:12]
    return f"atlas-{digest}"


def canonicalize_families(families: Iterable[Family], config: Mapping[str, Any]) -> list[Family]:
    """Merge families whose compiled operational execution is identical."""
    grouped: defaultdict[tuple[tuple[str, str], ...], list[Mapping[str, str]]] = defaultdict(list)
    identities: dict[tuple[tuple[str, str], ...], dict[str, str]] = {}
    for family in families:
        canonical = canonicalize_operational_identity(family.identity, config)
        key = tuple(canonical.items())
        grouped[key].extend(family.rows)
        identities[key] = canonical

    merged = [
        Family(family_id=_family_id_for_identity(identities[key]), identity=identities[key], rows=tuple(rows))
        for key, rows in grouped.items()
    ]
    return sorted(merged, key=lambda family: family.family_id)


def canonicalize_scope_records(
    records: Iterable[Mapping[str, Any]],
    config: Mapping[str, Any],
) -> list[dict[str, str | int]]:
    """Canonicalize and merge pre-grouped scope-audit family records deterministically."""
    grouped: defaultdict[tuple[tuple[str, str], ...], list[Mapping[str, Any]]] = defaultdict(list)
    identities: dict[tuple[tuple[str, str], ...], dict[str, str]] = {}
    for record in records:
        canonical = canonicalize_operational_identity(record, config)
        key = tuple(canonical.items())
        grouped[key].append(record)
        identities[key] = canonical

    parameters = config["canonical_parameters"]
    merged_records: list[dict[str, str | int]] = []
    for key, items in grouped.items():
        identity = identities[key]
        family_id = _family_id_for_identity(identity)
        work_ids = sorted({w for item in items for w in str(item["work_ids"]).split(";") if w})
        protocol_ids = sorted({p for item in items for p in str(item["protocol_ids"]).split(";") if p})
        raw_policies = sorted({p for item in items for p in str(item["raw_target_policies"]).split(";") if p})
        reported_de = sorted({m for item in items for item_m in [str(item["de_methods_reported"]).split(";")] for m in item_m if m})
        synthetic = Family(family_id=family_id, identity=identity, rows=())
        actionable_de = set(reported_de) - {"other", "unspecified"}
        postponed_de = set(config["de_method_policy"]["postponed_methods"])
        decision, reason = scope_decision(synthetic, config)
        if decision == "included" and actionable_de and actionable_de <= postponed_de:
            decision, reason = "excluded", "de_method_postponed"
        extensions = required_extensions(synthetic) if decision == "included" else ()
        canonical_k = parameters.get("feature_k_by_feature_set", {}).get(
            identity["feature_set"],
            parameters["feature_k_by_bin"].get(identity["feature_k_bin"], "review"),
        )
        out: dict[str, str | int] = {
            "family_id": family_id,
            "scope_decision": decision,
            "exclusion_reason": reason,
            "independent_work_count": len(work_ids),
            "work_ids": ";".join(work_ids),
            "protocol_ids": ";".join(protocol_ids),
            "raw_target_policies": ";".join(raw_policies),
            "de_methods_reported": ";".join(reported_de or ["unspecified"]),
            "required_extensions": ";".join(extensions),
            "implementation_status": implementation_status(extensions) if extensions else "not_in_scope",
            "applicable_tasks": ";".join(task_applicability(synthetic, config)) if decision == "included" else "",
        }
        out.update(identity)
        out["canonical_feature_k"] = str(canonical_k)
        merged_records.append(out)
    return sorted(merged_records, key=lambda item: str(item["family_id"]))


def group_families(rows: Iterable[Mapping[str, str]], config: Mapping[str, Any]) -> list[Family]:
    grouped: defaultdict[tuple[tuple[str, str], ...], list[Mapping[str, str]]] = defaultdict(list)
    identities: dict[tuple[tuple[str, str], ...], Mapping[str, str]] = {}
    for row in rows:
        identity = operational_identity(row, config)
        key = tuple(identity.items())
        grouped[key].append(row)
        identities[key] = identity

    families = []
    for key, family_rows in grouped.items():
        identity = identities[key]
        families.append(Family(family_id=_family_id_for_identity(identity), identity=identity, rows=tuple(family_rows)))
    return sorted(families, key=lambda family: family.family_id)


def scope_decision(family: Family, config: Mapping[str, Any]) -> tuple[str, str]:
    identity = family.identity
    scope = config["scope"]

    group = identity["cross_perturbation_group"]
    allowed_feature_sets = list(scope["allowed_feature_sets"])
    groups = scope["cross_perturbation_groups"]
    if group and group not in groups["included"]:
        return "excluded", groups["excluded"].get(group, groups["unlisted_reason"])
    allowed_feature_sets += groups.get("additional_feature_sets", {}).get(group, [])
    if identity["feature_set"] not in allowed_feature_sets:
        return "excluded", "feature_set_out_of_scope"
    if identity.get("feature_universe_set", "") not in {"", "all", "hvg"}:
        return "excluded", "feature_set_out_of_scope"
    if identity["centering"] not in scope["allowed_centering"]:
        return "excluded", "centering_out_of_scope"
    if identity["reference_population"] not in scope["allowed_reference_populations"]:
        return "excluded", "reference_population_out_of_scope"
    if identity["target_operation"] in scope["excluded_target_operations"]:
        return "excluded", "target_operation_out_of_scope"

    reported_de_methods = set(de_methods(family.rows, config))
    actionable_de_methods = reported_de_methods - {"other", "unspecified"}
    postponed_de_methods = set(config["de_method_policy"]["postponed_methods"])
    if actionable_de_methods and actionable_de_methods <= postponed_de_methods:
        return "excluded", "de_method_postponed"

    population_scope = scope["allowed_by_population"].get(identity["population"])
    if population_scope is None:
        return "excluded", "population_out_of_scope"
    if identity["space"] not in population_scope["spaces"]:
        return "excluded", "space_out_of_scope"
    allowed_sc = population_scope.get("single_cell_comparisons")
    if allowed_sc is not None and identity.get("single_cell_comparison", "") not in allowed_sc:
        return "excluded", "metric_out_of_scope"
    if any(str(row.get("discrimination_top_k", "") or "") != "" for row in family.rows):
        return "excluded", "metric_out_of_scope"
    if identity["metric_family"] not in population_scope["metrics"]:
        return "excluded", "metric_out_of_scope"
    polarities_by_metric = population_scope.get("de_polarities_by_metric")
    if polarities_by_metric is not None:
        allowed_polarities = polarities_by_metric.get(
            identity["metric_family"], polarities_by_metric.get("default", [])
        )
        if identity.get("de_polarity", "") not in allowed_polarities:
            return "excluded", "metric_out_of_scope"
    return "included", ""


def de_methods(rows: Iterable[Mapping[str, str]], config: Mapping[str, Any]) -> tuple[str, ...]:
    methods: set[str] = set()
    aliases = config["de_method_aliases"]
    for row in rows:
        for field in ("de_definition", "feature_de_definition"):
            value = row.get(field, "")
            if not value:
                continue
            method = json.loads(value).get("method", "unknown")
            methods.add(aliases.get(method, method))
    return tuple(sorted(methods or {"unspecified"}))


def required_extensions(family: Family) -> tuple[str, ...]:
    identity = family.identity
    extensions = {"public_concrete_protocol_api"}

    if identity["feature_set"] == "deg" and identity["feature_ranking_basis"] == "significance":
        extensions.add("configurable_deg_selector")
    if identity["target_operation"] in {"force_include_target", "exclude_own_target"}:
        extensions.add("target_gene_policy")
    if identity["space"] == "pca" and identity["feature_set"] != "all":
        extensions.add("subset_then_pca")

    metric = identity["metric_family"]
    if identity["cross_perturbation_group"] in RETRIEVAL_GROUPS:
        extensions.add(f"dataset_retrieval_metric:{metric}")
        if identity["feature_set"] == "other":
            extensions.add("dataset_union_panel")
    elif identity["population"] == "pseudobulk" and metric in {
        "mae",
        "clipped-r2",
        "cosine",
        "direction-concordance",
        "explained-variance",
        "spearman",
        "squared-pearson",
    }:
        extensions.add(f"scalar_metric:{metric}")
    if identity["population"] == "differential_expression":
        extensions.add("symmetric_signed_de")
        extensions.add(f"de_recovery_metric:{metric}")
    return tuple(sorted(extensions))


def implementation_status(extensions: Sequence[str]) -> str:
    substantive = [extension for extension in extensions if extension != "public_concrete_protocol_api"]
    if not substantive:
        return "direct_after_public_api"
    categories = set()
    for extension in substantive:
        category = extension.split(":", 1)[0]
        if category in {"symmetric_signed_de", "de_recovery_metric"}:
            category = "de_recovery_module"
        if category in {"dataset_retrieval_metric", "dataset_union_panel"}:
            category = "retrieval_module"
        categories.add(category)
    if len(categories) > 1:
        return "multiple_extensions"
    category = next(iter(categories))
    return {
        "configurable_deg_selector": "selector_or_composition",
        "target_gene_policy": "selector_or_composition",
        "subset_then_pca": "selector_or_composition",
        "scalar_metric": "new_scalar_metric",
        "de_recovery_module": "de_recovery_module",
        "retrieval_module": "retrieval_module",
    }.get(category, "extension_required")


def task_applicability(family: Family, config: Mapping[str, Any]) -> tuple[str, ...]:
    tasks = list(config["task_applicability"]["tasks"])
    if family.identity["target_operation"] in {"force_include_target", "exclude_own_target"}:
        tasks = list(config["task_applicability"]["explicit_target_operations"])
    return tuple(tasks)


def family_record(family: Family, config: Mapping[str, Any]) -> dict[str, str | int]:
    decision, reason = scope_decision(family, config)
    extensions = required_extensions(family) if decision == "included" else ()
    raw_target_policies = sorted({row["target_gene_policy"] for row in family.rows})
    record: dict[str, str | int] = {
        "family_id": family.family_id,
        "scope_decision": decision,
        "exclusion_reason": reason,
        "independent_work_count": len(family.work_ids),
        "work_ids": ";".join(family.work_ids),
        "protocol_ids": ";".join(family.protocol_ids),
        "raw_target_policies": ";".join(raw_target_policies),
        "de_methods_reported": ";".join(de_methods(family.rows, config)),
        "required_extensions": ";".join(extensions),
        "implementation_status": implementation_status(extensions) if extensions else "not_in_scope",
        "applicable_tasks": ";".join(task_applicability(family, config)) if decision == "included" else "",
    }
    record.update(family.identity)
    parameters = config["canonical_parameters"]
    canonical_k = parameters.get("feature_k_by_feature_set", {}).get(
        family.identity["feature_set"],
        parameters["feature_k_by_bin"].get(family.identity["feature_k_bin"], "review"),
    )
    record["canonical_feature_k"] = str(canonical_k)
    return record


def task_protocol_records(eligible_records: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Normalize the semicolon-delimited task applicability into one row per task/family."""

    records = []
    for record in eligible_records:
        for task in str(record["applicable_tasks"]).split(";"):
            if not task:
                continue
            records.append(
                {
                    "task": task,
                    "protocol_id": record["family_id"],
                    "population": record["population"],
                    "space": record["space"],
                    "metric_family": record["metric_family"],
                    "target_operation": record["target_operation"],
                    "implementation_status": record["implementation_status"],
                    "required_extensions": record["required_extensions"],
                }
            )
    return sorted(records, key=lambda record: (str(record["task"]), str(record["protocol_id"])))


def de_method_audit(
    rows: Iterable[Mapping[str, str]],
    config: Mapping[str, Any],
    *,
    in_scope_protocol_ids: set[str] | None = None,
) -> list[dict[str, str | int]]:
    evidence: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    in_scope_evidence: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    protocol_counts: Counter[tuple[str, str]] = Counter()
    raw_methods: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    papers: defaultdict[tuple[str, str], set[str]] = defaultdict(set)
    aliases = config["de_method_aliases"]

    for row in rows:
        for field in ("de_definition", "feature_de_definition"):
            value = row.get(field, "")
            if not value:
                continue
            raw_method = json.loads(value).get("method", "unknown")
            method = aliases.get(raw_method, raw_method)
            key = (field, method)
            evidence[key].add(row["work_id"])
            if in_scope_protocol_ids is not None and row["protocol_id"] in in_scope_protocol_ids:
                in_scope_evidence[key].add(row["work_id"])
            protocol_counts[key] += 1
            raw_methods[key].add(raw_method or "blank")
            papers[key].add(row["paper"])

            combined_key = ("combined", method)
            evidence[combined_key].add(row["work_id"])
            if in_scope_protocol_ids is not None and row["protocol_id"] in in_scope_protocol_ids:
                in_scope_evidence[combined_key].add(row["work_id"])
            protocol_counts[combined_key] += 1
            raw_methods[combined_key].add(raw_method or "blank")
            papers[combined_key].add(row["paper"])

    records = []
    threshold = config["atlas"]["minimum_independent_works"]
    for (field, method), works in sorted(evidence.items()):
        records.append(
            {
                "definition_field": field,
                "canonical_method": method,
                "raw_methods": ";".join(sorted(raw_methods[(field, method)])),
                "protocol_count": protocol_counts[(field, method)],
                "independent_work_count": len(works),
                "in_scope_independent_work_count": len(in_scope_evidence[(field, method)]),
                "work_ids": ";".join(sorted(works)),
                "paper_keys": ";".join(sorted(papers[(field, method)])),
                "meets_two_work_threshold": str(len(works) >= threshold).lower(),
                "scperteval_support": config["scperteval_de_support"].get(method, "unknown"),
            }
        )
    return records


def write_csv(path: Path, records: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        raise ValueError(f"Refusing to write empty audit: {path}")
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(records[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)


def write_summary(
    path: Path,
    *,
    config: Mapping[str, Any],
    source_sha256: str,
    eligible_records: Sequence[Mapping[str, Any]],
    all_records: Sequence[Mapping[str, Any]],
    de_records: Sequence[Mapping[str, Any]],
) -> None:
    statuses = Counter(str(record["implementation_status"]) for record in eligible_records)
    populations = Counter(str(record["population"]) for record in eligible_records)
    target_operations = Counter(str(record["target_operation"]) for record in eligible_records)
    excluded = Counter(
        str(record["exclusion_reason"]) for record in all_records if record["scope_decision"] == "excluded"
    )

    outputs = config["outputs"]
    groups = config["scope"]["cross_perturbation_groups"]
    included_groups = ", ".join(f"`{group}`" for group in groups["included"])
    excluded_groups = "\n".join(f"- `{group}` → `{reason}`" for group, reason in sorted(groups["excluded"].items()))
    extra_sets = "; ".join(
        f"`{group}`: {', '.join(f'`{value}`' for value in values)}"
        for group, values in sorted(groups.get("additional_feature_sets", {}).items())
    )
    extension = config.get("history", {}).get("scope_extension", {})
    extension_note = (
        f"{extension['change']} {extension['post_hoc_note']} That prespecified universe is frozen in "
        f"commit `{extension['prespecified_universe_commit'][:7]}`.\n\n"
        if extension
        else ""
    )
    cross_perturbation = f"""
## Cross-perturbation scope

{extension_note}Included cross-perturbation groups: {included_groups}. Additional feature sets admitted only for
these groups: {extra_sets or "none"}. Other recurring cross-perturbation groups remain excluded with
a group-specific reason:

{excluded_groups}
"""

    def bullets(counter: Counter[str]) -> str:
        return "\n".join(f"- `{key}`: {value}" for key, value in sorted(counter.items()))

    method_lines = []
    for record in de_records:
        if record["definition_field"] == "combined" and record["meets_two_work_threshold"] == "true":
            method_lines.append(
                f"- `{record['canonical_method']}`: {record['independent_work_count']} works globally, "
                f"{record['in_scope_independent_work_count']} supporting included families; "
                f"scPertEval `{record['scperteval_support']}`"
            )

    text = f"""# Atlas protocol eligibility audit

This audit freezes the ranking-sensitivity protocol universe against PerturbationEvaluationAtlas
commit `{config["atlas"]["revision"]}` and `data/protocols.csv` SHA-256 `{source_sha256}`.

Eligibility means that an operationally distinct family occurs in at least
{config["atlas"]["minimum_independent_works"]} independent works. Reporting aggregation and DE caller are
audited separately from atomic protocol identity. `ordinary`, `unspecified`, and `not_applicable`
target policies all execute as `no_target_operation`; their raw Atlas values remain in the CSV.

## Result

- Literature-eligible operational families before scope exclusions: {len(all_records)}
- Families in the approved ranking-sensitivity scope: {len(eligible_records)}
- Families excluded by the approved scope: {len(all_records) - len(eligible_records)}

### Included by representation

{bullets(populations)}

### Included by target operation

{bullets(target_operations)}

### Implementation status

{bullets(statuses)}

### Scope exclusions

{bullets(excluded)}
{cross_perturbation}
## DE caller audit

The DE caller does not define atomic-family eligibility. Existing scPertEval callers remain the
canonical implementations unless the literature audit below reveals a missing, sufficiently common
pipeline worth discussing before implementation.

Limma-dependent families remain visible in the scope audit but are postponed from the executable primary
universe under the frozen DE-method policy.

{chr(10).join(method_lines)}

DE-based metrics are applicable to all three benchmark tasks because each has observed and predicted
cell populations (including the already-defined control-lifted population view for point models).
Explicit target operations apply only to genetic tasks and require an unambiguous measured target gene.

## Files

- `{outputs["eligible_families"]}`: included families only.
- `{outputs["task_manifest"]}`: one row per applicable task and included family.
- `{outputs["scope_audit"]}`: every literature-eligible family and its inclusion/exclusion reason.
- `{outputs["de_method_audit"]}`: DE caller usage and current scPertEval support.
"""
    path.write_text(text)


def build_audit(
    atlas_repo: Path,
    config_path: Path,
    output_dir: Path,
    summary_path: Path | None = None,
    revision: str | None = None,
) -> dict[str, int]:
    config = load_config(config_path)
    effective_revision = revision or config["atlas"]["revision"]
    if revision is not None:
        config = {**config, "atlas": {**config["atlas"], "revision": effective_revision}}
    outputs = config["outputs"]
    summary_path = summary_path or Path(outputs["summary"])
    rows, source_sha256 = read_atlas_csv(
        atlas_repo,
        effective_revision,
        config["atlas"]["source_path"],
    )
    validate_input(rows, config)

    threshold = config["atlas"]["minimum_independent_works"]
    families = [
        family
        for family in canonicalize_families(group_families(rows, config), config)
        if len(family.work_ids) >= threshold
    ]
    all_records = [family_record(family, config) for family in families]
    eligible_records = [record for record in all_records if record["scope_decision"] == "included"]
    included_family_ids = {str(record["family_id"]) for record in eligible_records}
    in_scope_protocol_ids = {
        protocol_id
        for family in families
        if family.family_id in included_family_ids
        for protocol_id in family.protocol_ids
    }
    de_records = de_method_audit(rows, config, in_scope_protocol_ids=in_scope_protocol_ids)
    task_records = task_protocol_records(eligible_records)

    write_csv(output_dir / outputs["eligible_families"], eligible_records)
    write_csv(output_dir / outputs["task_manifest"], task_records)
    write_csv(output_dir / outputs["scope_audit"], all_records)
    write_csv(output_dir / outputs["de_method_audit"], de_records)
    write_summary(
        summary_path,
        config=config,
        source_sha256=source_sha256,
        eligible_records=eligible_records,
        all_records=all_records,
        de_records=de_records,
    )
    return {"eligible": len(eligible_records), "all": len(all_records), "de_methods": len(de_records)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--atlas-repo", type=Path, required=True)
    parser.add_argument("--revision", type=str, default=None, help="Atlas git revision (or 'working-tree')")
    parser.add_argument("--config", type=Path, default=CONFIG_PATH)
    parser.add_argument("--output-dir", type=Path, default=Path("configs/evaluation"))
    parser.add_argument("--summary", type=Path, help="summary path (default: the config's outputs.summary)")
    args = parser.parse_args()
    counts = build_audit(args.atlas_repo, args.config, args.output_dir, args.summary, revision=args.revision)
    print(json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
