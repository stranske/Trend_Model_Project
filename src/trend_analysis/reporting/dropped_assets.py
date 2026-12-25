"""Collect and format funds excluded by missing-data handling for human exports."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import pandas as pd

from trend_analysis.reporting.run_artifacts import _metadata_attr

_REASON_LABELS: dict[str, str] = {
    "missing_data_policy": "missing data policy",
    "missing_policy_dropped": "missing data policy",
    "blank_column": "blank column",
    "inception_mask": "inception mask",
}


def _coerce_label_list(value: Any) -> list[str]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [str(label) for label in value if str(label)]
    return []


def _resolve_missing_data_policy(res: Mapping[str, Any]) -> Mapping[str, Any]:
    policy = res.get("missing_data_policy")
    if isinstance(policy, Mapping) and policy:
        return policy
    preprocessing = res.get("preprocessing")
    if isinstance(preprocessing, Mapping):
        nested = preprocessing.get("missing_data_policy")
        if isinstance(nested, Mapping) and nested:
            return nested
    metadata = res.get("metadata")
    if isinstance(metadata, Mapping):
        nested = metadata.get("missing_data")
        if isinstance(nested, Mapping) and nested:
            return nested
    return {}


def _reason_label(reason: str) -> str:
    key = (reason or "").strip().lower()
    return _REASON_LABELS.get(key, key.replace("_", " ") or "excluded")


def collect_dropped_asset_entries(
    res: Mapping[str, Any],
    *,
    returns: pd.DataFrame | None = None,
) -> list[dict[str, str]]:
    """Return deduplicated ``{name, reason}`` rows for funds removed before analysis."""

    entries: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(name: str, reason: str) -> None:
        label = str(name).strip()
        if not label or label in seen:
            return
        seen.add(label)
        entries.append({"name": label, "reason": reason})

    policy = _resolve_missing_data_policy(res)
    detail_key_sets = (
        policy.get("dropped_asset_details"),
        policy.get("dropped_assets_details"),
        res.get("dropped_asset_details"),
    )
    for detail_list in detail_key_sets:
        if not isinstance(detail_list, Sequence) or isinstance(detail_list, (str, bytes)):
            continue
        for item in detail_list:
            if not isinstance(item, Mapping):
                continue
            add(
                str(item.get("name") or item.get("label") or ""),
                str(item.get("reason") or "missing_data_policy"),
            )

    data_quality = res.get("data_quality")
    if isinstance(data_quality, Mapping):
        dropped = data_quality.get("dropped")
        if isinstance(dropped, Sequence) and not isinstance(dropped, (str, bytes)):
            for item in dropped:
                if isinstance(item, Mapping):
                    add(
                        str(item.get("name") or item.get("label") or ""),
                        str(item.get("reason") or "excluded"),
                    )

    for name in _coerce_label_list(policy.get("dropped_assets")):
        add(name, "missing_data_policy")

    if returns is not None:
        for name in _coerce_label_list(_metadata_attr(returns, "missing_policy_dropped", []) or []):
            add(name, "missing_data_policy")
        for name in _coerce_label_list(_metadata_attr(returns, "blank_column_dropped", []) or []):
            add(name, "blank_column")
        for name in _coerce_label_list(returns.attrs.get("inception_mask_dropped")):
            add(name, "inception_mask")

    return entries


def build_data_quality_payload(entries: Sequence[Mapping[str, str]]) -> dict[str, Any]:
    """Serialise dropped-fund rows for exports and run envelopes."""

    dropped = [
        {
            "name": str(entry["name"]),
            "reason": str(entry.get("reason") or "excluded"),
            "reason_label": _reason_label(str(entry.get("reason") or "excluded")),
        }
        for entry in entries
    ]
    return {"dropped": dropped, "dropped_count": len(dropped)}


def format_dropped_assets_banner_lines(
    res: Mapping[str, Any],
    *,
    returns: pd.DataFrame | None = None,
) -> list[str]:
    """Human-readable summary banner lines naming each excluded fund and why."""

    entries = collect_dropped_asset_entries(res, returns=returns)
    if not entries:
        return []
    parts = [f"{entry['name']} ({_reason_label(entry['reason'])})" for entry in entries]
    return [f"Excluded funds: {'; '.join(parts)}"]


def dropped_assets_export_frame(
    res: Mapping[str, Any],
    *,
    returns: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Tabular ``data_quality`` export for CSV/JSON/text writers."""

    entries = collect_dropped_asset_entries(res, returns=returns)
    if not entries:
        return None
    rows = [
        {
            "Fund": entry["name"],
            "Reason": entry["reason"],
            "Reason Label": _reason_label(entry["reason"]),
        }
        for entry in entries
    ]
    return pd.DataFrame(rows)


def attach_data_quality_reporting(
    res_dict: dict[str, Any],
    *,
    returns: pd.DataFrame | None = None,
) -> None:
    """Merge collected drops onto the pipeline payload used by CLI exports."""

    entries = collect_dropped_asset_entries(res_dict, returns=returns)
    if not entries:
        return
    res_dict["data_quality"] = build_data_quality_payload(entries)
    policy = _resolve_missing_data_policy(res_dict)
    merged_policy = dict(policy) if isinstance(policy, Mapping) else {}
    merged_policy["dropped_asset_details"] = list(entries)
    if isinstance(res_dict.get("missing_data_policy"), Mapping):
        res_dict["missing_data_policy"] = merged_policy
        return
    preprocessing = res_dict.get("preprocessing")
    if isinstance(preprocessing, Mapping):
        preprocess_info = dict(preprocessing)
        preprocess_info["missing_data_policy"] = merged_policy
        res_dict["preprocessing"] = preprocess_info
    else:
        res_dict["missing_data_policy"] = merged_policy
