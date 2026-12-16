### selection.py: per-study series selection (T1w, T2w, FLAIR, SWI, T1wC) ###

import numpy as np
import pandas as pd



def _eval(df: pd.DataFrame, expr: str) -> pd.Series:
    """Evaluate a boolean expression on a dataframe"""
    return df.eval(expr, engine="python").astype(bool)


def _as_bool(s: pd.Series) -> pd.Series:
    """Boolean column that may have been read as strings"""
    return s.astype(str).str.strip().str.lower().eq("true")


def add_columns(meta: pd.DataFrame, columns, text_columns=()) -> pd.DataFrame:
    """Add the derived columns from the config, plus study-level `contrast`, `spine`, `center_sn` and `center_at`"""
    meta = meta.copy()
    for col in ("AcquisitionTime", "SeriesDescription", "ImageType", *text_columns):
        if col not in meta:             # optional DICOM columns are not present in every batch
            meta[col] = np.nan

                                        # all procedure-level text fields of a series, uppercased, 
                                        # so the config regexes can use one column
    meta["study_text"] = meta[list(text_columns)].fillna("").astype(str).agg(" ".join, axis=1).str.upper()

    meta = meta.assign(**{name: _eval(meta, expr) for name, expr in columns.items()})

    for col in ("contrast", "spine"):
        if col in meta:
            meta[col] = meta.groupby("study_uid")[col].transform("any")

    center = meta[_as_bool(meta.is_center_modality)].drop_duplicates("study_uid").set_index("study_uid")
    meta["center_sn"] = meta.study_uid.map(center.SeriesNumber)
    meta["center_at"] = meta.study_uid.map(pd.to_numeric(center.AcquisitionTime, errors="coerce"))
    meta["AcquisitionTime"] = pd.to_numeric(meta.AcquisitionTime, errors="coerce")
    meta["is_center_modality"] = _as_bool(meta.is_center_modality)
    
                                        # MR-RATE labels some 2D FLAIRs as T2w, use inversion time as rule
                                        # (problem with Siemens "Dark-fluid" name for FLAIR, TI ~2200 ms) 
    ti = pd.to_numeric(meta["TI_ms"], errors="coerce") if "TI_ms" in meta else pd.Series(np.nan, index=meta.index)
    meta["relabelled_flair"] = (meta.classified_modality == "T2w") & (ti > 1000)
    meta.loc[meta.relabelled_flair, "classified_modality"] = "FLAIR"

    return meta


def _pick(cands: pd.DataFrame, rule: dict) -> pd.DataFrame:
    """Best series per study among `cands` under one rule."""
    c = cands[cands.classified_modality == rule["modality"]]

    if rule["where"]:
        c = c[_eval(c, rule["where"])]

    keys = {f"_k{i}": _eval(c, expr) for i, expr in enumerate(rule["prefer"])}
    c = c.assign(**keys).sort_values(
        [*keys, "SeriesNumber"], ascending=[False] * len(keys) + [rule["pick"] == "first"], kind="stable"
    )

    return c.drop_duplicates("study_uid").drop(columns=list(keys))


def select(meta: pd.DataFrame, cfg) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return: one row per (study, slot) with the chosen series and a 'slot' column, one row per dropped study with its reason"""

    meta = add_columns(meta, cfg.columns, cfg.text_columns)
    studies = meta.drop_duplicates("study_uid").set_index("study_uid")
    reasons = pd.Series("", index=studies.index)

    if cfg.drop_spine:
        reasons[studies.spine] = "spine"
        meta = meta[~meta.study_uid.map(studies.spine)]

    study_contrast = meta.drop_duplicates("study_uid").set_index("study_uid").contrast

    picks = []
    for slot, spec in cfg.slots.items():
        claimed = pd.Series(False, index=study_contrast.index)
        for rule in spec.rules:
            rule = {**cfg.rule_defaults, **rule}

            applies = ~claimed & {"all": True, "contrast": study_contrast, "non_contrast": ~study_contrast}[rule["studies"]]
            claimed |= applies

            picks.append(_pick(meta[meta.study_uid.map(applies)], rule).assign(slot=slot))

    sel = pd.concat(picks, ignore_index=True)

    required = {s for s, spec in cfg.slots.items() if spec.required}
    filled = sel.groupby("study_uid").slot.agg(set).reindex(study_contrast.index).apply(lambda s: s if isinstance(s, set) else set())
    missing = filled.apply(lambda s: ",".join(sorted(required - s)))
    missing[studies.split[missing.index].isin(["val", "test"])] = ""     
                                        # keep the whole val and test set, missing slots are masked
    reasons[missing.index[missing != ""]] = "missing " + missing[missing != ""]

    sel = sel[sel.study_uid.map(missing == "")].sort_values(["study_uid", "slot"], ignore_index=True)
    dropped = reasons[reasons != ""].rename("reason").rename_axis("study_uid").reset_index()
    return sel, dropped