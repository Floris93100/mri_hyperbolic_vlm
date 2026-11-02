import numpy as np
import pandas as pd



def _eval(df: pd.DataFrame, expr: str) -> pd.Series:
    """Evaluate a boolean expression on a dataframe."""
    return df.eval(expr, engine="python").astype(bool)


def add_columns(meta: pd.DataFrame, columns) -> pd.DataFrame:
    """Add the derived columns from the config, plus the study-level `contrast` and `center_sn`."""
    meta = meta.assign(**{name: _eval(meta, expr) for name, expr in columns.items()})
    
    meta["contrast"] = meta.groupby("study_uid")["contrast"].transform("any")
    
    center = meta[meta.is_center_modality.astype(bool)].set_index("study_uid").SeriesNumber
    meta["center_sn"] = meta.study_uid.map(center)
    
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


def select(meta: pd.DataFrame, cfg) -> pd.DataFrame:
    """Return one row per (study, slot) with the chosen series and a `slot` column"""
    
    meta = add_columns(meta, cfg.columns)
    study_contrast = meta.drop_duplicates("study_uid").set_index("study_uid").contrast
    
    picks = []
    for slot, spec in cfg.slots.item():
        claimed = pd.Series(False, index=study_contrast.index)
        for rule in spec.rules:
            rule = {**cfg.rule_defaults, **rule}
            
            applies = ~claimed & {"all": True, "contrast": study_contrast, "non_contrast": ~study_contrast}[rule["studies"]]
            claimed |= applies
            
            picks.append(_pick(meta[meta.study_uid.map(applies)], rule).assign(slot=slot))
        
    sel = pd.concat(picks, ignore_index=True)
    
    required = {s for s, spec in cfg.slots.item() if spec.required}
    complete = sel.groupby("study_uid").slot.agg(lambda s: required <= set(s))    
    return sel[sel.study_uid.map(complete)].sort_values(["study_uid", "slot"], ignore_index=True)


def is_spine(series: dict, volume: np.ndarray) -> bool:
    """placeholder"""
    return False
        
        