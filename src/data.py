"""Read the research exports without modifying them or fitting any models."""
from pathlib import Path
import os
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FINAL = Path(os.getenv("DTF_RESEARCH_DIR", ROOT / "artifacts" / "final_research"))
DASHBOARD = FINAL / "dashboard_data"
COUNTS = {
    "funneling_windows": 5918, "individual_interactions": 1250,
    "personalized_funneling": 1250, "defender_context_profiles": 175,
    "defender_shrunk_profiles": 175, "possession_disruption": 9814,
    "shot_quality_suppression": 1290, "reliable_shot_quality": 1257,
    "shot_defender_profiles": None, "destination_predictions": 47344,
    "movement_predictions": None, "tactical_cases": 70,
    "model_performance": None, "metric_dictionary": 16,
    "research_findings": None, "research_limitations": None,
}
PROB_COLS = [f"prob_cell_{i}" for i in range(50)]
MODELS = ("logistic", "random_forest", "xgboost")
PRESSURE = ["tight", "moderate", "loose", "unpressured"]
REQUIRED = {
    "funneling_windows": ["game_id", "frame_idx", "fold", "consensus_dtf", "model_disagreement", "frontcourt", "pressure_category", "x_norm", "y_norm", "future_x_norm", "future_y_norm"],
    "individual_interactions": ["game_id", "frame_idx", "defender_id", "attacker_id", "consensus_dtf"],
    "personalized_funneling": ["game_id", "frame_idx", "canonical_attacker_id", "population_dtf", "consensus_pdtf", "consensus_psa", "prior_strength"],
    "defender_context_profiles": ["defender_id", "interactions", "games", "raw_dtf", "pressure_adjusted_dtf"],
    "defender_shrunk_profiles": ["defender_id", "touch_clusters", "games", "raw_dtf", "pressure_adjusted_dtf_shrunk_k15"],
    "possession_disruption": ["game_id", "frame_idx", "frontcourt", "pressure_category", "tpu", "cps", "spu", "ppu", "ads"],
    "shot_quality_suppression": ["game_id", "id", "sqs", "esv_reference", "esv_observed", "sqs_pressure_category"],
    "reliable_shot_quality": ["game_id", "id", "sqs", "sqs_q25", "sqs_q75", "sqs_pressure_category"],
    "shot_defender_profiles": ["closestDefId", "shots", "games", "mean_sqs"],
    "destination_predictions": ["game_id", "frame_idx", "fold", "model", "feature_set", "destination_cell"] + PROB_COLS,
    "movement_predictions": ["model", "feature_set", "endpoint_error"],
    "tactical_cases": ["case_id", "component", "metric", "case_type", "game_id", "frame_idx", "metric_value"],
    "model_performance": ["component", "model", "metric", "value", "observations", "lower_is_better"],
    "metric_dictionary": ["metric", "name", "formula", "unit", "interpretation"],
    "research_findings": ["component", "finding", "sample_size", "interpretation"],
    "research_limitations": ["category", "limitation"],
}

def normalize_ids(df):
    df = df.copy()
    ids = ["game_id","gameId","player_id","attacker_id","defender_id",
           "nearest_defender_id","canonical_attacker_id","canonical_defender_id",
           "canonical_player_id","closestDefId","shooterId","ball_handler_id"]
    for col in ids:
        if col in df:
            df[col] = df[col].astype("string").str.replace(r"\.0$", "", regex=True)
    return df

def read_table(name, root=DASHBOARD):
    if name not in COUNTS:
        raise ValueError(f"Unknown exported table: {name}")
    path = Path(root) / f"{name}.parquet"
    df = normalize_ids(pd.read_parquet(path))
    missing = set(REQUIRED[name]) - set(df.columns)
    if missing:
        raise ValueError(f"{name}: missing columns {sorted(missing)}")
    return df

def load_surface(fold, half_life=4, root=DASHBOARD):
    if int(fold) not in range(1,6) or int(half_life) not in (2,4,6,8):
        raise ValueError("Unsupported fold or half-life")
    path = Path(root)/"threat_surfaces"/f"xt_fold{int(fold)}_h{int(half_life)}.npz"
    with np.load(path, allow_pickle=False) as z:
        v = np.array(z["values"], dtype=float)
    if v.shape != (50,) or not np.isfinite(v).all():
        raise ValueError(f"Invalid threat grid: {path.name}")
    return v

def pair_probabilities(predictions, game, frame, model):
    """Pair exact held-out rows; do not substitute another observation."""
    f = predictions[(predictions.game_id.astype(str) == str(game)) &
                    (predictions.frame_idx == frame) & (predictions.model == model)]
    if len(f) != 2 or set(f.feature_set) != {"offensive", "defense_aware"}:
        raise ValueError("Missing or duplicate prediction pair")
    if f.fold.nunique() != 1 or f.destination_cell.nunique() != 1:
        raise ValueError("Inconsistent pair metadata")
    off = f[f.feature_set == "offensive"].iloc[0]
    de = f[f.feature_set == "defense_aware"].iloc[0]
    return off[PROB_COLS].to_numpy(dtype=float), de[PROB_COLS].to_numpy(dtype=float), int(off.fold)

def read_tracking(game, root=DASHBOARD):
    game = str(game)
    if not game.isdigit():
        raise ValueError("Invalid game ID")
    return normalize_ids(pd.read_parquet(Path(root)/"tracking"/f"{game}_player_states.parquet"))
