"""Module 3: Soft / Virtual Evidence Generation via UNSW-NB15 Continuous Telemetry.

This module ingests continuous network telemetry features (e.g., duration, byte counts,
packet rates), scores them via a simulated ML anomaly detection model, and transforms
the continuous anomaly score into a Likelihood Ratio (Virtual/Soft Evidence) using
scipy.stats.norm.

Authors: Karthikeya Kosuri, U Navaneeth, G Surya Tejesh
Institution: Amrita Vishwa Vidyapeetham
Course: 22AIE301 (Probabilistic Reasoning)
"""

from typing import Dict, List, Tuple, Union
import numpy as np
import pandas as pd
from scipy.stats import norm


# -----------------------------------------------------------------------------
# 1. Telemetry Distribution Fitting (Normal vs Attack)
# -----------------------------------------------------------------------------

def fit_telemetry_distributions(df: pd.DataFrame) -> Dict[str, Dict[str, Tuple[float, float]]]:
    """Fits Gaussian distributions to continuous telemetry features across Normal and Attack states.

    Features modeled:
        - 'dur': Flow duration (log-transformed)
        - 'sbytes': Source bytes (log-transformed)
        - 'dbytes': Destination bytes (log-transformed)
        - 'spkts': Source packets (log-transformed)

    Args:
        df: DataFrame containing continuous telemetry with an 'is_attack' column.

    Returns:
        Dict: Mapping feature -> {'clean': (mu, sigma), 'attack': (mu, sigma)}.
    """
    clean_mask = (df["is_attack"] == 0)
    attack_mask = (df["is_attack"] == 1)

    features = ["dur", "sbytes", "dbytes", "spkts"]
    stats: Dict[str, Dict[str, Tuple[float, float]]] = {}

    for feat in features:
        if feat in df.columns:
            # Add small epsilon before log transform to handle zeros
            clean_vals = np.log(df.loc[clean_mask, feat].values + 1e-4)
            attack_vals = np.log(df.loc[attack_mask, feat].values + 1e-4)

            mu_clean, std_clean = float(np.mean(clean_vals)), float(np.std(clean_vals) + 1e-3)
            mu_attack, std_attack = float(np.mean(attack_vals)), float(np.std(attack_vals) + 1e-3)

            stats[feat] = {
                "clean": (mu_clean, std_clean),
                "attack": (mu_attack, std_attack),
            }
        else:
            # Default statistical fallbacks
            stats[feat] = {
                "clean": (0.0, 1.0),
                "attack": (2.0, 1.2),
            }

    return stats


# -----------------------------------------------------------------------------
# 2. Continuous ML Anomaly Scoring
# -----------------------------------------------------------------------------

def score_telemetry_anomaly(
    telemetry: Union[Dict[str, float], pd.Series],
    stats: Dict[str, Dict[str, Tuple[float, float]]],
) -> float:
    """Scores a continuous telemetry observation using a Gaussian Naive Bayes log-likelihood ratio.

    A calibrated sigmoid maps the multi-feature log-likelihood ratio into a normalized
    continuous anomaly score s in [0.0, 1.0].

    Args:
        telemetry: Dictionary or Series with continuous features ('dur', 'sbytes', etc.).
        stats: Fitted distribution parameters from `fit_telemetry_distributions`.

    Returns:
        float: Continuous anomaly score bounded in [0.0, 1.0].
    """
    log_llr_total = 0.0

    for feat, params in stats.items():
        val = telemetry.get(feat, 0.0) if isinstance(telemetry, dict) else telemetry[feat]
        log_val = np.log(max(val, 1e-4))

        mu_0, sig_0 = params["clean"]
        mu_1, sig_1 = params["attack"]

        # Evaluate log-densities under normal (0) and attack (1)
        log_p_clean = norm.logpdf(log_val, loc=mu_0, scale=sig_0)
        log_p_attack = norm.logpdf(log_val, loc=mu_1, scale=sig_1)

        log_llr = log_p_attack - log_p_clean
        log_llr_total += log_llr

    # Sigmoid calibration: maps (-inf, inf) log-odds to [0, 1] anomaly score
    anomaly_score = 1.0 / (1.0 + np.exp(-0.25 * log_llr_total))
    return float(np.clip(anomaly_score, 0.001, 0.999))


# -----------------------------------------------------------------------------
# 3. Soft Evidence (Likelihood Ratio) Computation via scipy.stats.norm
# -----------------------------------------------------------------------------

def compute_likelihood_ratio_evidence(
    anomaly_score: float,
    mu_clean: float = 0.20,
    sigma_clean: float = 0.12,
    mu_attack: float = 0.80,
    sigma_attack: float = 0.15,
) -> np.ndarray:
    """Converts a continuous anomaly score into a Soft Evidence likelihood vector.

    Evaluates the probability density of observing the continuous score under
    Normal (X = 0) and Compromised (X = 1) states using scipy.stats.norm:
        L0 = p(score | Clean)       = N(score; mu_clean, sigma_clean^2)
        L1 = p(score | Compromised) = N(score; mu_attack, sigma_attack^2)

    The returned soft evidence vector is normalized:
        w = [L0 / (L0 + L1), L1 / (L0 + L1)]

    Args:
        anomaly_score: The continuous anomaly score in [0.0, 1.0].
        mu_clean: Mean score for benign conditions.
        sigma_clean: Standard deviation for benign conditions.
        mu_attack: Mean score for compromised conditions.
        sigma_attack: Standard deviation for compromised conditions.

    Returns:
        np.ndarray: Soft evidence vector of shape (2,) representing [P(y|X=0), P(y|X=1)].
    """
    # Evaluate probability densities using scipy.stats.norm.pdf
    l_clean = norm.pdf(anomaly_score, loc=mu_clean, scale=sigma_clean)
    l_attack = norm.pdf(anomaly_score, loc=mu_attack, scale=sigma_attack)

    denom = l_clean + l_attack + 1e-15
    soft_evidence = np.array([l_clean / denom, l_attack / denom], dtype=np.float64)

    return soft_evidence


# -----------------------------------------------------------------------------
# 4. Multi-Stage Virtual Evidence Synthesizer
# -----------------------------------------------------------------------------

def generate_stream_evidence(
    raw_sample: Dict[str, float],
    stats: Dict[str, Dict[str, Tuple[float, float]]],
    active_stage: str = "InitialAccess",
) -> Dict[str, np.ndarray]:
    """Generates soft evidence vectors across all MITRE stages for a telemetry event.

    For stages with active telemetry, evaluates the continuous ML anomaly likelihood.
    For unmonitored or dormant stages without active alert triggers, returns neutral
    uninformative likelihoods [0.5, 0.5] so state persistence is governed by the DBN dynamics.

    Args:
        raw_sample: Telemetry features ('dur', 'sbytes', 'dbytes', 'spkts').
        stats: Fitted baseline distributions.
        active_stage: Which MITRE stage the current telemetry is attributed to.

    Returns:
        Dict[str, np.ndarray]: Mapping from stage name to soft evidence array [P(y|0), P(y|1)].
    """
    stages = ["InitialAccess", "PrivilegeEscalation", "LateralMovement", "Exfiltration"]
    evidence_dict = {}

    score = score_telemetry_anomaly(raw_sample, stats)

    for stage in stages:
        if stage == active_stage:
            # Active stage receives the computed soft evidence from sensor
            evidence_dict[stage] = compute_likelihood_ratio_evidence(score)
        else:
            # Unobserved stages: Neutral uninformative likelihood ratio (does not distort belief)
            evidence_dict[stage] = np.array([0.5, 0.5], dtype=np.float64)

    return evidence_dict
