"""Module 2: Time-to-Compromise (TTC) and Dynamic CPT Generation Engine.

This module models vulnerability exploitation as a continuous-time stochastic process.
It extracts CVSS Exploitability sub-scores from CISA KEV, calculates continuous
hazard rates (lambda), and dynamically populates 2-Time-Slice Conditional Probability
Tables (CPTs) via the exponential distribution:
    P(Compromise) = 1 - exp(-lambda * delta_t)

Authors: Karthikeya Kosuri, U Navaneeth, G Surya Tejesh
Institution: Amrita Vishwa Vidyapeetham
Course: 22AIE301 (Probabilistic Reasoning)
"""

from typing import Dict, List, Tuple
import numpy as np
import pandas as pd
from pgmpy.factors.discrete import TabularCPD


# -----------------------------------------------------------------------------
# 1. Continuous Hazard Rate & Exponential Probability Computation
# -----------------------------------------------------------------------------

def compute_hazard_rate(
    exploitability_score: float,
    tau_ref: float = 3600.0,
    min_rate: float = 1e-5,
) -> float:
    """Computes the continuous hazard rate (lambda) from a CVSS Exploitability sub-score.

    The continuous hazard rate represents the transition intensity (rate of exploit
    success per second) under an exponential dwell-time distribution.

    Args:
        exploitability_score: CVSS v3.1 Exploitability metric bounded in [0.0, 3.89].
        tau_ref: Reference duration in seconds (default: 3600s = 1 hour).
        min_rate: Non-zero lower floor to avoid mathematical degeneracy.

    Returns:
        float: Continuous hazard rate lambda in units of events / second.
    """
    # Max possible CVSS v3.1 exploitability is 8.22 * 0.85 * 0.77 * 0.85 * 0.85 ~= 3.89
    normalized_score = max(0.0, min(exploitability_score, 3.89)) / 3.89
    lam = (normalized_score / tau_ref)
    return float(max(lam, min_rate))


def compute_transition_probability(hazard_rate: float, delta_t: float) -> float:
    """Calculates the discrete time-slice compromise probability.

    Formula:
        P(Compromise in delta_t | Attempted) = 1.0 - exp(-lambda * delta_t)

    Args:
        hazard_rate: The continuous hazard rate lambda (events/second).
        delta_t: Observation time slice window in seconds.

    Returns:
        float: Probability of compromise in interval [t, t + delta_t].
    """
    prob = 1.0 - np.exp(-hazard_rate * delta_t)
    return float(np.clip(prob, 1e-4, 0.999))


# -----------------------------------------------------------------------------
# 2. Stage-Specific Parameter Extraction from CISA KEV Data
# -----------------------------------------------------------------------------

def extract_stage_parameters(
    cisa_df: pd.DataFrame,
    delta_t: float = 300.0,
) -> Dict[str, Dict[str, float]]:
    """Extracts mean CVSS Exploitability and derives transition parameters per MITRE stage.

    Args:
        cisa_df: DataFrame parsed from CISA KEV containing 'stage' and 'exploitability_score'.
        delta_t: Discrete inspection interval in seconds (default: 300s = 5 minutes).

    Returns:
        Dict[str, Dict[str, float]]: Stage metadata, hazard rate, and transition probabilities.
    """
    stages = ["InitialAccess", "PrivilegeEscalation", "LateralMovement", "Exfiltration"]
    stage_params = {}

    for stage in stages:
        subset = cisa_df[cisa_df["stage"] == stage]
        if not subset.empty:
            mean_score = float(subset["exploitability_score"].mean())
        else:
            mean_score = 2.5  # Fallback default score

        lam = compute_hazard_rate(mean_score, tau_ref=3600.0)
        p_comp = compute_transition_probability(lam, delta_t)

        # Baseline parameters:
        # p_persist: Probability an adversary retains access once gained (95%)
        # p_spontaneous: Baseline noise compromise without parent (0.5%)
        stage_params[stage] = {
            "mean_exploitability": mean_score,
            "hazard_rate": lam,
            "p_compromise_given_parent": p_comp,
            "p_persist": 0.95,
            "p_spontaneous": 0.005,
        }

    return stage_params


# -----------------------------------------------------------------------------
# 3. pgmpy TabularCPD Generation for 2TBN
# -----------------------------------------------------------------------------

def generate_2tbn_cpds(
    stage_params: Dict[str, Dict[str, float]],
) -> List[TabularCPD]:
    """Builds valid pgmpy TabularCPD objects for unrolled 2-Time-Slice Dynamic Bayesian Networks.

    Args:
        stage_params: Dictionary of stage parameters from `extract_stage_parameters`.

    Returns:
        List[TabularCPD]: pgmpy CPD objects for T0 and T1 nodes.
    """
    cpds = []

    # --- Time Slice 0 (T0 Initial Priors) ---
    p_ia_init = stage_params["InitialAccess"]["p_compromise_given_parent"] * 0.5
    cpds.append(TabularCPD("InitialAccess_T0", 2, [[1.0 - p_ia_init], [p_ia_init]]))

    # Privilege Escalation at T0 depends on Initial Access at T0
    p_pe = stage_params["PrivilegeEscalation"]["p_compromise_given_parent"]
    cpds.append(TabularCPD(
        "PrivilegeEscalation_T0", 2,
        [[0.99, 1.0 - p_pe],
         [0.01, p_pe]],
        evidence=["InitialAccess_T0"], evidence_card=[2]
    ))

    # Lateral Movement at T0 depends on Privilege Escalation at T0
    p_lm = stage_params["LateralMovement"]["p_compromise_given_parent"]
    cpds.append(TabularCPD(
        "LateralMovement_T0", 2,
        [[0.99, 1.0 - p_lm],
         [0.01, p_lm]],
        evidence=["PrivilegeEscalation_T0"], evidence_card=[2]
    ))

    # Exfiltration at T0 depends on Lateral Movement at T0
    p_ex = stage_params["Exfiltration"]["p_compromise_given_parent"]
    cpds.append(TabularCPD(
        "Exfiltration_T0", 2,
        [[0.99, 1.0 - p_ex],
         [0.01, p_ex]],
        evidence=["LateralMovement_T0"], evidence_card=[2]
    ))

    # --- Time Slice 1 (T1 Cross-Time Transition Models) ---
    # Initial Access at T1 depends on Initial Access at T0
    p_ia_persist = stage_params["InitialAccess"]["p_persist"]
    p_ia_new = stage_params["InitialAccess"]["p_compromise_given_parent"]
    cpds.append(TabularCPD(
        "InitialAccess_T1", 2,
        [[1.0 - p_ia_new, 1.0 - p_ia_persist],
         [p_ia_new,       p_ia_persist]],
        evidence=["InitialAccess_T0"], evidence_card=[2]
    ))

    # Privilege Escalation at T1 depends on (PE_T0, IA_T1)
    # Evidence order: [PE_T0, IA_T1] -> combinations: (0,0), (0,1), (1,0), (1,1)
    p_pe_persist = stage_params["PrivilegeEscalation"]["p_persist"]
    cpds.append(TabularCPD(
        "PrivilegeEscalation_T1", 2,
        [[0.99, 1.0 - p_pe, 1.0 - p_pe_persist, 1.0 - p_pe_persist],
         [0.01, p_pe,       p_pe_persist,       p_pe_persist]],
        evidence=["PrivilegeEscalation_T0", "InitialAccess_T1"], evidence_card=[2, 2]
    ))

    # Lateral Movement at T1 depends on (LM_T0, PE_T1)
    p_lm_persist = stage_params["LateralMovement"]["p_persist"]
    cpds.append(TabularCPD(
        "LateralMovement_T1", 2,
        [[0.99, 1.0 - p_lm, 1.0 - p_lm_persist, 1.0 - p_lm_persist],
         [0.01, p_lm,       p_lm_persist,       p_lm_persist]],
        evidence=["LateralMovement_T0", "PrivilegeEscalation_T1"], evidence_card=[2, 2]
    ))

    # Exfiltration at T1 depends on (EX_T0, LM_T1)
    p_ex_persist = stage_params["Exfiltration"]["p_persist"]
    cpds.append(TabularCPD(
        "Exfiltration_T1", 2,
        [[0.99, 1.0 - p_ex, 1.0 - p_ex_persist, 1.0 - p_ex_persist],
         [0.01, p_ex,       p_ex_persist,       p_ex_persist]],
        evidence=["Exfiltration_T0", "LateralMovement_T1"], evidence_card=[2, 2]
    ))

    return cpds


# -----------------------------------------------------------------------------
# 4. Joint Transition Matrix Generation (For Exact & Boyen-Koller Filters)
# -----------------------------------------------------------------------------

def build_full_transition_matrix(
    stage_params: Dict[str, Dict[str, float]],
) -> Tuple[np.ndarray, List[str], List[Tuple[int, ...]]]:
    """Constructs the exact 16x16 Markov state transition matrix P(X_t | X_{t-1}).

    For N=4 binary stages:
        State vector x = (IA, PE, LM, EX) in {0, 1}^4 -> 16 discrete states.

    The transition matrix T satisfies:
        T[j, i] = P(X_t = s_j | X_{t-1} = s_i)
        sum_j T[j, i] = 1.0 for all columns i.

    Args:
        stage_params: Extracted parameters per stage.

    Returns:
        Tuple containing:
            - np.ndarray: Shape (16, 16) transition matrix.
            - List[str]: Stage names in canonical order.
            - List[Tuple[int, ...]]: Ordered state configurations.
    """
    stages = ["InitialAccess", "PrivilegeEscalation", "LateralMovement", "Exfiltration"]
    num_stages = len(stages)
    num_states = 1 << num_stages  # 16 states

    # Generate all 16 state tuples: (0,0,0,0) to (1,1,1,1)
    states = [
        tuple((i >> (num_stages - 1 - k)) & 1 for k in range(num_stages))
        for i in range(num_states)
    ]

    T = np.zeros((num_states, num_states), dtype=np.float64)

    for i, prev_state in enumerate(states):
        # prev_state = (ia_prev, pe_prev, lm_prev, ex_prev)
        ia_p, pe_p, lm_p, ex_p = prev_state

        for j, curr_state in enumerate(states):
            ia_c, pe_c, lm_c, ex_c = curr_state

            # 1. Initial Access Transition: P(IA_t | IA_{t-1})
            p_ia_persist = stage_params["InitialAccess"]["p_persist"]
            p_ia_comp = stage_params["InitialAccess"]["p_compromise_given_parent"]
            if ia_p == 1:
                p_ia = p_ia_persist if ia_c == 1 else (1.0 - p_ia_persist)
            else:
                p_ia = p_ia_comp if ia_c == 1 else (1.0 - p_ia_comp)

            # 2. Privilege Escalation Transition: P(PE_t | PE_{t-1}, IA_t)
            p_pe_persist = stage_params["PrivilegeEscalation"]["p_persist"]
            p_pe_comp = stage_params["PrivilegeEscalation"]["p_compromise_given_parent"]
            if pe_p == 1:
                p_pe = p_pe_persist if pe_c == 1 else (1.0 - p_pe_persist)
            else:
                trans_prob = p_pe_comp if ia_c == 1 else stage_params["PrivilegeEscalation"]["p_spontaneous"]
                p_pe = trans_prob if pe_c == 1 else (1.0 - trans_prob)

            # 3. Lateral Movement Transition: P(LM_t | LM_{t-1}, PE_t)
            p_lm_persist = stage_params["LateralMovement"]["p_persist"]
            p_lm_comp = stage_params["LateralMovement"]["p_compromise_given_parent"]
            if lm_p == 1:
                p_lm = p_lm_persist if lm_c == 1 else (1.0 - p_lm_persist)
            else:
                trans_prob = p_lm_comp if pe_c == 1 else stage_params["LateralMovement"]["p_spontaneous"]
                p_lm = trans_prob if lm_c == 1 else (1.0 - trans_prob)

            # 4. Exfiltration Transition: P(EX_t | EX_{t-1}, LM_t)
            p_ex_persist = stage_params["Exfiltration"]["p_persist"]
            p_ex_comp = stage_params["Exfiltration"]["p_compromise_given_parent"]
            if ex_p == 1:
                p_ex = p_ex_persist if ex_c == 1 else (1.0 - p_ex_persist)
            else:
                trans_prob = p_ex_comp if lm_c == 1 else stage_params["Exfiltration"]["p_spontaneous"]
                p_ex = trans_prob if ex_c == 1 else (1.0 - trans_prob)

            # Total joint transition probability (independent conditional factors)
            T[j, i] = p_ia * p_pe * p_lm * p_ex

    # Column normalization check (stochastic matrix verification)
    col_sums = T.sum(axis=0)
    assert np.allclose(col_sums, 1.0), "Transition matrix columns must sum to 1.0."

    return T, stages, states
