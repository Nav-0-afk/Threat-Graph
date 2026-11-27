"""Module 1: Topology and Data Ingestion.

This module constructs the MITRE ATT&CK Directed Acyclic Graph (DAG) for multi-stage
cyber-attack path modeling and provides data parsers for the CISA Known Exploited
Vulnerabilities (KEV) and UNSW-NB15 datasets.

Authors: Karthikeya Kosuri, U Navaneeth, G Surya Tejesh
Institution: Amrita Vishwa Vidyapeetham
Course: 22AIE301 (Probabilistic Reasoning)
"""

import json
import os
import re
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd


# -----------------------------------------------------------------------------
# 1. MITRE ATT&CK DAG Definition
# -----------------------------------------------------------------------------

def build_mitre_dag() -> nx.DiGraph:
    """Constructs a Directed Acyclic Graph (DAG) mapping to the MITRE ATT&CK framework.

    The DAG maps the progression of a multi-stage Advanced Persistent Threat (APT)
    through four canonical tactics:
        Initial Access (TA0001) -> Privilege Escalation (TA0004) ->
        Lateral Movement (TA0008) -> Exfiltration (TA0010)

    Returns:
        nx.DiGraph: A NetworkX directed acyclic graph with tactic metadata.
    """
    dag = nx.DiGraph()

    # Define MITRE ATT&CK nodes with rich tactical metadata
    stages = [
        (
            "InitialAccess",
            {
                "tactic_id": "TA0001",
                "name": "Initial Access",
                "techniques": ["T1190: Exploit Public-Facing Application", "T1566: Phishing"],
                "description": "Techniques that use various entry vectors to gain a foothold.",
            },
        ),
        (
            "PrivilegeEscalation",
            {
                "tactic_id": "TA0004",
                "name": "Privilege Escalation",
                "techniques": ["T1068: Exploitation for Privilege Escalation"],
                "description": "Techniques that enable adversaries to gain higher-level permissions.",
            },
        ),
        (
            "LateralMovement",
            {
                "tactic_id": "TA0008",
                "name": "Lateral Movement",
                "techniques": ["T1210: Exploitation of Remote Services", "T1021: Remote Services"],
                "description": "Techniques to extend access across internal network nodes.",
            },
        ),
        (
            "Exfiltration",
            {
                "tactic_id": "TA0010",
                "name": "Exfiltration",
                "techniques": ["T1048: Exfiltration Over Alternative Protocol", "T1041: Exfiltration Over C2"],
                "description": "Techniques used to steal and package critical data out of the network.",
            },
        ),
    ]

    for node_name, attrs in stages:
        dag.add_node(node_name, **attrs)

    # Multi-stage kill-chain causal dependencies
    dag.add_edge("InitialAccess", "PrivilegeEscalation")
    dag.add_edge("PrivilegeEscalation", "LateralMovement")
    dag.add_edge("LateralMovement", "Exfiltration")

    assert nx.is_directed_acyclic_graph(dag), "MITRE graph must be strictly acyclic."
    return dag


def build_2tbn_dag() -> Tuple[nx.DiGraph, List[Tuple[str, str]], List[Tuple[str, str]]]:
    """Generates the topological edges for a 2-Time-Slice Bayesian Network (2TBN).

    Returns:
        Tuple containing:
            - nx.DiGraph: The unrolled 2-time-slice DAG (T0 and T1).
            - List[Tuple[str, str]]: Intra-slice edges within T0 and T1.
            - List[Tuple[str, str]]: Inter-slice temporal transition edges (T0 -> T1).
    """
    stages = ["InitialAccess", "PrivilegeEscalation", "LateralMovement", "Exfiltration"]
    dag_2tbn = nx.DiGraph()

    intra_edges = []
    # Intra-slice causal chains
    for t in ["T0", "T1"]:
        intra_edges.extend([
            (f"InitialAccess_{t}", f"PrivilegeEscalation_{t}"),
            (f"PrivilegeEscalation_{t}", f"LateralMovement_{t}"),
            (f"LateralMovement_{t}", f"Exfiltration_{t}"),
        ])

    # Inter-slice temporal Markov edges (State persistence & lateral propagation)
    inter_edges = [
        (f"{s}_T0", f"{s}_T1") for s in stages
    ]

    dag_2tbn.add_edges_from(intra_edges)
    dag_2tbn.add_edges_from(inter_edges)

    assert nx.is_directed_acyclic_graph(dag_2tbn), "2TBN graph must remain acyclic."
    return dag_2tbn, intra_edges, inter_edges


# -----------------------------------------------------------------------------
# 2. CISA Known Exploited Vulnerabilities (KEV) Parser
# -----------------------------------------------------------------------------

# Standard CVSS v3.1 Metric Weights (NVD / FIRST Specification)
CVSS_WEIGHTS = {
    "AV": {"NETWORK": 0.85, "ADJACENT": 0.62, "LOCAL": 0.55, "PHYSICAL": 0.20},
    "AC": {"LOW": 0.77, "HIGH": 0.44},
    "PR": {"NONE": 0.85, "LOW": 0.62, "HIGH": 0.27},
    "UI": {"NONE": 0.85, "REQUIRED": 0.62},
}


def compute_cvss_exploitability(av: str, ac: str, pr: str, ui: str) -> float:
    """Calculates the standard CVSS v3.1 Exploitability sub-score.

    Formula:
        Exploitability = 8.22 * AV * AC * PR * UI

    Args:
        av: Attack Vector ('NETWORK', 'ADJACENT', 'LOCAL', 'PHYSICAL').
        ac: Attack Complexity ('LOW', 'HIGH').
        pr: Privileges Required ('NONE', 'LOW', 'HIGH').
        ui: User Interaction ('NONE', 'REQUIRED').

    Returns:
        float: Exploitability sub-score bounded in [0.0, 3.89].
    """
    w_av = CVSS_WEIGHTS["AV"].get(av.upper(), 0.85)
    w_ac = CVSS_WEIGHTS["AC"].get(ac.upper(), 0.77)
    w_pr = CVSS_WEIGHTS["PR"].get(pr.upper(), 0.85)
    w_ui = CVSS_WEIGHTS["UI"].get(ui.upper(), 0.85)
    return round(8.22 * w_av * w_ac * w_pr * w_ui, 2)


def load_or_simulate_cisa_kev(filepath: Optional[str] = None, n_samples: int = 100) -> pd.DataFrame:
    """Parses real CISA KEV JSON data or generates a representative dataset.

    Extracts CVE metadata and computes the CVSS v3.1 Exploitability sub-scores,
    mapping vulnerabilities directly into MITRE ATT&CK stages.

    Args:
        filepath: Path to the local `cisa_kev.json` file.
        n_samples: Number of entries to parse or simulate.

    Returns:
        pd.DataFrame: Structured vulnerability records with CVSS metrics and stage tags.
    """
    records = []

    if filepath and os.path.exists(filepath):
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            vulns = data.get("vulnerabilities", [])[:n_samples]

            for item in vulns:
                desc = item.get("shortDescription", "").lower()
                cwe_list = item.get("cwes", [])

                # Heuristic mapping to MITRE ATT&CK stages based on vulnerability descriptions
                if any(k in desc for k in ["remote code", "authentication", "vpn", "bypass", "gateway"]):
                    stage = "InitialAccess"
                    av, ac, pr, ui = "NETWORK", "LOW", "NONE", "NONE"
                elif any(k in desc for k in ["privilege", "elevation", "kernel", "overflow"]):
                    stage = "PrivilegeEscalation"
                    av, ac, pr, ui = "LOCAL", "LOW", "LOW", "NONE"
                elif any(k in desc for k in ["lateral", "smb", "rpc", "active directory", "service"]):
                    stage = "LateralMovement"
                    av, ac, pr, ui = "NETWORK", "LOW", "LOW", "NONE"
                elif any(k in desc for k in ["exfiltration", "disclosure", "leak", "sensitive"]):
                    stage = "Exfiltration"
                    av, ac, pr, ui = "NETWORK", "LOW", "LOW", "REQUIRED"
                else:
                    stage = "InitialAccess"
                    av, ac, pr, ui = "NETWORK", "LOW", "NONE", "NONE"

                exploitability = compute_cvss_exploitability(av, ac, pr, ui)

                records.append({
                    "cve_id": item.get("cveID", "CVE-UNKNOWN"),
                    "stage": stage,
                    "vendor": item.get("vendorProject", "Generic"),
                    "product": item.get("product", "Generic"),
                    "av": av,
                    "ac": ac,
                    "pr": pr,
                    "ui": ui,
                    "exploitability_score": exploitability,
                })
        except Exception:
            records = []

    # Fallback simulation if file is not found or parsing fails
    if not records:
        np.random.seed(42)
        stages = ["InitialAccess", "PrivilegeEscalation", "LateralMovement", "Exfiltration"]
        for i in range(n_samples):
            stage = stages[i % 4]
            av = np.random.choice(["NETWORK", "ADJACENT", "LOCAL"], p=[0.7, 0.2, 0.1])
            ac = np.random.choice(["LOW", "HIGH"], p=[0.8, 0.2])
            pr = np.random.choice(["NONE", "LOW", "HIGH"], p=[0.6, 0.3, 0.1])
            ui = np.random.choice(["NONE", "REQUIRED"], p=[0.75, 0.25])
            records.append({
                "cve_id": f"CVE-2025-{10000 + i}",
                "stage": stage,
                "vendor": "EnterpriseVendor",
                "product": "CoreService",
                "av": av,
                "ac": ac,
                "pr": pr,
                "ui": ui,
                "exploitability_score": compute_cvss_exploitability(av, ac, pr, ui),
            })

    return pd.DataFrame(records)


# -----------------------------------------------------------------------------
# 3. UNSW-NB15 Continuous Telemetry Parser
# -----------------------------------------------------------------------------

def load_or_simulate_unsw_nb15(filepath: Optional[str] = None, n_samples: int = 600) -> pd.DataFrame:
    """Parses UNSW-NB15 dataset or generates continuous telemetry features.

    Features extracted:
        - dur: Record total duration (seconds)
        - sbytes: Source to destination transaction bytes
        - dbytes: Destination to source transaction bytes
        - spkts: Source to destination packet count
        - sloss: Source packets retransmitted/dropped

    Args:
        filepath: Path to `unsw_train.csv`.
        n_samples: Number of rows to return.

    Returns:
        pd.DataFrame: Continuous telemetry labeled with Normal (0) or Attack (1).
    """
    if filepath and os.path.exists(filepath):
        try:
            df = pd.read_csv(filepath, nrows=n_samples)
            df.columns = df.columns.str.strip().str.lower()
            required_cols = ["dur", "sbytes", "dbytes", "spkts", "sloss", "label"]
            if all(col in df.columns for col in required_cols):
                return df[required_cols].rename(columns={"label": "is_attack"})
        except Exception:
            pass

    # Realistic statistical simulation anchored in UNSW-NB15 benchmarks
    np.random.seed(42)
    n_normal = n_samples // 2
    n_attack = n_samples - n_normal

    # Normal traffic: Low duration, moderate symmetrical byte volume, zero loss
    normal_data = {
        "dur": np.random.exponential(scale=0.15, size=n_normal),
        "sbytes": np.random.lognormal(mean=6.5, sigma=0.8, size=n_normal),
        "dbytes": np.random.lognormal(mean=7.0, sigma=0.9, size=n_normal),
        "spkts": np.random.poisson(lam=12, size=n_normal),
        "sloss": np.random.poisson(lam=0.2, size=n_normal),
        "is_attack": np.zeros(n_normal, dtype=int),
    }

    # Attack traffic: High duration, asymmetric burst bytes, packet loss
    attack_data = {
        "dur": np.random.exponential(scale=1.8, size=n_attack),
        "sbytes": np.random.lognormal(mean=9.5, sigma=1.4, size=n_attack),
        "dbytes": np.random.lognormal(mean=5.2, sigma=1.2, size=n_attack),
        "spkts": np.random.poisson(lam=48, size=n_attack),
        "sloss": np.random.poisson(lam=4.5, size=n_attack),
        "is_attack": np.ones(n_attack, dtype=int),
    }

    df_normal = pd.DataFrame(normal_data)
    df_attack = pd.DataFrame(attack_data)
    df_all = pd.concat([df_normal, df_attack], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)
    return df_all
