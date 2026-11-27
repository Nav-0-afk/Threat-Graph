"""Module 4: Boyen-Koller (BK) Approximate Inference & KL Divergence Engine.

This module implements the Boyen-Koller (BK) approximate inference algorithm for
Dynamic Bayesian Networks (DBNs). It partitions the multi-stage cyber-threat belief
state into independent factored clusters, preventing the exponential state-space
explosion over arbitrary time horizons T. It computes the Kullback-Leibler (KL)
Divergence at each time slice to quantify information loss against the exact joint distribution.

Reference:
    Boyen, X., & Koller, D. (1998). "Tractable Inference for Complex Stochastic Processes."
    Uncertainty in Artificial Intelligence (UAI).

Authors: Karthikeya Kosuri, U Navaneeth, G Surya Tejesh
Institution: Amrita Vishwa Vidyapeetham
Course: 22AIE301 (Probabilistic Reasoning)
"""

from typing import Dict, List, Optional, Tuple
import numpy as np


# -----------------------------------------------------------------------------
# 1. Kullback-Leibler (KL) Divergence
# -----------------------------------------------------------------------------

def compute_kl_divergence(
    p_exact: np.ndarray,
    p_approx: np.ndarray,
    epsilon: float = 1e-15,
) -> float:
    """Calculates the Kullback-Leibler (KL) Divergence: D_KL(P_exact || P_approx).

    Measures the relative entropy (information loss) in bits incurred by the
    factored Boyen-Koller approximation relative to the true exact joint distribution:
        D_KL(P || Q) = sum_{x} P(x) * log2( (P(x) + eps) / (Q(x) + eps) )

    Properties:
        - D_KL(P || Q) >= 0 (Gibbs' Inequality)
        - D_KL(P || Q) == 0 if and only if P == Q

    Args:
        p_exact: Exact joint probability distribution vector (sum == 1.0).
        p_approx: Approximated (Boyen-Koller) joint probability vector (sum == 1.0).
        epsilon: Small numerical regularizer to prevent division by zero or log(0).

    Returns:
        float: Relative entropy in bits (non-negative).
    """
    p_norm = np.clip(p_exact, 0.0, 1.0)
    p_norm = p_norm / np.sum(p_norm)

    q_norm = np.clip(p_approx, 0.0, 1.0)
    q_norm = q_norm / np.sum(q_norm)

    # Strictly mask indices where P(x) is essentially zero (0 * log(0) = 0)
    mask = p_norm > epsilon
    ratio = (p_norm[mask] + epsilon) / (q_norm[mask] + epsilon)
    kl_bits = float(np.sum(p_norm[mask] * np.log2(ratio)))

    return max(0.0, kl_bits)


# -----------------------------------------------------------------------------
# 2. Boyen-Koller Approximate Inference Engine
# -----------------------------------------------------------------------------

class BoyenKollerInferenceEngine:
    """Implements the Boyen-Koller (BK) factored approximate inference algorithm for DBNs.

    Attributes:
        stages: Ordered list of variable names.
        num_stages: Total number of variables (N).
        states: Exhaustive enumeration of the 2^N state configurations.
        clusters: Disjoint variable index partitions C_1, C_2, ... C_K.
        transition_matrix: Transition matrix T of shape (2^N, 2^N).
        cluster_marginals: Dictionary storing factored marginal distributions per cluster.
    """

    def __init__(
        self,
        stages: List[str],
        transition_matrix: np.ndarray,
        clusters: Optional[List[List[str]]] = None,
    ):
        """Initializes the Boyen-Koller inference engine.

        Args:
            stages: List of variable stage names, e.g. ['InitialAccess', ...].
            transition_matrix: Exact joint transition matrix T [shape: (2^N, 2^N)].
            clusters: List of clusters grouping variables together.
                Default: Pairwise clusters [['InitialAccess', 'PrivilegeEscalation'],
                                           ['LateralMovement', 'Exfiltration']].
        """
        self.stages = stages
        self.num_stages = len(stages)
        self.num_states = 1 << self.num_stages
        self.transition_matrix = transition_matrix

        # Generate canonical binary states: (0,0,0,0) to (1,1,1,1)
        self.states: List[Tuple[int, ...]] = [
            tuple((i >> (self.num_stages - 1 - k)) & 1 for k in range(self.num_stages))
            for i in range(self.num_states)
        ]

        # Stage name to index mapping
        self.stage_to_idx = {name: idx for idx, name in enumerate(stages)}

        # Default cluster partitioning: Pairwise factored clusters
        if clusters is None:
            clusters = [
                ["InitialAccess", "PrivilegeEscalation"],
                ["LateralMovement", "Exfiltration"],
            ]

        # Convert stage names in clusters to integer index lists
        self.cluster_indices: List[List[int]] = [
            [self.stage_to_idx[name] for name in c] for c in clusters
        ]

        # Validate that clusters form a disjoint partition of all variables
        flat_indices = [idx for c in self.cluster_indices for idx in c]
        assert sorted(flat_indices) == list(range(self.num_stages)), (
            "Clusters must form a valid partition covering all stages exactly once."
        )

        # Initialize cluster marginals with benign/uncompromised uniform-leaning priors
        self.cluster_marginals: List[Dict[Tuple[int, ...], float]] = []
        for c in self.cluster_indices:
            c_dim = len(c)
            c_states = [
                tuple((i >> (c_dim - 1 - k)) & 1 for k in range(c_dim))
                for i in range(1 << c_dim)
            ]
            # Prior: 90% clean state (all 0s), small uniform spread for other states
            c_dict = {}
            for s in c_states:
                c_dict[s] = 0.90 if all(v == 0 for v in s) else (0.10 / (len(c_states) - 1))
            self.cluster_marginals.append(c_dict)

    def get_factored_joint(self) -> np.ndarray:
        """Reconstructs the full joint distribution from the independent factored clusters.

        Formula:
            P_BK(X) = prod_{k=1}^K P(X_{C_k})

        Returns:
            np.ndarray: Factored probability distribution of shape (2^N,).
        """
        joint = np.zeros(self.num_states, dtype=np.float64)

        for i, state in enumerate(self.states):
            prob = 1.0
            for c_idx, c_vars in enumerate(self.cluster_indices):
                sub_state = tuple(state[v] for v in c_vars)
                prob *= self.cluster_marginals[c_idx][sub_state]
            joint[i] = prob

        # Ensure strict normalization
        return joint / np.sum(joint)

    def step(
        self,
        soft_evidence: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Executes one discrete time-step transition and update under Boyen-Koller.

        Algorithm:
            1. Form factored prior: P_{t-1}(X) = prod_k P(X_{C_k})
            2. Propagate through transition model: P_{t|t-1} = T * P_{t-1}
            3. Condition on soft evidence: P_tilde_t(X) proportional to P_{t|t-1} * prod_i P(y_i | x_i)
            4. Project onto factored family: For each cluster C_k, compute marginals
               P_{t, C_k} = sum_{X \\setminus C_k} P_tilde_t(X)
               and discard the full joint distribution!

        Args:
            soft_evidence: Dictionary mapping stage name to [P(y|0), P(y|1)].

        Returns:
            Tuple containing:
                - np.ndarray: The reconstructed factored joint distribution P_BK.
                - Dict[str, float]: Marginal posterior probabilities P(Stage=1).
        """
        # Step 1: Reconstruct factored prior
        p_prior = self.get_factored_joint()

        # Step 2: Propagate through the Markov transition model
        p_pred = self.transition_matrix @ p_prior

        # Step 3: Condition on soft/virtual evidence
        evidence_weights = np.zeros(self.num_states, dtype=np.float64)
        for i, state in enumerate(self.states):
            weight = 1.0
            for idx, stage_name in enumerate(self.stages):
                obs = soft_evidence.get(stage_name, np.array([0.5, 0.5]))
                stage_val = state[idx]
                weight *= obs[stage_val]
            evidence_weights[i] = weight

        p_unprojected = p_pred * evidence_weights
        total_mass = np.sum(p_unprojected)
        if total_mass > 0:
            p_unprojected /= total_mass
        else:
            p_unprojected = np.ones(self.num_states) / self.num_states

        # Step 4: Boyen-Koller Information Projection (Marginalize into factored clusters)
        new_cluster_marginals = []
        for c_vars in self.cluster_indices:
            c_dim = len(c_vars)
            c_states = [
                tuple((i >> (c_dim - 1 - k)) & 1 for k in range(c_dim))
                for i in range(1 << c_dim)
            ]
            c_marginal_dict = {}
            for u in c_states:
                # Sum out all variables not in cluster c_vars
                indices = [
                    idx for idx, s in enumerate(self.states)
                    if tuple(s[v] for v in c_vars) == u
                ]
                c_marginal_dict[u] = float(np.sum(p_unprojected[indices]))

            # Normalize cluster marginal
            denom = sum(c_marginal_dict.values())
            for u in c_marginal_dict:
                c_marginal_dict[u] /= denom

            new_cluster_marginals.append(c_marginal_dict)

        # Update the stored belief state (only factored clusters are retained)
        self.cluster_marginals = new_cluster_marginals

        # Reconstructed factored joint
        p_bk_joint = self.get_factored_joint()

        # Compute individual marginal risks for reporting
        marginals = {}
        for idx, stage_name in enumerate(self.stages):
            compromised_indices = [i for i, s in enumerate(self.states) if s[idx] == 1]
            marginals[stage_name] = float(np.sum(p_bk_joint[compromised_indices]))

        return p_bk_joint, marginals


# -----------------------------------------------------------------------------
# 3. Exact Dynamic Bayesian Network Filter (Ground Truth Baseline)
# -----------------------------------------------------------------------------

class ExactDBNFilter:
    """Maintains the full, unconstrained joint distribution over time for exact inference.

    Used as the mathematical ground truth to evaluate the KL Divergence error of the
    Boyen-Koller approximation.
    """

    def __init__(self, stages: List[str], transition_matrix: np.ndarray):
        """Initializes the exact filter.

        Args:
            stages: List of stage names.
            transition_matrix: Exact joint transition matrix T [shape: (2^N, 2^N)].
        """
        self.stages = stages
        self.num_stages = len(stages)
        self.num_states = 1 << self.num_stages
        self.transition_matrix = transition_matrix

        self.states = [
            tuple((i >> (self.num_stages - 1 - k)) & 1 for k in range(self.num_stages))
            for i in range(self.num_states)
        ]

        # Prior: 90% probability of complete clean state (0,0,0,0)
        self.p_joint = np.zeros(self.num_states, dtype=np.float64)
        self.p_joint[0] = 0.90
        remaining_mass = 0.10 / (self.num_states - 1)
        self.p_joint[1:] = remaining_mass

    def step(
        self,
        soft_evidence: Dict[str, np.ndarray],
    ) -> Tuple[np.ndarray, Dict[str, float]]:
        """Performs exact Bayesian filtering: Predict -> Update.

        Args:
            soft_evidence: Dictionary mapping stage name to [P(y|0), P(y|1)].

        Returns:
            Tuple containing:
                - np.ndarray: Exact joint posterior distribution P_exact.
                - Dict[str, float]: Marginal posterior probabilities P(Stage=1).
        """
        # Predict: P_{t|t-1} = T * P_{t-1}
        p_pred = self.transition_matrix @ self.p_joint

        # Update: P_t(X) proportional to P_{t|t-1}(X) * P(y_t | X)
        weights = np.zeros(self.num_states, dtype=np.float64)
        for i, state in enumerate(self.states):
            w = 1.0
            for idx, stage_name in enumerate(self.stages):
                obs = soft_evidence.get(stage_name, np.array([0.5, 0.5]))
                w *= obs[state[idx]]
            weights[i] = w

        p_updated = p_pred * weights
        total_mass = np.sum(p_updated)
        if total_mass > 0:
            self.p_joint = p_updated / total_mass
        else:
            self.p_joint = np.ones(self.num_states) / self.num_states

        # Extract marginals
        marginals = {}
        for idx, stage_name in enumerate(self.stages):
            compromised_indices = [i for i, s in enumerate(self.states) if s[idx] == 1]
            marginals[stage_name] = float(np.sum(self.p_joint[compromised_indices]))

        return self.p_joint, marginals
