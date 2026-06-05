"""
brain_data.py — Resource module for the "A Map of You" lecture activity.

This module simulates brain connectivity data for the classifier activity.
Students do not need to read or modify this file; it is imported by
analysis.py to provide a ready-to-use dataset.

The simulation is grounded in Beaty et al. (2018), PNAS: creative thinking
is associated with stronger functional connectivity between the Default
Mode, Frontoparietal, and Salience networks. The "high creativity" group
in our simulated data has this signature built in.
"""

import numpy as np

# Fixed random seed so every student in the classroom sees identical numbers
RNG = np.random.default_rng(seed=42)

# 15 brain regions, each labelled with the functional network it belongs to.
REGIONS = [
    # Default Mode Network — daydreaming, self-reflection
    ("mPFC",       "DMN"),
    ("PCC",        "DMN"),
    ("L_Angular",  "DMN"),
    ("R_Angular",  "DMN"),
    # Frontoparietal Network — cognitive control, working memory
    ("L_DLPFC",    "FPN"),
    ("R_DLPFC",    "FPN"),
    ("PPC",        "FPN"),
    # Salience Network — attention switching
    ("ACC",        "SAL"),
    ("L_Insula",   "SAL"),
    ("R_Insula",   "SAL"),
    # Visual Network — sensory processing
    ("V1",         "VIS"),
    ("V2",         "VIS"),
    ("V4",         "VIS"),
    # Motor Network — movement
    ("L_Motor",    "MOT"),
    ("R_Motor",    "MOT"),
]
NAMES     = [r[0] for r in REGIONS]
NETWORKS  = [r[1] for r in REGIONS]
N_REGIONS = len(REGIONS)


def _generate_subject(group: str) -> np.ndarray:
    """Generate one subject's 15x15 functional connectivity matrix."""
    # Noisy baseline — real fMRI is noisy, with substantial individual variation
    matrix = RNG.normal(loc=0.05, scale=0.25, size=(N_REGIONS, N_REGIONS))

    # Strong within-network connectivity (the same in both groups)
    for i in range(N_REGIONS):
        for j in range(N_REGIONS):
            if i != j and NETWORKS[i] == NETWORKS[j]:
                matrix[i, j] += RNG.normal(loc=0.50, scale=0.20)

    # Cross-network connectivity among cognitive networks: the GROUP DIFFERENCE.
    # High-creativity subjects have stronger DMN-FPN-SAL coupling, matching
    # the Beaty et al. (2018) finding. The effect size is small relative to
    # individual variation — just as in real neuroscience data.
    cognitive_networks = {"DMN", "FPN", "SAL"}
    for i in range(N_REGIONS):
        for j in range(N_REGIONS):
            if i != j and NETWORKS[i] != NETWORKS[j]:
                if NETWORKS[i] in cognitive_networks and NETWORKS[j] in cognitive_networks:
                    if group == "high_creativity":
                        matrix[i, j] += RNG.normal(loc=0.08, scale=0.22)
                    else:  # low_creativity
                        matrix[i, j] += RNG.normal(loc=0.00, scale=0.22)

    # Connectivity is undirected, so A↔B equals B↔A — symmetrize.
    matrix = (matrix + matrix.T) / 2
    # A region's connectivity to itself is not meaningful.
    np.fill_diagonal(matrix, 0)
    return np.clip(matrix, -1.0, 1.0)


def load_brain_dataset(n_per_group: int = 50):
    """
    Build a dataset of brain connectivity matrices and creativity labels.

    Parameters
    ----------
    n_per_group : int
        Number of subjects to generate per creativity group.

    Returns
    -------
    matrices : np.ndarray of shape (2 * n_per_group, 15, 15)
        One functional connectivity matrix per subject.
    labels : np.ndarray of shape (2 * n_per_group,)
        1 = high creativity, 0 = low creativity.
    """
    matrices, labels = [], []
    for _ in range(n_per_group):
        matrices.append(_generate_subject("high_creativity"))
        labels.append(1)
        matrices.append(_generate_subject("low_creativity"))
        labels.append(0)
    return np.array(matrices), np.array(labels)
