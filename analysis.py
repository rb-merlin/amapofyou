"""
A Map of You — Brain Connectivity Classifier
=============================================

In this notebook, you will train a machine learning model to predict whether
a person scored high or low on a creativity test, using only their brain's
functional connectivity as input.

Each "subject" is represented by a 15x15 matrix showing how strongly different
brain regions communicate with each other. We have data from 100 subjects:
50 who scored high on a creativity assessment, and 50 who scored low.

The patterns hidden in this data are based on real published findings
(Beaty et al., 2018): creative thinking is associated with stronger
connections between the Default Mode Network (daydreaming), the
Frontoparietal Network (focused thinking), and the Salience Network
(which decides which of the two to engage).

Can our model find this pattern?
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import confusion_matrix

# Load our dataset from the resource module. You don't need to read
# brain_data.py — it just provides ready-to-use data.
from brain_data import load_brain_dataset, NAMES, NETWORKS, N_REGIONS


# ============================================================
# STEP 1 — Load the brain data
# ============================================================
# Each subject's brain is represented by a 15x15 connectivity matrix:
#
#   - Rows and columns each correspond to one of the 15 brain regions.
#   - The number at position [i, j] is the strength of the connection
#     between region i and region j. Values range from -1 to +1, and
#     larger absolute values mean a stronger connection.
#   - The matrix is symmetric: connection A->B is the same as B->A.
#   - The diagonal (where i == j) is zero — a region's connection with
#     itself is not meaningful.
#
# Each subject also gets a label:
#   1 = scored HIGH on the creativity assessment
#   0 = scored LOW on the creativity assessment

matrices, y = load_brain_dataset(n_per_group=50)  # 50 + 50 = 100 subjects total

print("STEP 1 — Loading the data")
print(f"   Total subjects: {len(y)}")
print(f"   High-creativity group: {(y == 1).sum()} subjects (label = 1)")
print(f"   Low-creativity group:  {(y == 0).sum()} subjects (label = 0)")
print(f"   Each subject's brain: a {matrices.shape[1]}x{matrices.shape[2]} matrix")


# ============================================================
# STEP 2 — Turn each brain matrix into a feature vector
# ============================================================
# A machine learning model wants a flat list of numbers per subject,
# not a 2D matrix. Our matrix is symmetric (connection A<->B equals B<->A),
# so we keep only the upper triangle: 15*14/2 = 105 unique connections.

upper_idx = np.triu_indices(N_REGIONS, k=1)
X = np.array([m[upper_idx] for m in matrices])

print(f"\nSTEP 2 — Feature extraction")
print(f"   Each subject becomes a list of {X.shape[1]} numbers")
print(f"   (their unique brain connections)")


# ============================================================
# STEP 3 — Split into training and test sets
# ============================================================
# We split our 100 subjects into two groups BEFORE training:
#
#   - The TRAINING set (70 subjects, 70%) is what the model learns from.
#   - The TEST set (30 subjects, 30%) is held back. The model will not
#     see these subjects until after training is complete.
#
# Why split at all? If we measured the model on the same subjects it
# learned from, we would be testing its memory, not its understanding.
# The test set tells us whether the model has found a real pattern that
# generalizes to people it has never seen.
#
# Two important options used here:
#   - random_state=42 fixes the random split so everyone in the class gets
#     the same training and test sets, and therefore identical results.
#   - stratify=y ensures both the training and test sets have the same
#     proportion of high- and low-creativity subjects. Without this, the
#     test set might end up unbalanced just by chance.
#
# The function returns four arrays: features for training, features for
# testing, labels for training, labels for testing.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.30, random_state=42, stratify=y
)

print(f"\nSTEP 3 — Train/test split")
print(f"   Training set: {len(y_train)} subjects (model learns from these)")
print(f"   Test set:     {len(y_test)} subjects (model has never seen these)")


# ============================================================
# STEP 4 — Train a classifier
# ============================================================
# Logistic regression is one of the simplest machine learning classifiers.
# It works in three conceptual stages:
#
#   1. Each input feature (here, each of the 105 brain connections) gets
#      its own WEIGHT. At the start of training, the weights are essentially
#      random and the model has no useful predictions.
#
#   2. TRAINING: model.fit(X_train, y_train) shows the model the training
#      subjects together with their true labels. The model adjusts its 105
#      weights, one small step at a time, to make its predictions on the
#      training set match the true labels as closely as possible.
#
#   3. PREDICTION: To classify a new subject, the model multiplies each of
#      that subject's 105 connection strengths by the corresponding weight,
#      adds the results together, and converts the sum into a probability
#      that the subject is in the "high creativity" group. If the probability
#      is above 50%, the model predicts 1 (high); otherwise 0 (low).
#
# After training, model.score(X, y) returns the model's ACCURACY: the
# fraction of subjects in (X, y) whose labels the model predicted correctly.

model = LogisticRegression(max_iter=2000, C=0.5)
model.fit(X_train, y_train)

train_accuracy = model.score(X_train, y_train)  # accuracy on data the model saw
test_accuracy  = model.score(X_test, y_test)    # accuracy on data it did NOT see

print(f"\nSTEP 4 — Training results")
print(f"   Training accuracy: {train_accuracy:.1%}  (on data the model saw)")
print(f"   Test accuracy:     {test_accuracy:.1%}  (on data it did NOT see)")
print(f"   Chance level:      50.0%  (anything above is real signal)")


# ============================================================
# STEP 5 — How robust is this result?
# ============================================================
# Cross-validation: split the data 5 different ways, train 5 different
# models, and see how stable the accuracy is across splits. If the
# accuracy varies wildly, we should not trust the single number above.

cv_scores = cross_val_score(model, X, y, cv=5)

print(f"\nSTEP 5 — Cross-validation")
print(f"   5-fold accuracy: {cv_scores.mean():.1%}  (+/- {cv_scores.std():.1%})")


# ============================================================
# STEP 6 — Where did the model get it wrong?
# ============================================================
# A single accuracy number tells us how often the model was right, but it
# doesn't tell us WHICH KIND of mistake the model tends to make. For that
# we use a CONFUSION MATRIX — a 2x2 grid that breaks the test results
# down into four categories:
#
#                        Predicted Low     Predicted High
#       Actual Low      | correct        | wrong         |
#       Actual High     | wrong          | correct       |
#
# Reading the matrix:
#   - Rows tell you the subject's TRUE creativity group.
#   - Columns tell you the group the MODEL PREDICTED.
#   - The two cells along the main diagonal (top-left and bottom-right)
#     count the subjects the model got right.
#   - The other two cells count the model's mistakes — and the kind of
#     mistake matters.
#
# For example, if the top-right cell is high, the model is too eager to
# label people as "high creativity." If the bottom-left cell is high,
# the model is too eager to label them "low creativity."

y_pred = model.predict(X_test)
cm = confusion_matrix(y_test, y_pred)

print(f"\nSTEP 6 — Confusion matrix (test set)")
print(f"                       Predicted Low   Predicted High")
print(f"      Actual Low           {cm[0,0]:>3}             {cm[0,1]:>3}")
print(f"      Actual High          {cm[1,0]:>3}             {cm[1,1]:>3}")


# ============================================================
# STEP 7 — What did the model learn?
# ============================================================
# The model assigned a weight to each of the 105 connections.
# Connections with the largest weights (positive or negative) are the ones
# that most influenced its predictions. POSITIVE weight = stronger in
# high-creativity subjects. NEGATIVE weight = stronger in low-creativity.

weights = model.coef_[0]
ranking = np.argsort(np.abs(weights))[::-1]

print(f"\nSTEP 7 — Most predictive brain connections")
print(f"   {'Region A':<12}{'Region B':<12}{'Weight':>10}   {'Network pair'}")
print(f"   " + "-" * 56)
for rank in ranking[:8]:
    i, j = upper_idx[0][rank], upper_idx[1][rank]
    net_pair = f"{NETWORKS[i]}-{NETWORKS[j]}"
    print(f"   {NAMES[i]:<12}{NAMES[j]:<12}{weights[rank]:>+10.2f}   {net_pair}")


# ------------------------------------------------------------
# Visualizing the connections
# ------------------------------------------------------------
# A picture tells the story better than a list of numbers. Below we
# draw the top 15 most predictive connections on a stylized brain
# layout, so the pattern the model learned is visible at a glance.
#
# In the figure:
#   - Each DOT is one brain region. Its COLOUR shows which network
#     it belongs to (DMN, FPN, SAL, VIS, or MOT).
#   - Each LINE is one predictive connection between two regions.
#   - A line's THICKNESS shows how strongly the model relied on that
#     connection: thicker = more influence on the prediction.
#   - A line's COLOUR shows direction: warm (red) for connections that
#     were stronger in high-creativity brains; cool (blue) for
#     connections stronger in low-creativity brains.
#
# Look for which networks the thickest lines connect — that is the
# pattern the model discovered.

NUM_TOP_CONNECTIONS = 15  # change this to show more or fewer

# Position of each region on a stylized 2D brain layout. These positions
# are just for display; they roughly match the brain figure from the
# beginning of the lecture so the two visualizations feel related.
LAYOUT = {
    "mPFC":      (0.22, 0.78),
    "PCC":       (0.75, 0.62),
    "L_Angular": (0.65, 0.42),
    "R_Angular": (0.70, 0.30),
    "L_DLPFC":   (0.18, 0.55),
    "R_DLPFC":   (0.25, 0.42),
    "PPC":       (0.62, 0.78),
    "ACC":       (0.32, 0.65),
    "L_Insula":  (0.35, 0.32),
    "R_Insula":  (0.42, 0.22),
    "V1":        (0.92, 0.45),
    "V2":        (0.88, 0.32),
    "V4":        (0.84, 0.55),
    "L_Motor":   (0.48, 0.85),
    "R_Motor":   (0.55, 0.72),
}

# One colour per functional network (same scheme as the lecture opener).
NETWORK_COLORS = {
    "DMN": "#E63946",   # red
    "FPN": "#2A9D8F",   # teal
    "SAL": "#F4A261",   # orange
    "VIS": "#264653",   # dark blue
    "MOT": "#8338EC",   # purple
}

fig, ax = plt.subplots(figsize=(11, 7))

# Draw a soft brain-shaped outline as background.
theta = np.linspace(0, 2 * np.pi, 200)
rx = 0.45 + 0.05 * np.cos(theta)
ry = 0.34 + 0.03 * np.sin(2 * theta)
brain_x = 0.55 + rx * np.cos(theta)
brain_y = 0.52 + ry * np.sin(theta)
ax.fill(brain_x, brain_y, color="#F5F1E8", zorder=0)
ax.plot(brain_x, brain_y, color="#B8B0A0", linewidth=2, zorder=0)

# Draw the top predictive connections as lines.
# Filter to positive weights so all displayed connections tell the same
# story: connections stronger in HIGH-creativity brains. (Negative-weight
# connections still appear in the printed table above.)
positive_ranking = [r for r in ranking if weights[r] > 0][:NUM_TOP_CONNECTIONS]

# Rescale thickness across just the displayed connections so the thinnest
# line is visibly thin and the thickest is visibly bold.
displayed_weights = weights[positive_ranking]
w_min, w_max = displayed_weights.min(), displayed_weights.max()

for rank in positive_ranking:
    i, j = upper_idx[0][rank], upper_idx[1][rank]
    w = weights[rank]
    x1, y1 = LAYOUT[NAMES[i]]
    x2, y2 = LAYOUT[NAMES[j]]

    # Normalize within the displayed range so the weakest shown line is
    # near 0 and the strongest is near 1, then apply a power curve so
    # the very top connections visually dominate.
    normalized = (w - w_min) / (w_max - w_min)    # 0 at weakest, 1 at strongest
    thickness = 1.0 + 16 * (normalized ** 1.6)

    ax.plot([x1, x2], [y1, y2], color="#D62828", linewidth=thickness,
            alpha=0.78, zorder=1, solid_capstyle="round")

# Draw the brain regions as coloured circles on top of the connection lines.
for idx, name in enumerate(NAMES):
    x, y = LAYOUT[name]
    network = NETWORKS[idx]
    ax.scatter([x], [y], s=620, c=NETWORK_COLORS[network],
               edgecolors="white", linewidths=2.5, zorder=3)
    ax.annotate(name, (x, y), xytext=(0, -23),
                textcoords="offset points", ha="center",
                fontsize=8, fontweight="bold", color="#2A2A2A", zorder=4)

# Legend 1: which colour means which brain network
network_legend = [
    mpatches.Patch(color=NETWORK_COLORS["DMN"], label="DMN — Default Mode"),
    mpatches.Patch(color=NETWORK_COLORS["FPN"], label="FPN — Frontoparietal"),
    mpatches.Patch(color=NETWORK_COLORS["SAL"], label="SAL — Salience"),
    mpatches.Patch(color=NETWORK_COLORS["VIS"], label="VIS — Visual"),
    mpatches.Patch(color=NETWORK_COLORS["MOT"], label="MOT — Motor"),
]
legend1 = ax.legend(handles=network_legend, loc="upper left",
                    title="Brain networks", fontsize=8.5,
                    title_fontsize=9, frameon=True)
ax.add_artist(legend1)  # keep this legend visible when we add the second

# Legend 2: what the line colour means
edge_legend = [
    mpatches.Patch(color="#D62828",
                   label="Stronger in high-creativity brains"),
]
ax.legend(handles=edge_legend, loc="lower left",
          title="Predictive connections", fontsize=8.5,
          title_fontsize=9, frameon=True)

ax.set_xlim(0, 1.05)
ax.set_ylim(0.05, 1.0)
ax.set_aspect("equal")
ax.axis("off")
ax.set_title(
    f"What the model learned: top {NUM_TOP_CONNECTIONS} most predictive brain connections\n"
    f"Thicker lines = stronger influence on the prediction",
    fontsize=12, fontweight="bold", pad=15, color="#1D3557"
)

plt.tight_layout()
plt.show()


# ============================================================
# DISCUSS WITH YOUR PARTNER
# ============================================================
print("\n" + "=" * 60)
print("Discuss with your partner:")
print("=" * 60)
print("   1. Which networks dominate the top predictive connections?")
print("      Do you recognize the pattern from the lecture?")
print()
print("   2. Why is the test accuracy so much lower than the")
print("      training accuracy?")
print()
print("   3. Real neuroscience studies typically achieve 60-75% accuracy")
print("      on tasks like this. Why isn't it higher? What does that")
print("      tell us about the brain — and about predicting human")
print("      traits from biological data?")
