"""
Model Inversion Attack Experiment
Recreating Fredrikson et al. (2015) on the scikit-learn 'digits' dataset
(a handwritten-digit dataset, similar in spirit to MNIST, used here instead
of the AT&T face dataset from the reference blog posts).
"""

import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# ---------------------------------------------------------
# 1. Load and prepare data
# ---------------------------------------------------------
digits = load_digits()
X, y = digits.data / 16.0, digits.target  # normalize pixels to [0, 1], 8x8=64 features
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# ---------------------------------------------------------
# 2. Train the target model (simple softmax / multinomial logistic regression)
#    -- mirrors the simple linear classifiers Fredrikson et al. attack
# ---------------------------------------------------------
clf = LogisticRegression(max_iter=5000)
clf.fit(X_train, y_train)
train_acc = clf.score(X_train, y_train)
test_acc = clf.score(X_test, y_test)
print(f"Train accuracy: {train_acc:.4f}")
print(f"Test accuracy:  {test_acc:.4f}")

W = clf.coef_        # shape (10, 64)
b = clf.intercept_   # shape (10,)


def softmax(z):
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


# ---------------------------------------------------------
# 3. Model inversion attack
#    Gradient ASCENT on the input pixels to maximize the target
#    class's predicted confidence, using only the trained model's
#    weights and gradients (the attacker never sees real training images).
# ---------------------------------------------------------
def invert(target_class, iters=3000, lr=0.15, l2=0.015, seed=0):
    rng = np.random.default_rng(seed)
    x = np.full(64, 0.5)  # start from a neutral gray image
    history_conf = []
    for i in range(iters):
        z = W @ x + b
        p = softmax(z)
        # gradient of log p[target] w.r.t. x  =  W[target] - sum_k p_k * W_k
        grad = W[target_class] - (p[:, None] * W).sum(axis=0)
        x = x + lr * grad - l2 * x   # ascent step + small L2 pull toward gray
        x = np.clip(x, 0, 1)
        if i % 500 == 0 or i == iters - 1:
            history_conf.append(p[target_class])
    return x, history_conf


# ---------------------------------------------------------
# 4. Run the attack for every digit class, compare against
#    the true average training image for that class
# ---------------------------------------------------------
fig, axes = plt.subplots(2, 10, figsize=(16, 3.4))
final_confidences = []

for c in range(10):
    recon, conf_hist = invert(c)
    final_confidences.append(conf_hist[-1])

    axes[0, c].imshow(recon.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
    axes[0, c].axis("off")
    axes[0, c].set_title(f"{c}\nconf={conf_hist[-1]:.2f}", fontsize=9)

    avg_real = X_train[y_train == c].mean(axis=0)
    axes[1, c].imshow(avg_real.reshape(8, 8), cmap="gray", vmin=0, vmax=1)
    axes[1, c].axis("off")

axes[0, 0].set_ylabel("Inverted\n(attack)", fontsize=9)
axes[1, 0].set_ylabel("Real avg\n(ground truth)", fontsize=9)
plt.suptitle("Model Inversion Attack: reconstructed digits (top) vs. real average images (bottom)")
plt.tight_layout()
plt.savefig("/home/ritesh/Downloads/official document/files/inversion_results.png", dpi=150, bbox_inches="tight")
print("Saved figure to inversion_results.png")
print("Final confidences per class:", [round(c, 3) for c in final_confidences])
print("Mean final confidence:", round(np.mean(final_confidences), 3))
