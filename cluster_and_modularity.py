import os
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# =========================
# 1. 加权模块度计算
# =========================
def modularity(W, labels):
    W = np.array(W, dtype=float)
    n = W.shape[0]
    m = W.sum() / 2.0
    k = W.sum(axis=1)

    Q = 0.0
    for i in range(n):
        for j in range(n):
            if labels[i] == labels[j]:
                Q += W[i, j] - k[i] * k[j] / (2.0 * m)
    Q /= (2.0 * m)
    return Q


# =========================
# 2. 扫描 k + 聚类
# =========================
def scan_k_and_cluster(H, W, k_min=2, k_max=10, random_state=0):
    best_Q = -1.0
    best_k = None
    best_labels = None

    print("Scanning k for K-means:")
    for k in range(k_min, k_max + 1):
        kmeans = KMeans(n_clusters=k, n_init=20, random_state=random_state)
        labels = kmeans.fit_predict(H)
        Q = modularity(W, labels)
        print(f"k={k:2d} | modularity Q={Q:.4f}")

        if Q > best_Q:
            best_Q = Q
            best_k = k
            best_labels = labels

    print("\n✅ Best result:")
    print(f"  k* = {best_k}, Q* = {best_Q:.4f}")
    return best_k, best_Q, best_labels


# =========================
# 3. 可视化（PCA + 社区颜色）
# =========================
def visualize_communities(H, labels, save_path):
    pca = PCA(n_components=2)
    H_2d = pca.fit_transform(H)

    plt.figure(figsize=(7, 6))
    scatter = plt.scatter(
        H_2d[:, 0],
        H_2d[:, 1],
        c=labels,
        cmap="tab10",
        s=60,
        alpha=0.85
    )

    plt.xlabel("PCA-1")
    plt.ylabel("PCA-2")
    plt.title("Lesmis Community Structure (Shared SAE + K-means)")
    plt.colorbar(scatter, label="Community ID")
    plt.grid(True, linestyle="--", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"📊 Community visualization saved to: {save_path}")


# =========================
# 4. main
# =========================
if __name__ == "__main__":
    W_path = os.path.join("output", "W.txt")
    H_path = os.path.join("wcd_shared_output", "H_shared.txt")

    W = np.loadtxt(W_path, dtype=float)
    H = np.loadtxt(H_path, dtype=float)

    print(f"Loaded W: shape={W.shape}")
    print(f"Loaded H: shape={H.shape}")

    best_k, best_Q, best_labels = scan_k_and_cluster(
        H, W, k_min=2, k_max=10, random_state=0
    )

    # 保存聚类标签
    out_dir = "cluster_output"
    os.makedirs(out_dir, exist_ok=True)

    labels_path = os.path.join(out_dir, f"labels_k{best_k}_Q{best_Q:.4f}.txt")
    np.savetxt(labels_path, best_labels, fmt="%d")
    print(f"✅ Saved labels to {labels_path}")

    # 保存可视化图片
    fig_path = os.path.join(out_dir, f"community_k{best_k}_Q{best_Q:.4f}.png")
    visualize_communities(H, best_labels, fig_path)
