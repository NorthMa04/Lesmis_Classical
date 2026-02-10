import numpy as np
import os
import sys

# =========================
# 1. 读取 MatrixMarket 数据
# =========================
def read_mm_symmetric(filepath):
    if not os.path.isfile(filepath):
        raise FileNotFoundError(f"输入文件不存在: {filepath}")

    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        raw_lines = f.readlines()

    # 去掉注释行（以 % 开头）和空行
    lines = [ln.strip() for ln in raw_lines if ln.strip() and not ln.lstrip().startswith('%')]

    if not lines:
        raise ValueError("输入文件不包含有效数据（只有注释或空行）")

    header_parts = lines[0].split()
    if len(header_parts) < 3:
        raise ValueError(f"MatrixMarket header 格式不正确: {lines[0]!r}")

    try:
        n = int(header_parts[0])
    except Exception as e:
        raise ValueError(f"无法解析节点数 n: {header_parts[0]!r}") from e

    edges = []
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) < 2:
            # 忽略格式不正确的行
            continue
        try:
            i = int(parts[0]) - 1
            j = int(parts[1]) - 1
        except ValueError:
            # 忽略无法解析的索引行
            continue

        # 支持没有权重时默认权重为 1.0
        w = 1.0
        if len(parts) >= 3:
            try:
                w = float(parts[2])
            except ValueError:
                # 如果权重解析失败，保留默认
                w = 1.0

        # 忽略自环
        if i == j:
            continue

        # 索引越界的行忽略
        if i < 0 or j < 0 or i >= n or j >= n:
            continue

        edges.append((i, j, float(w)))

    return n, edges


# =========================
# 2. 构建 W 和 A
# =========================
def build_W_A(n, edges):
    W = np.zeros((n, n), dtype=float)

    for i, j, w in edges:
        W[i, j] += w
        W[j, i] += w

    A = (W > 0).astype(int)

    np.fill_diagonal(W, 0.0)
    np.fill_diagonal(A, 0)

    return W, A


# =========================
# 3. WCD 数据预处理
# =========================
def wcd_preprocess(W, A, alpha=0.5, beta=0.5):
    n = A.shape[0]

    # 二阶路径矩阵
    B = A @ A

    # 二阶结构矩阵
    Z = 0.5 * A + 2*0.5*B
    np.fill_diagonal(Z, 0.0)

    # 邻居集合
    neighbors = [set(np.where(A[i] > 0)[0]) for i in range(n)]

    # 相似性矩阵 X
    X = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(i + 1, n):
            common = neighbors[i] & neighbors[j]
            W1 = sum(W[i, m] + W[m, j] for m in common)
            X_ij = alpha * W[i, j] + beta * W1
            X[i, j] = X_ij
            X[j, i] = X_ij

    # 模块度矩阵 Q
    N = W.sum(axis=1)
    sumW = N.sum()
    Q = W - np.outer(N, N) / sumW
    np.fill_diagonal(Q, 0.0)

    return W, A, B, Z, X, Q


# =========================
# 4. 保存矩阵到 txt
# =========================
def save_matrix(mat, filename):
    np.savetxt(filename, mat, fmt="%.6f")


# =========================
# 5. 主程序
# =========================
if __name__ == "__main__":
    # 尝试在脚本所在目录寻找 lesmis.txt，避免不同 IDE 工作目录导致找不到文件
    script_dir = os.path.dirname(os.path.abspath(__file__))
    input_file = os.path.join(script_dir, "lesmis.txt")
    output_dir = os.path.join(script_dir, "output")

    os.makedirs(output_dir, exist_ok=True)

    # Debug: 显示实际使用的输入路径，便于在不同 IDE 中排查工作目录问题
    print(f"使用输入文件: {input_file}")
    try:
        n, edges = read_mm_symmetric(input_file)
    except Exception as e:
        print(f"读取输入文件失败: {e}")
        sys.exit(1)

    W, A = build_W_A(n, edges)
    W, A, B, Z, X, Q = wcd_preprocess(W, A)

    save_matrix(W, os.path.join(output_dir, "W.txt"))
    save_matrix(A, os.path.join(output_dir, "A.txt"))
    save_matrix(B, os.path.join(output_dir, "B.txt"))
    save_matrix(Z, os.path.join(output_dir, "Z.txt"))
    save_matrix(X, os.path.join(output_dir, "X.txt"))
    save_matrix(Q, os.path.join(output_dir, "Q.txt"))

    print("✅ 所有矩阵已成功生成并保存到 output/ 目录")
