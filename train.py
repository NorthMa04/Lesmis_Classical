import os
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# =========================
# 0) 工具：归一化到 [0,1]
# =========================
def minmax_01(M, eps=1e-12):
    mn = M.min()
    mx = M.max()
    if abs(mx - mn) < eps:
        return np.zeros_like(M, dtype=np.float32), (mn, mx)
    out = (M - mn) / (mx - mn)
    return out.astype(np.float32), (mn, mx)

# =========================
# 1) 共享表示 SAE：3输入 -> 1共享H -> 3输出
# =========================
class SharedSparseAE(nn.Module):
    def __init__(self, n, h_branch=32, h_shared=16):
        """
        n: 输入维度（Lesmis 为 77）
        h_branch: 每路编码到的分支隐层维度
        h_shared: 共享表示维度（最终用于聚类的特征维度）
        """
        super().__init__()
        self.n = n
        self.h_branch = h_branch
        self.h_shared = h_shared

        self.act = nn.Sigmoid()

        # 三路编码器：R^n -> R^{h_branch}
        self.enc_x = nn.Linear(n, h_branch)
        self.enc_q = nn.Linear(n, h_branch)
        self.enc_z = nn.Linear(n, h_branch)

        # 融合：concat(3*h_branch) -> h_shared
        self.fuse = nn.Linear(3 * h_branch, h_shared)

        # 三路解码器：共享H -> 重构回 R^n
        self.dec_x = nn.Linear(h_shared, n)
        self.dec_q = nn.Linear(h_shared, n)
        self.dec_z = nn.Linear(h_shared, n)

    def forward(self, x, q, z):
        hx = self.act(self.enc_x(x))
        hq = self.act(self.enc_q(q))
        hz = self.act(self.enc_z(z))

        h_cat = torch.cat([hx, hq, hz], dim=1)
        h_shared = self.act(self.fuse(h_cat))

        x_hat = self.act(self.dec_x(h_shared))
        q_hat = self.act(self.dec_q(h_shared))
        z_hat = self.act(self.dec_z(h_shared))

        return x_hat, q_hat, z_hat, h_shared

def kl_divergence(rho, rho_hat, eps=1e-8):
    rho_hat = torch.clamp(rho_hat, eps, 1 - eps)
    rho = torch.tensor(rho, device=rho_hat.device, dtype=rho_hat.dtype)
    return rho * torch.log(rho / rho_hat) + (1 - rho) * torch.log((1 - rho) / (1 - rho_hat))

# =========================
# 2) 训练
# =========================
def train_shared_sae(X, Q, Z,
                     h_branch=32,
                     h_shared=16,
                     epochs=400,
                     batch_size=32,
                     lr=1e-3,
                     weight_decay=1e-5,
                     rho=0.05,
                     beta_sparse=1.0,
                     w_x=1.0, w_q=1.0, w_z=1.0,
                     device=None):
    """
    输入矩阵约定：shape [n, n]，按列为样本 -> 训练张量 shape [n_samples(=n), input_dim(=n)]
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"🚀 Training on device: {device.upper()}")

    n = X.shape[0]

    # 列为样本：M.T -> [n_samples, n]
    Xc = torch.from_numpy(X.T.astype(np.float32))
    Qc = torch.from_numpy(Q.T.astype(np.float32))
    Zc = torch.from_numpy(Z.T.astype(np.float32))

    ds = TensorDataset(Xc, Qc, Zc)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)

    model = SharedSparseAE(n=n, h_branch=h_branch, h_shared=h_shared).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    mse = nn.MSELoss(reduction="mean")

    for ep in range(1, epochs + 1):
        model.train()
        total = total_rx = total_rq = total_rz = total_kl = 0.0
        steps = 0

        for xb, qb, zb in loader:
            xb = xb.to(device)
            qb = qb.to(device)
            zb = zb.to(device)

            x_hat, q_hat, z_hat, h = model(xb, qb, zb)

            loss_rx = mse(x_hat, xb)
            loss_rq = mse(q_hat, qb)
            loss_rz = mse(z_hat, zb)

            rho_hat = h.mean(dim=0)  # 共享H每维平均激活
            loss_kl = kl_divergence(rho, rho_hat).sum()

            loss = w_x * loss_rx + w_q * loss_rq + w_z * loss_rz + beta_sparse * loss_kl

            opt.zero_grad()
            loss.backward()
            opt.step()

            total += float(loss.item())
            total_rx += float(loss_rx.item())
            total_rq += float(loss_rq.item())
            total_rz += float(loss_rz.item())
            total_kl += float(loss_kl.item())
            steps += 1

        if ep % 50 == 0 or ep == 1:
            model.eval()
            with torch.no_grad():
                all_x = Xc.to(device)
                all_q = Qc.to(device)
                all_z = Zc.to(device)
                _, _, _, H_all = model(all_x, all_q, all_z)
                rho_hat_all = H_all.mean(dim=0).detach().cpu().numpy()

            print(
                f"ep {ep:4d}/{epochs} | loss={total/steps:.6f} "
                f"rx={total_rx/steps:.6f} rq={total_rq/steps:.6f} rz={total_rz/steps:.6f} "
                f"KL={total_kl/steps:.6f} | "
                f"rho_hat mean={rho_hat_all.mean():.4f} min={rho_hat_all.min():.4f} max={rho_hat_all.max():.4f}"
            )

    # 输出共享特征 H（每行一个节点）
    model.eval()
    with torch.no_grad():
        all_x = Xc.to(device)
        all_q = Qc.to(device)
        all_z = Zc.to(device)
        _, _, _, H = model(all_x, all_q, all_z)
        H = H.detach().cpu().numpy()  # [n, h_shared]

    return model, H


# =========================
# 3) main
# =========================
if __name__ == "__main__":
    input_dir = "output"
    X = np.loadtxt(os.path.join(input_dir, "X.txt"), dtype=float)
    Q = np.loadtxt(os.path.join(input_dir, "Q.txt"), dtype=float)
    Z = np.loadtxt(os.path.join(input_dir, "Z.txt"), dtype=float)

    # 归一化：让三路同尺度可比（非常关键）
    Xn, (xmin, xmax) = minmax_01(X)
    Qn, (qmin, qmax) = minmax_01(Q)
    Zn, (zmin, zmax) = minmax_01(Z)

    print("Loaded matrices and normalized to [0,1]:")
    print(f"  X: min={Xn.min():.6f} max={Xn.max():.6f} (raw min={xmin:.6f} max={xmax:.6f})")
    print(f"  Q: min={Qn.min():.6f} max={Qn.max():.6f} (raw min={qmin:.6f} max={qmax:.6f})")
    print(f"  Z: min={Zn.min():.6f} max={Zn.max():.6f} (raw min={zmin:.6f} max={zmax:.6f})")

    # 超参：先给一组稳健默认
    model, H = train_shared_sae(
        Xn, Qn, Zn,
        h_branch=32,
        h_shared=16,
        epochs=400,
        batch_size=32,
        lr=1e-3,
        weight_decay=1e-5,
        rho=0.05,
        beta_sparse=1.0,
        w_x=1.0, w_q=1.0, w_z=1.0
    )

    out_dir = "wcd_shared_output"
    os.makedirs(out_dir, exist_ok=True)

    H_path = os.path.join(out_dir, "H_shared.txt")
    np.savetxt(H_path, H, fmt="%.6f")
    print(f"\n✅ Saved shared features H to {H_path}, shape={H.shape}")
