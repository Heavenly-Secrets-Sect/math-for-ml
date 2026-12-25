"""Dự án ngày 29: hồi quy logistic và MLP một lớp ẩn, chỉ dùng NumPy.

python scripts/du_an_ngay_29.py
Bài giải thích: phu-luc/ngay-29-du-an-tong-hop.md
"""
from math import comb

import numpy as np

SEED = 29
Z95 = 1.959964  # phân vị 0,975 của N(0, 1)


# Bước 1, 2, 3: dữ liệu
def make_moons(n, noise, rng):
    """Hai nửa vòng tròn lồng nhau, cộng nhiễu Gauss. Trả về X (n, 2), y (n,)."""
    y = rng.permutation(np.arange(n) % 2)
    t = rng.uniform(0, np.pi, n)
    X = np.where(y[:, None] == 0,
                 np.c_[np.cos(t), np.sin(t)],
                 np.c_[1 - np.cos(t), 0.5 - np.sin(t)])
    return X + rng.normal(0, noise, X.shape), y.astype(float)


def split(X, y, n_test, rng):
    idx = rng.permutation(len(y))
    test, train = idx[:n_test], idx[n_test:]
    return X[train], y[train], X[test], y[test]


def fit_scaler(X_train):
    return X_train.mean(axis=0), X_train.std(axis=0)


# Bước 4, 5: hàm mất mát tính thẳng từ logit
def bce_with_logits(z, y):
    return np.mean(np.logaddexp(0, z) - y * z)


def sigmoid(z):
    return np.exp(-np.logaddexp(0, -z))


# Bước 6: mỗi mô hình có init, forward và loss_and_grad
def init_logistic(d):
    return {"w": np.zeros(d), "b": np.zeros(())}


def logistic_forward(p, X):
    return X @ p["w"] + p["b"]


def logistic_loss_and_grad(p, X, y):
    z = logistic_forward(p, X)
    r = (sigmoid(z) - y) / len(y)              # dL/dz, cỡ (n,)
    return bce_with_logits(z, y), {"w": X.T @ r, "b": r.sum()}


def init_mlp(d, h, rng):
    return {"W1": rng.normal(0, np.sqrt(1 / d), (d, h)), "b1": np.zeros(h),
            "w2": rng.normal(0, np.sqrt(1 / h), h), "b2": np.zeros(())}


def mlp_forward(p, X):
    H = np.tanh(X @ p["W1"] + p["b1"])         # (n, h)
    return H @ p["w2"] + p["b2"], H            # logit (n,), lớp ẩn


def mlp_loss_and_grad(p, X, y):
    z, H = mlp_forward(p, X)
    r = (sigmoid(z) - y) / len(y)              # dL/dz, cỡ (n,)
    D = np.outer(r, p["w2"]) * (1 - H**2)      # dL/dA, cỡ (n, h)
    grad = {"W1": X.T @ D, "b1": D.sum(axis=0), "w2": H.T @ r, "b2": r.sum()}
    return bce_with_logits(z, y), grad


# Bước 7: so gradient giải tích với sai phân trung tâm
def grad_check(loss_and_grad, p, X, y, eps=1e-5):
    """Sai số tương đối ||g - g_số|| / (||g|| + ||g_số||) trên mọi tham số."""
    _, grad = loss_and_grad(p, X, y)
    exact, approx = [], []
    for name in p:
        for i in np.ndindex(p[name].shape):
            q_plus = {k: v.copy() for k, v in p.items()}
            q_minus = {k: v.copy() for k, v in p.items()}
            q_plus[name][i] += eps
            q_minus[name][i] -= eps
            diff = loss_and_grad(q_plus, X, y)[0] - loss_and_grad(q_minus, X, y)[0]
            exact.append(np.asarray(grad[name])[i])
            approx.append(diff / (2 * eps))
    exact, approx = np.array(exact), np.array(approx)
    norm = np.linalg.norm
    return norm(exact - approx) / (norm(exact) + norm(approx))


# Bước 8: huấn luyện full-batch
def train_gd(loss_and_grad, p, X, y, lr, steps):
    p, losses = dict(p), []
    for _ in range(steps):
        loss, g = loss_and_grad(p, X, y)
        losses.append(loss)
        p = {k: p[k] - lr * g[k] for k in p}
    return p, losses


def train_adam(loss_and_grad, p, X, y, lr, steps, beta1=0.9, beta2=0.999, eps=1e-8):
    p, losses = dict(p), []
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(u) for k, u in p.items()}
    for t in range(1, steps + 1):
        loss, g = loss_and_grad(p, X, y)
        losses.append(loss)
        for k in p:
            m[k] = beta1 * m[k] + (1 - beta1) * g[k]
            v[k] = beta2 * v[k] + (1 - beta2) * g[k]**2
            m_hat, v_hat = m[k] / (1 - beta1**t), v[k] / (1 - beta2**t)
            p[k] = p[k] - lr * m_hat / (np.sqrt(v_hat) + eps)
    return p, losses


# Bước 9: đánh giá
def wilson(k, n, z=Z95):
    """Khoảng tin cậy Wilson 95% cho tỉ lệ k/n."""
    ph = k / n
    center = (ph + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z / (1 + z**2 / n) * np.sqrt(ph * (1 - ph) / n + z**2 / (4 * n**2))
    return center - half, center + half


def mcnemar_exact(n01, n10):
    """p-value hai phía, dựa trên Bin(n01 + n10, 1/2)."""
    m, k = n01 + n10, min(n01, n10)
    return min(1.0, 2 * sum(comb(m, i) for i in range(k + 1)) / 2**m)


def run():
    """Chạy cả pipeline, trả về mọi thứ mà phần in và phần vẽ hình cần."""
    rng = np.random.default_rng(SEED)
    X, y = make_moons(1000, 0.25, rng)
    X_train, y_train, X_test, y_test = split(X, y, 400, rng)
    mean, std = fit_scaler(X_train)
    A_train, A_test = (X_train - mean) / std, (X_test - mean) / std

    p_log, p_mlp = init_logistic(2), init_mlp(2, 16, rng)
    p_rand = {"w": rng.normal(size=2), "b": np.array(rng.normal())}
    checks = {"logistic": grad_check(logistic_loss_and_grad, p_rand, A_train[:50], y_train[:50]),
              "MLP": grad_check(mlp_loss_and_grad, p_mlp, A_train[:50], y_train[:50])}

    steps = 2000
    logistic, loss_log = train_gd(logistic_loss_and_grad, p_log, A_train, y_train, 0.5, steps)
    mlp_gd, loss_gd = train_gd(mlp_loss_and_grad, p_mlp, A_train, y_train, 0.5, steps)
    mlp, loss_adam = train_adam(mlp_loss_and_grad, p_mlp, A_train, y_train, 0.01, steps)

    return dict(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
                A_train=A_train, A_test=A_test, mean=mean, std=std, checks=checks,
                logistic=logistic, mlp_gd=mlp_gd, mlp=mlp,
                loss_log=loss_log, loss_gd=loss_gd, loss_adam=loss_adam,
                z_log=logistic_forward(logistic, A_test),
                z_gd=mlp_forward(mlp_gd, A_test)[0],
                z_mlp=mlp_forward(mlp, A_test)[0])


def main():
    r = run()
    y, n = r["y_test"], len(r["y_test"])
    print(f"train {r['X_train'].shape}, test {r['X_test'].shape}, "
          f"tỉ lệ lớp 1 trong test {y.mean():.3f}")
    for name, err in r["checks"].items():
        print(f"gradient check {name}: {'đạt' if err < 1e-7 else 'KHÔNG ĐẠT'} (ngưỡng 1e-7)")

    print(f"\n{'mô hình':<14}{'loss train':>11}{'loss test':>11}{'đúng':>9}{'acc':>8}  KTC 95% Wilson")
    for name, z_train, z in [("logistic, GD", logistic_forward(r["logistic"], r["A_train"]), r["z_log"]),
                             ("MLP, GD", mlp_forward(r["mlp_gd"], r["A_train"])[0], r["z_gd"]),
                             ("MLP, Adam", mlp_forward(r["mlp"], r["A_train"])[0], r["z_mlp"])]:
        k = int(np.sum((z > 0) == y))
        lo, hi = wilson(k, n)
        print(f"{name:<14}{bce_with_logits(z_train, r['y_train']):>11.4f}{bce_with_logits(z, y):>11.4f}"
              f"{k:>5}/{n}{k / n:>8.4f}  [{lo:.4f}, {hi:.4f}]")

    ok_log, ok_mlp = (r["z_log"] > 0) == y, (r["z_mlp"] > 0) == y
    n11, n00 = int(np.sum(ok_log & ok_mlp)), int(np.sum(~ok_log & ~ok_mlp))
    n10, n01 = int(np.sum(ok_log & ~ok_mlp)), int(np.sum(~ok_log & ok_mlp))
    diff = (n01 - n10) / n
    se = np.sqrt((n01 + n10) - (n01 - n10)**2 / n) / n
    print(f"\ncả hai đúng {n11}, chỉ logistic đúng {n10}, chỉ MLP đúng {n01}, cả hai sai {n00}")
    print(f"MLP hơn logistic {diff:.4f}, KTC 95% [{diff - Z95 * se:.4f}, {diff + Z95 * se:.4f}]")
    print(f"McNemar chính xác: p = {mcnemar_exact(n01, n10):.1e}")


if __name__ == "__main__":
    main()
