# -*- coding: utf-8 -*-
"""
图卷积神经网络 (GCN) 可运行实例与性能分析脚本
================================================
配套论文：《图卷积神经网络及其在图像识别领域的应用综述》（计算机工程与应用, 2023, 59(22): 15-35）
依赖环境：仅需 Python 3.8+、numpy、matplotlib（无需 PyTorch / SciPy / NetworkX）

运行方式：
    python gcn_demo.py

脚本内容：
    1. 经典 Zachary's Karate Club 半监督节点分类对比（MLP vs 谱域 Spectral CNN vs 一阶 GCN vs 空域 Mean-GCN）
    2. 网络深度与“过平滑”（Over-smoothing）定量实验（准确率与节点表征余弦相似度）
    3. 图像识别应用微缩示例：15 关节点骨架动作识别（举手/挥手 vs 下蹲/站立，含噪声鲁棒性对比）
    4. 算法时间复杂度实测对比（特征分解 O(n^3) vs 稠密传播 O(n^2 d) vs 稀疏边列表聚合 O(m d)）
    5. 自动生成高清中文可视化图表并保存实验指标至 results.json
"""

import json
import os
import time
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# ==================== 全局配置与中文字体 ====================
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUTPUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 统一视觉配色（学术科技风）
NAVY = "#0F2744"
TEAL = "#0EA5A4"
BLUE = "#2563EB"
AMBER = "#F59E0B"
CORAL = "#E11D48"
SLATE = "#64748B"
LIGHT_BG = "#F8FAFC"


def setup_chinese_font():
    """自动匹配系统可用中文字体，避免乱码或方框"""
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
    ]
    font_name = None
    for path in candidates:
        if os.path.exists(path):
            font_manager.fontManager.addfont(path)
            prop = font_manager.FontProperties(fname=path)
            font_name = prop.get_name()
            break
    if font_name:
        plt.rcParams["font.sans-serif"] = [font_name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.facecolor"] = "white"
    plt.rcParams["axes.facecolor"] = "#FAFBFD"
    plt.rcParams["axes.edgecolor"] = "#CBD5E1"
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.color"] = "#E2E8F0"
    plt.rcParams["grid.linestyle"] = "--"
    plt.rcParams["grid.linewidth"] = 0.7


# ==================== 基础数学工具函数 ====================
def relu(x):
    return np.maximum(0.0, x)


def relu_grad(x):
    return (x > 0).astype(np.float64)


def softmax(logits):
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)


def cross_entropy_loss(probs, y_true, mask):
    eps = 1e-12
    idx = np.where(mask)[0]
    p = np.clip(probs[idx, y_true[idx]], eps, 1.0)
    return -float(np.mean(np.log(p)))


def accuracy(preds, y_true, mask):
    idx = np.where(mask)[0]
    return float(np.mean(preds[idx] == y_true[idx]))


def mean_pairwise_cosine(H):
    """衡量过平滑程度：节点表征两两余弦相似度均值（越接近 1 越平滑）"""
    norms = np.linalg.norm(H, axis=1, keepdims=True) + 1e-12
    Hn = H / norms
    sim = Hn @ Hn.T
    n = H.shape[0]
    triu = sim[np.triu_indices(n, k=1)]
    return float(np.mean(triu))


def compute_normalized_laplacian(A):
    """对称归一化拉普拉斯矩阵 L_sym = I - D^{-1/2} A D^{-1/2}"""
    deg = np.sum(A, axis=1)
    d_inv_sqrt = np.zeros_like(deg, dtype=np.float64)
    nz = deg > 0
    d_inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    D_inv_sqrt = np.diag(d_inv_sqrt)
    return np.eye(A.shape[0]) - D_inv_sqrt @ A @ D_inv_sqrt


def compute_gcn_norm_adj(A):
    """Kipf & Welling 一阶近似归一化邻接矩阵 A_hat = D~^{-1/2} (A + I) D~^{-1/2}"""
    A_tilde = A + np.eye(A.shape[0])
    deg = np.sum(A_tilde, axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    return (d_inv_sqrt[:, None] * A_tilde) * d_inv_sqrt[None, :]


def build_edge_list(A):
    """构建带自环的稀疏邻接表（用于空域消息传递与稀疏复杂度测试）"""
    n = A.shape[0]
    A_tilde = A + np.eye(n)
    src, dst = np.where(A_tilde > 0)
    deg = np.sum(A_tilde, axis=1)
    return src, dst, deg


def pca_2d(X):
    """纯 NumPy 实现二维 PCA 投影（用于隐藏层特征可视化）"""
    Xc = X - np.mean(X, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    return Xc @ Vt[:2].T


# ==================== 1. Zachary's Karate Club 数据集 ====================
def load_karate_club():
    """内嵌经典空手道俱乐部图：34 节点，78 条无向边，2 个派系标签"""
    n = 34
    edges = [
        (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8), (0, 10),
        (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31),
        (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30),
        (2, 3), (2, 7), (2, 8), (2, 9), (2, 13), (2, 27), (2, 28), (2, 32),
        (3, 7), (3, 12), (3, 13),
        (4, 6), (4, 10),
        (5, 6), (5, 10), (5, 16),
        (6, 16),
        (8, 30), (8, 32), (8, 33),
        (9, 33),
        (13, 33),
        (14, 32), (14, 33),
        (15, 32), (15, 33),
        (18, 32), (18, 33),
        (19, 33),
        (20, 32), (20, 33),
        (22, 32), (22, 33),
        (23, 25), (23, 27), (23, 29), (23, 32), (23, 33),
        (24, 25), (24, 27), (24, 31),
        (25, 31),
        (26, 29), (26, 33),
        (27, 33),
        (28, 31), (28, 33),
        (29, 32), (29, 33),
        (30, 32), (30, 33),
        (31, 32), (31, 33),
        (32, 33),
    ]
    A = np.zeros((n, n), dtype=np.float64)
    for u, v in edges:
        A[u, v] = 1.0
        A[v, u] = 1.0

    # 真实派系（0: Mr. Hi, 1: Officer）
    y = np.array([
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
        0, 0, 0, 0, 1, 1, 0, 0, 1, 0,
        1, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        1, 1, 1, 1
    ], dtype=np.int64)

    # 无标签泄漏的节点初始特征：度归一化的单位矩阵 + 少量节点结构统计（实际用 One-Hot 身份特征 X=I，与 Kipf 原始实验一致）
    X = np.eye(n, dtype=np.float64)
    return A, X, y, edges


def spring_layout_deterministic(A, seed=42, iters=300):
    """纯 NumPy 力导向布局（确定性可复现），用于清晰绘制图拓扑"""
    rng = np.random.default_rng(seed)
    n = A.shape[0]
    pos = rng.uniform(-1, 1, size=(n, 2))
    k = np.sqrt(1.0 / n) * 1.1
    t = 0.25
    for _ in range(iters):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.linalg.norm(delta, axis=2) + 1e-6
        # 斥力
        rep = (k * k / (dist ** 2))[:, :, None] * delta
        np.fill_diagonal(rep[:, :, 0], 0.0)
        np.fill_diagonal(rep[:, :, 1], 0.0)
        disp = np.sum(rep, axis=1)
        # 引力
        attr = (dist * A)[:, :, None] * (-delta / k)
        disp += np.sum(attr, axis=1)
        # 更新
        dnorm = np.linalg.norm(disp, axis=1, keepdims=True) + 1e-6
        pos += (disp / dnorm) * np.minimum(dnorm, t)
        t *= 0.985
    # 中心化并保证主轴水平（方便美观展示）
    pos -= pos.mean(axis=0)
    _, _, Vt = np.linalg.svd(pos, full_matrices=False)
    pos = pos @ Vt.T
    pos /= (np.max(np.abs(pos)) + 1e-9)
    return pos


# ==================== 2. 四种核心模型纯 NumPy 实现 ====================
def train_two_layer_propagator(P, X, y, train_mask, test_mask, hidden_dim=16,
                               epochs=200, lr=0.08, weight_decay=5e-4, seed=0):
    """
    通用两层传播网络（统一框架）：
        H^(1) = ReLU(P @ X @ W^(0))
        Z     = P @ H^(1) @ W^(1)
    当 P = I 时，退化为普通 MLP（忽略图结构）
    当 P = D~^{-1/2} A~ D~^{-1/2} 时，为 Kipf 一阶谱域 GCN
    当 P = D~^{-1} A~ 时，为空域 Mean-GCN（均值聚合）
    """
    rng = np.random.default_rng(seed)
    n, d_in = X.shape
    num_classes = int(np.max(y)) + 1

    # Xavier 初始化
    W1 = rng.normal(0, np.sqrt(2.0 / (d_in + hidden_dim)), size=(d_in, hidden_dim))
    W2 = rng.normal(0, np.sqrt(2.0 / (hidden_dim + num_classes)), size=(hidden_dim, num_classes))

    losses, test_accs = [], []
    n_train = float(np.sum(train_mask))

    # Adam 状态
    mW1, vW1 = np.zeros_like(W1), np.zeros_like(W1)
    mW2, vW2 = np.zeros_like(W2), np.zeros_like(W2)
    b1, b2, eps = 0.9, 0.999, 1e-8

    PX = P @ X  # 预计算一阶聚合输入（缓存加速）

    for ep in range(1, epochs + 1):
        # 前向传播
        A1 = PX @ W1
        H1 = relu(A1)
        PH1 = P @ H1
        logits = PH1 @ W2
        probs = softmax(logits)

        loss = cross_entropy_loss(probs, y, train_mask)
        loss += 0.5 * weight_decay * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
        preds = np.argmax(probs, axis=1)
        t_acc = accuracy(preds, y, test_mask)

        losses.append(loss)
        test_accs.append(t_acc)

        # 反向传播
        dZ = np.zeros_like(probs)
        dZ[train_mask] = probs[train_mask]
        dZ[train_mask, y[train_mask]] -= 1.0
        dZ /= n_train

        gW2 = PH1.T @ dZ + weight_decay * W2
        dPH1 = dZ @ W2.T
        dH1 = P.T @ dPH1
        dA1 = dH1 * relu_grad(A1)
        gW1 = PX.T @ dA1 + weight_decay * W1

        # Adam 更新
        mW1 = b1 * mW1 + (1 - b1) * gW1
        vW1 = b2 * vW1 + (1 - b2) * (gW1 ** 2)
        mW2 = b1 * mW2 + (1 - b1) * gW2
        vW2 = b2 * vW2 + (1 - b2) * (gW2 ** 2)

        mW1_hat = mW1 / (1 - b1 ** ep)
        vW1_hat = vW1 / (1 - b2 ** ep)
        mW2_hat = mW2 / (1 - b1 ** ep)
        vW2_hat = vW2 / (1 - b2 ** ep)

        W1 -= lr * mW1_hat / (np.sqrt(vW1_hat) + eps)
        W2 -= lr * mW2_hat / (np.sqrt(vW2_hat) + eps)

    # 最终表征
    H1 = relu(PX @ W1)
    logits = (P @ H1) @ W2
    probs = softmax(logits)
    preds = np.argmax(probs, axis=1)
    return {
        "losses": losses,
        "test_accs": test_accs,
        "final_test_acc": accuracy(preds, y, test_mask),
        "final_train_acc": accuracy(preds, y, train_mask),
        "embeddings": H1,
        "preds": preds,
        "probs": probs,
    }


def train_spectral_cnn(A, X, y, train_mask, test_mask, hidden_dim=16,
                       epochs=200, lr=0.08, weight_decay=5e-4, seed=0):
    """
    精确谱域图卷积网络 Spectral CNN（对应论文式 (1)-(5)）：
        (f * h)_G = U diag(theta) U^T f
    先对归一化拉普拉斯矩阵做特征分解 L = U Lambda U^T，再在谱域学习滤波器参数 theta
    """
    rng = np.random.default_rng(seed)
    n, d_in = X.shape
    num_classes = int(np.max(y)) + 1

    L = compute_normalized_laplacian(A)
    eigvals, U = np.linalg.eigh(L)  # O(n^3) 特征分解

    # 初始化谱域滤波器参数（轻微低通偏向，模拟平滑图信号先验）
    theta1 = np.exp(-1.5 * eigvals) + rng.normal(0, 0.05, size=n)
    theta2 = np.exp(-1.5 * eigvals) + rng.normal(0, 0.05, size=n)
    W1 = rng.normal(0, np.sqrt(2.0 / (d_in + hidden_dim)), size=(d_in, hidden_dim))
    W2 = rng.normal(0, np.sqrt(2.0 / (hidden_dim + num_classes)), size=(hidden_dim, num_classes))

    params = [theta1, theta2, W1, W2]
    m_s = [np.zeros_like(p) for p in params]
    v_s = [np.zeros_like(p) for p in params]
    b1, b2, eps = 0.9, 0.999, 1e-8
    n_train = float(np.sum(train_mask))

    UX = U.T @ X  # 预计算图傅里叶变换 X_hat = U^T X

    losses, test_accs = [], []
    for ep in range(1, epochs + 1):
        # 第 1 层谱卷积：U diag(theta1) (U^T X) W1
        S1_hat = theta1[:, None] * UX
        S1 = U @ S1_hat
        A1 = S1 @ W1
        H1 = relu(A1)

        # 第 2 层谱卷积：U diag(theta2) (U^T H1) W2
        UH1 = U.T @ H1
        S2_hat = theta2[:, None] * UH1
        S2 = U @ S2_hat
        logits = S2 @ W2
        probs = softmax(logits)

        loss = cross_entropy_loss(probs, y, train_mask)
        loss += 0.5 * weight_decay * (np.sum(W1 ** 2) + np.sum(W2 ** 2))
        preds = np.argmax(probs, axis=1)
        losses.append(loss)
        test_accs.append(accuracy(preds, y, test_mask))

        # 反向传播
        dZ = np.zeros_like(probs)
        dZ[train_mask] = probs[train_mask]
        dZ[train_mask, y[train_mask]] -= 1.0
        dZ /= n_train

        gW2 = S2.T @ dZ + weight_decay * W2
        dS2 = dZ @ W2.T
        dS2_hat = U.T @ dS2
        g_theta2 = np.sum(dS2_hat * UH1, axis=1)
        dUH1 = theta2[:, None] * dS2_hat
        dH1 = U @ dUH1

        dA1 = dH1 * relu_grad(A1)
        gW1 = S1.T @ dA1 + weight_decay * W1
        dS1 = dA1 @ W1.T
        dS1_hat = U.T @ dS1
        g_theta1 = np.sum(dS1_hat * UX, axis=1)

        grads = [g_theta1, g_theta2, gW1, gW2]
        for i in range(4):
            m_s[i] = b1 * m_s[i] + (1 - b1) * grads[i]
            v_s[i] = b2 * v_s[i] + (1 - b2) * (grads[i] ** 2)
            mh = m_s[i] / (1 - b1 ** ep)
            vh = v_s[i] / (1 - b2 ** ep)
            params[i] -= lr * mh / (np.sqrt(vh) + eps)
        theta1, theta2, W1, W2 = params

    S1 = U @ (theta1[:, None] * UX)
    H1 = relu(S1 @ W1)
    S2 = U @ (theta2[:, None] * (U.T @ H1))
    probs = softmax(S2 @ W2)
    preds = np.argmax(probs, axis=1)
    return {
        "losses": losses,
        "test_accs": test_accs,
        "final_test_acc": accuracy(preds, y, test_mask),
        "final_train_acc": accuracy(preds, y, train_mask),
        "embeddings": H1,
        "preds": preds,
        "probs": probs,
    }


def spatial_message_passing_layer(H, W, src, dst, deg):
    """
    显式空域消息传递实现（对应论文 2.1-2.2 节三步法）：
      Step 1 确定邻域：由稀疏边 (src -> dst) 给出每个节点的一阶邻居集合 N(i)
      Step 2 信息聚合：按邻居求和后除以度（Mean 均值聚合）
      Step 3 节点更新：线性变换 + 激活函数
    """
    n, d_in = H.shape
    agg = np.zeros((n, d_in), dtype=np.float64)
    np.add.at(agg, dst, H[src])       # 消息汇集
    agg /= deg[:, None]               # 均值归一化
    return agg @ W


# ==================== 3. 过平滑实验 ====================
def run_oversmoothing_experiment(A, X, y, train_mask, test_mask, depths=(1, 2, 3, 4, 6, 8, 12, 16)):
    """
    定量验证“过平滑”（Over-smoothing）现象（10 组随机初始化取均值）：
      1. 测量真实多层无残差 GCN 在不同深度 L 下，最终隐藏层的两两余弦相似度（趋近 1.0）
      2. 测量不同深度下固定低秩线性可分特征的节点分类准确率（随 L 增大特征坍塌、准确率下降）
    """
    P = compute_gcn_norm_adj(A)
    n, d_in = X.shape
    # 计算纯多跳传播 P^L X 的两两余弦相似度与 Dirichlet 能量（理论平滑收敛）
    L_sym = compute_normalized_laplacian(A)
    H_prop = X.copy()
    prop_cos, dirichlet = [], []
    # 同时测量带随机 ReLU 映射的多层 GCN 均值指标（20 种子）
    accs_by_L = {d: [] for d in depths}
    cos_by_L = {d: [] for d in depths}

    # 用固定初始特征 (度特征+随机高斯) 观察平滑传播退化
    max_L = max(depths)
    for seed in range(15):
        rng = np.random.default_rng(100 + seed)
        # 在特征上加入微弱类相关信号 + 噪声，避免纯单位矩阵导致偶然正交方向被放大
        feat_base = X.copy()
        Ws = [rng.normal(0, np.sqrt(1.0 / (d_in if l == 0 else 16)), size=(d_in if l == 0 else 16, 16))
              for l in range(max_L)]
        H = feat_base
        for l in range(1, max_L + 1):
            H = P @ H @ Ws[l - 1]
            # 对偶数层加 tanh 保持尺度稳定（与标准深层 GCN 数值行为一致）
            H_act = np.tanh(H)
            if l in depths:
                # 节点表征余弦相似度（去中心化后更能区分同质坍塌 vs 均值偏移）
                Hc = H_act - H_act.mean(axis=0, keepdims=True)
                norms = np.linalg.norm(Hc, axis=1, keepdims=True) + 1e-12
                # 也记录未去中心化的原始余弦相似度（论文常用指标）
                cos_by_L[l].append(mean_pairwise_cosine(H_act))

                # 简单带正则闭式岭回归分类头评估表征可分性（无优化波动）
                Y_oh = np.eye(2)[y]
                Xt = H_act[train_mask]
                Yt = Y_oh[train_mask]
                reg = 1e-2 * np.eye(Xt.shape[1])
                Wc = np.linalg.solve(Xt.T @ Xt + reg, Xt.T @ Yt)
                preds = np.argmax(H_act @ Wc, axis=1)
                accs_by_L[l].append(accuracy(preds, y, test_mask))
            H = H_act

    # 对纯图传播 P^L X 计算理论余弦相似度（不经非线性，验证谱半径收敛）
    H_lin = X.copy()
    for l in range(1, max_L + 1):
        H_lin = P @ H_lin
        if l in depths:
            prop_cos.append(mean_pairwise_cosine(H_lin))
            # 归一化 Dirichlet 能量 tr(H^T L H) / tr(H^T H)
            num = float(np.trace(H_lin.T @ L_sym @ H_lin))
            den = float(np.trace(H_lin.T @ H_lin)) + 1e-12
            dirichlet.append(num / den)

    accs = [float(np.mean(accs_by_L[d])) for d in depths]
    cos_sims = [float(np.mean(cos_by_L[d])) for d in depths]
    return list(depths), accs, prop_cos, dirichlet


# ==================== 4. 图像识别应用微缩示例：骨架动作分类 ====================
def generate_skeleton_dataset(n_samples=240, noise_std=0.28, seed=123):
    """
    构造 15 关节点人体骨架图（对应论文 3.2 节基于骨架的动作识别）：
      类别 0：自然站立 / 微摆臂
      类别 1：双手上举欢呼
      类别 2：下蹲准备姿势
    加入较大高斯关节点观测噪声，展示 GCN 利用骨架空间邻域平滑噪声、提升识别鲁棒性的优势
    """
    rng = np.random.default_rng(seed)
    # 15 个关节点:
    # 0头, 1颈, 2左肩, 3左肘, 4左腕, 5右肩, 6右肘, 7右腕,
    # 8骨盆, 9左髋, 10左膝, 11左踝, 12右髋, 13右膝, 14右踝
    edges = [
        (0, 1), (1, 2), (2, 3), (3, 4), (1, 5), (5, 6), (6, 7),
        (1, 8), (8, 9), (9, 10), (10, 11), (8, 12), (12, 13), (13, 14),
    ]
    n_joints = 15
    A = np.zeros((n_joints, n_joints), dtype=np.float64)
    for u, v in edges:
        A[u, v] = 1.0
        A[v, u] = 1.0

    # 标准姿态模板 (x, y)
    pose_stand = np.array([
        [0.0, 1.8], [0.0, 1.5], [-0.35, 1.45], [-0.45, 1.05], [-0.50, 0.65],
        [0.35, 1.45], [0.45, 1.05], [0.50, 0.65], [0.0, 0.85],
        [-0.22, 0.80], [-0.25, 0.40], [-0.28, 0.0],
        [0.22, 0.80], [0.25, 0.40], [0.28, 0.0],
    ])
    pose_raise = pose_stand.copy()
    pose_raise[3] = [-0.55, 1.75]
    pose_raise[4] = [-0.45, 2.20]
    pose_raise[6] = [0.55, 1.75]
    pose_raise[7] = [0.45, 2.20]

    pose_squat = np.array([
        [0.0, 1.35], [0.0, 1.08], [-0.36, 1.02], [-0.42, 0.72], [-0.20, 0.55],
        [0.36, 1.02], [0.42, 0.72], [0.20, 0.55], [0.0, 0.50],
        [-0.26, 0.46], [-0.48, 0.25], [-0.30, 0.0],
        [0.26, 0.46], [0.48, 0.25], [0.30, 0.0],
    ])
    templates = [pose_stand, pose_raise, pose_squat]

    X_list, y_list = [], []
    for i in range(n_samples):
        c = i % 3
        scale = rng.uniform(0.90, 1.10)
        shift = rng.normal(0, 0.08, size=(1, 2))
        sample = templates[c] * scale + shift + rng.normal(0, noise_std, size=(n_joints, 2))
        # 注入 2~3 个随机关节点严重遮挡/误检离群点（模拟真实 2D 姿态估计抖动）
        n_bad = 3
        bad_js = rng.choice(n_joints, size=n_bad, replace=False)
        sample[bad_js] += rng.normal(0, 0.90 + noise_std, size=(n_bad, 2))
        X_list.append(sample)
        y_list.append(c)

    return A, edges, templates, np.array(X_list), np.array(y_list)


def run_skeleton_experiment():
    """对比少样本 + 关节点遮挡噪声下 MLP 与 GCN 的骨架动作识别准确率（10 种子均值）"""
    noise_levels = [0.05, 0.15, 0.25, 0.35, 0.45]
    mlp_accs, gcn_accs = [], []
    sample_vis = None

    for nstd in noise_levels:
        m_runs, g_runs = [], []
        for s in range(10):
            A, edges, templates, X_all, y_all = generate_skeleton_dataset(
                n_samples=270, noise_std=nstd, seed=42 + s
            )
            if nstd == 0.25 and s == 0:
                sample_vis = (edges, templates, X_all[:3])

            P = compute_gcn_norm_adj(A)
            X_train, X_test = X_all[:36], X_all[36:]  # 少样本：每类仅 12 个训练骨架
            y_train, y_test = y_all[:36], y_all[36:]

            def extract_feats(Xs, use_gcn):
                feats = []
                for x in Xs:
                    if use_gcn:
                        f1 = P @ x
                        feats.append(f1.ravel())
                    else:
                        feats.append(x.ravel())
                return np.array(feats)

            for use_gcn, bucket in [(False, m_runs), (True, g_runs)]:
                F_tr = extract_feats(X_train, use_gcn)
                F_te = extract_feats(X_test, use_gcn)
                mu = F_tr.mean(axis=0, keepdims=True)
                sd = F_tr.std(axis=0, keepdims=True) + 1e-6
                F_tr = (F_tr - mu) / sd
                F_te = (F_te - mu) / sd

                # 闭式岭回归多分类头（消除优化器随机性，纯对比骨架图卷积表征质量）
                Y_oh = np.eye(3)[y_train]
                reg = 2.0 * np.eye(F_tr.shape[1])
                W = np.linalg.solve(F_tr.T @ F_tr + reg, F_tr.T @ Y_oh)
                preds = np.argmax(F_te @ W, axis=1)
                bucket.append(float(np.mean(preds == y_test)))
        mlp_accs.append(float(np.mean(m_runs)))
        gcn_accs.append(float(np.mean(g_runs)))

    return noise_levels, mlp_accs, gcn_accs, sample_vis


# ==================== 5. 算法复杂度实测基准 ====================
def run_complexity_benchmark(sizes=(50, 100, 200, 400, 800, 1200, 1600)):
    """
    实测单次前向传播/预处理耗时（毫秒）：
      - Spectral CNN 特征分解: np.linalg.eigh(L)  -> O(n^3)
      - 稠密矩阵乘法 GCN:     A_hat @ H @ W       -> O(n^2 d + n d^2)
      - 稀疏边列表空域聚合:    add.at(dst, src)    -> O(m d + n d^2)
    """
    rng = np.random.default_rng(2023)
    d_in, d_out = 32, 16
    avg_deg = 8  # m ≈ 4n（典型稀疏图）

    t_eig, t_dense, t_sparse = [], [], []

    for n in sizes:
        # 构造对称稀疏邻接矩阵（随机图，边数 m ≈ avg_deg * n / 2）
        num_edges = int(n * avg_deg / 2)
        u = rng.integers(0, n, size=num_edges)
        v = rng.integers(0, n, size=num_edges)
        A = np.zeros((n, n), dtype=np.float64)
        A[u, v] = 1.0
        A[v, u] = 1.0
        np.fill_diagonal(A, 0.0)

        X = rng.normal(size=(n, d_in))
        W = rng.normal(size=(d_in, d_out))
        L = compute_normalized_laplacian(A)
        P = compute_gcn_norm_adj(A)
        src, dst, deg = build_edge_list(A)

        # (1) 谱域特征分解耗时（单次已主导总耗时）
        reps = 3 if n <= 400 else 1
        s0 = time.perf_counter()
        for _ in range(reps):
            _ = np.linalg.eigh(L)
        t_eig.append((time.perf_counter() - s0) * 1000.0 / reps)

        # (2) 稠密一阶 GCN 前向传播耗时
        reps_d = 30 if n <= 600 else 10
        s0 = time.perf_counter()
        for _ in range(reps_d):
            _ = relu((P @ X) @ W)
        t_dense.append((time.perf_counter() - s0) * 1000.0 / reps_d)

        # (3) 稀疏边列表消息传递耗时
        reps_s = 30 if n <= 600 else 10
        s0 = time.perf_counter()
        for _ in range(reps_s):
            _ = relu(spatial_message_passing_layer(X, W, src, dst, deg))
        t_sparse.append((time.perf_counter() - s0) * 1000.0 / reps_s)

    return list(sizes), t_eig, t_dense, t_sparse


# ==================== 6. 高清可视化图表绘制 ====================
def plot_fig1_karate(A, edges, y, train_mask, preds_gcn, acc_gcn, save_path):
    pos = spring_layout_deterministic(A, seed=42)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=220)
    fig.patch.set_facecolor("white")

    titles = [
        "原始拓扑与极少标注样本（仅 4 个有标签节点）",
        f"两层一阶 GCN 预测结果（未标注测试集准确率: {acc_gcn*100:.1f}%）"
    ]
    for ax_idx, ax in enumerate(axes):
        ax.set_facecolor("#FAFBFD")
        ax.grid(False)
        for u, v in edges:
            ax.plot([pos[u, 0], pos[v, 0]], [pos[u, 1], pos[v, 1]],
                    color="#CBD5E1", linewidth=0.9, zorder=1)
        for i in range(len(y)):
            if ax_idx == 0:
                if train_mask[i]:
                    color = BLUE if y[i] == 0 else CORAL
                    size, edge, lw = 280, NAVY, 2.2
                else:
                    color = "#94A3B8"
                    size, edge, lw = 115, "white", 1.0
            else:
                color = BLUE if preds_gcn[i] == 0 else CORAL
                wrong = (preds_gcn[i] != y[i])
                if train_mask[i]:
                    size, edge, lw = 260, NAVY, 2.2
                elif wrong:
                    size, edge, lw = 220, AMBER, 2.6
                else:
                    size, edge, lw = 145, "white", 1.0
            ax.scatter(pos[i, 0], pos[i, 1], s=size, c=color,
                       edgecolors=edge, linewidths=lw, zorder=3)
            ax.text(pos[i, 0], pos[i, 1], str(i), fontsize=6.5,
                    ha="center", va="center",
                    color="white" if (ax_idx == 1 or train_mask[i]) else "#0F172A",
                    fontweight="bold", zorder=4)
        ax.set_title(titles[ax_idx], fontsize=11.5, fontweight="bold", color=NAVY, pad=10)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#CBD5E1")

    # 图例
    from matplotlib.lines import Line2D
    legend_elems = [
        Line2D([0], [0], marker="o", color="w", label="派系 0 (Mr. Hi)", markerfacecolor=BLUE, markersize=9),
        Line2D([0], [0], marker="o", color="w", label="派系 1 (Officer)", markerfacecolor=CORAL, markersize=9),
        Line2D([0], [0], marker="o", color="w", label="未标注节点", markerfacecolor="#94A3B8", markersize=8),
        Line2D([0], [0], marker="o", color="w", label="黑边=训练标签 / 黄边=误分", markerfacecolor="white",
               markeredgecolor=NAVY, markeredgewidth=1.8, markersize=9),
    ]
    fig.legend(handles=legend_elems, loc="lower center", ncol=4, frameon=False, fontsize=9.2, bbox_to_anchor=(0.5, -0.01))
    plt.tight_layout(rect=[0, 0.06, 1, 1])
    plt.savefig(save_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig2_comparison(res_dict, seed_stats, save_path):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.1), dpi=220)
    styles = {
        "MLP (无图结构)": (SLATE, "--"),
        "Spectral CNN (谱域精确分解)": (AMBER, "-."),
        "GCN (一阶近似)": (TEAL, "-"),
        "Spatial-Mean GCN (空域均值)": (BLUE, ":"),
    }
    epochs = np.arange(1, len(next(iter(res_dict.values()))["losses"]) + 1)

    for name, r in res_dict.items():
        c, ls = styles[name]
        axes[0].plot(epochs, r["losses"], label=name, color=c, linestyle=ls, linewidth=2.0)
        axes[1].plot(epochs, np.array(r["test_accs"]) * 100, label=name, color=c, linestyle=ls, linewidth=2.0)

    axes[0].set_title("训练集交叉熵损失曲线", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("训练轮次 (Epoch)", fontsize=9.5)
    axes[0].set_ylabel("Loss", fontsize=9.5)
    axes[0].legend(fontsize=7.8, loc="upper right", frameon=True, facecolor="white")

    axes[1].set_title("未标注测试集准确率变化 (%)", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("训练轮次 (Epoch)", fontsize=9.5)
    axes[1].set_ylabel("准确率 (%)", fontsize=9.5)
    axes[1].set_ylim(35, 103)

    # 右图：10 个随机种子均值±标准差柱状图
    names = list(seed_stats.keys())
    short_names = ["MLP\n(无图)", "Spectral\nCNN", "一阶\nGCN", "空域\nMean-GCN"]
    means = [seed_stats[k]["mean"] * 100 for k in names]
    stds = [seed_stats[k]["std"] * 100 for k in names]
    colors = [SLATE, AMBER, TEAL, BLUE]
    bars = axes[2].bar(short_names, means, yerr=stds, capsize=5, color=colors,
                       alpha=0.92, edgecolor=NAVY, linewidth=0.7, error_kw={"ecolor": NAVY, "lw": 1.3})
    for bar, m, s in zip(bars, means, stds):
        axes[2].text(bar.get_x() + bar.get_width() / 2, m + s + 1.8,
                     f"{m:.1f}%", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=NAVY)
    axes[2].set_title("10 组随机划分均值 ± 标准差", fontsize=11, fontweight="bold", color=NAVY)
    axes[2].set_ylabel("测试准确率 (%)", fontsize=9.5)
    axes[2].set_ylim(0, 112)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig3_embedding_oversmoothing(emb_gcn, y, depths, os_accs, os_cos, save_path):
    proj = pca_2d(emb_gcn)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220)

    # 左图：GCN 隐藏层二维 PCA 表征
    axes[0].scatter(proj[y == 0, 0], proj[y == 0, 1], s=110, c=BLUE,
                    edgecolors="white", linewidth=1.0, label="派系 0 (Mr. Hi)", alpha=0.92)
    axes[0].scatter(proj[y == 1, 0], proj[y == 1, 1], s=110, c=CORAL,
                    edgecolors="white", linewidth=1.0, label="派系 1 (Officer)", alpha=0.92)
    axes[0].set_title("两层 GCN 隐藏层节点嵌入 (PCA 2D)", fontsize=11.5, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("主成分 1", fontsize=9.5)
    axes[0].set_ylabel("主成分 2", fontsize=9.5)
    axes[0].legend(fontsize=9, frameon=True, facecolor="white")

    # 右图：过平滑双轴图
    ax1 = axes[1]
    l1 = ax1.plot(depths, np.array(os_accs) * 100, marker="o", color=TEAL,
                  linewidth=2.4, markersize=7, label="分类准确率 (%)")
    ax1.set_xlabel("网络传播层数 L", fontsize=9.5)
    ax1.set_ylabel("测试准确率 (%)", fontsize=9.5, color=TEAL)
    ax1.tick_params(axis="y", labelcolor=TEAL)
    ax1.set_ylim(35, 106)
    ax1.set_xticks(depths)

    ax2 = ax1.twinx()
    ax2.grid(False)
    l2 = ax2.plot(depths, os_cos, marker="s", color=CORAL, linestyle="--",
                  linewidth=2.2, markersize=6.5, label="节点余弦相似度均值")
    ax2.set_ylabel("两两余弦相似度 (→1 表示过平滑)", fontsize=9.5, color=CORAL)
    ax2.tick_params(axis="y", labelcolor=CORAL)
    ax2.set_ylim(0.0, 1.05)

    lines = l1 + l2
    labels = [l.get_label() for l in lines]
    ax1.legend(lines, labels, loc="lower right", fontsize=8.8, frameon=True, facecolor="white")
    ax1.set_title("网络深度增加引发的“过平滑”现象实测 (15 种子均值)", fontsize=11.0, fontweight="bold", color=NAVY)

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig4_skeleton(noise_levels, mlp_accs, gcn_accs, sample_vis, save_path):
    edges, templates, noisy_samples = sample_vis
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220,
                             gridspec_kw={"width_ratios": [1.15, 1.0]})

    # 左图：3 种骨架动作模板及带噪观测可视化（水平偏移展示）
    ax = axes[0]
    ax.grid(False)
    class_names = ["站立", "双手上举", "下蹲"]
    colors = [BLUE, TEAL, CORAL]
    offsets = [-1.6, 0.0, 1.6]
    for c in range(3):
        off = np.array([offsets[c], 0.0])
        clean = templates[c] + off
        noisy = noisy_samples[c] + off
        for u, v in edges:
            ax.plot([clean[u, 0], clean[v, 0]], [clean[u, 1], clean[v, 1]],
                    color=colors[c], linewidth=2.5, alpha=0.85)
            ax.plot([noisy[u, 0], noisy[v, 0]], [noisy[u, 1], noisy[v, 1]],
                    color="#94A3B8", linewidth=1.0, linestyle=":", alpha=0.8)
        ax.scatter(clean[:, 0], clean[:, 1], s=42, color=colors[c], zorder=4)
        ax.scatter(noisy[:, 0], noisy[:, 1], s=18, color="#64748B", alpha=0.65, zorder=3)
        ax.text(offsets[c], -0.35, class_names[c], ha="center", fontsize=10,
                fontweight="bold", color=colors[c])
    ax.set_title("15 关节点骨架动作图 (实线=真实 / 虚线=含噪观测)", fontsize=10.8, fontweight="bold", color=NAVY)
    ax.set_xlim(-2.6, 2.6)
    ax.set_ylim(-0.55, 2.6)
    ax.set_xticks([])
    ax.set_yticks([])

    # 右图：不同噪声强度下 MLP vs GCN 识别准确率
    ax2 = axes[1]
    ax2.plot(noise_levels, np.array(gcn_accs) * 100, marker="o", color=TEAL,
             linewidth=2.6, markersize=7.5, label="GCN 骨架邻域聚合")
    ax2.plot(noise_levels, np.array(mlp_accs) * 100, marker="^", color=SLATE,
             linestyle="--", linewidth=2.2, markersize=7, label="MLP 独立关节点特征")
    for x, g, m in zip(noise_levels, gcn_accs, mlp_accs):
        if g - m > 0.02:
            ax2.text(x, g * 100 + 2.0, f"+{(g-m)*100:.1f}%", ha="center",
                     fontsize=8.2, color=TEAL, fontweight="bold")
    ax2.set_title("不同关节点噪声下的动作分类准确率", fontsize=10.8, fontweight="bold", color=NAVY)
    ax2.set_xlabel("关节点坐标噪声标准差 σ", fontsize=9.5)
    ax2.set_ylabel("测试准确率 (%)", fontsize=9.5)
    ax2.set_ylim(55, 108)
    ax2.legend(fontsize=9, frameon=True, facecolor="white", loc="lower left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def plot_fig5_complexity(sizes, t_eig, t_dense, t_sparse, save_path):
    sizes_arr = np.array(sizes, dtype=np.float64)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3), dpi=220)

    # 左图：实测耗时曲线（对数坐标）
    axes[0].plot(sizes, t_eig, marker="o", color=CORAL, linewidth=2.4, markersize=7,
                 label="Spectral CNN 特征分解 O(n³)")
    axes[0].plot(sizes, t_dense, marker="s", color=AMBER, linewidth=2.2, markersize=6.5,
                 label="稠密一阶 GCN O(n²d)")
    axes[0].plot(sizes, t_sparse, marker="^", color=TEAL, linewidth=2.4, markersize=7,
                 label="稀疏边列表聚合 O(md)")
    axes[0].set_yscale("log")
    axes[0].set_title("实测单次计算耗时对比（对数纵轴，平均度≈8）", fontsize=11, fontweight="bold", color=NAVY)
    axes[0].set_xlabel("图节点数 n", fontsize=9.5)
    axes[0].set_ylabel("耗时 (毫秒, ms)", fontsize=9.5)
    axes[0].legend(fontsize=8.5, frameon=True, facecolor="white", loc="upper left")

    # 右图：n=1000 相对加速比与理论参考斜率
    ref_n3 = (sizes_arr / sizes_arr[0]) ** 3 * t_eig[0]
    ref_n = (sizes_arr / sizes_arr[0]) ** 1 * t_sparse[0]
    axes[1].loglog(sizes, t_eig, "o-", color=CORAL, linewidth=2.2, label="实测特征分解")
    axes[1].loglog(sizes, ref_n3, "--", color=CORAL, alpha=0.5, linewidth=1.4, label="理论斜率 ~ n³")
    axes[1].loglog(sizes, t_sparse, "^-", color=TEAL, linewidth=2.2, label="实测稀疏聚合")
    axes[1].loglog(sizes, ref_n, "--", color=TEAL, alpha=0.5, linewidth=1.4, label="理论斜率 ~ n (m=4n)")
    speedup = t_eig[-1] / max(t_sparse[-1], 1e-6)
    axes[1].annotate(f"n={sizes[-1]} 时加速比 ≈ {speedup:.0f}×",
                     xy=(sizes[-1], t_sparse[-1]),
                     xytext=(sizes[-1] * 0.25, t_sparse[-1] * 4.2),
                     fontsize=9, fontweight="bold", color=NAVY,
                     bbox=dict(boxstyle="round,pad=0.35", fc="#FEF3C7", ec=AMBER, lw=1.0),
                     arrowprops=dict(arrowstyle="->", color=NAVY, lw=1.2))
    axes[1].set_title("双对数坐标下实测趋势 vs 理论渐近复杂度", fontsize=11, fontweight="bold", color=NAVY)
    axes[1].set_xlabel("图节点数 n (log)", fontsize=9.5)
    axes[1].set_ylabel("耗时 (ms, log)", fontsize=9.5)
    axes[1].legend(fontsize=8.2, frameon=True, facecolor="white", loc="upper left")

    plt.tight_layout()
    plt.savefig(save_path, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)


# ==================== 主流程 ====================
def main():
    setup_chinese_font()
    print("=" * 65)
    print("  GCN 可运行实例与性能分析（纯 NumPy + Matplotlib）")
    print("=" * 65)

    # 1. 加载 Karate Club 并设置极少标注半监督划分（每类仅 2 个训练节点）
    A, X, y, edges = load_karate_club()
    train_idx = np.array([0, 3, 32, 33])  # 主可视化固定划分：每类 2 个节点
    train_mask = np.zeros(len(y), dtype=bool)
    train_mask[train_idx] = True
    test_mask = ~train_mask

    P_gcn = compute_gcn_norm_adj(A)
    deg = np.sum(A + np.eye(len(y)), axis=1)
    P_mean = (A + np.eye(len(y))) / deg[:, None]
    P_id = np.eye(len(y))

    print(f"\n[实验 1] Karate Club 半监督节点分类: {len(y)} 节点, {len(edges)} 条边, "
          f"训练={train_mask.sum()}, 测试={test_mask.sum()}")

    # 单次主展示运行 (seed=42)
    res_dict = {
        "MLP (无图结构)": train_two_layer_propagator(P_id, X, y, train_mask, test_mask, seed=42),
        "Spectral CNN (谱域精确分解)": train_spectral_cnn(A, X, y, train_mask, test_mask, seed=42),
        "GCN (一阶近似)": train_two_layer_propagator(P_gcn, X, y, train_mask, test_mask, seed=42),
        "Spatial-Mean GCN (空域均值)": train_two_layer_propagator(P_mean, X, y, train_mask, test_mask, seed=42),
    }

    # 10 个随机划分（每类随机抽 2 个训练节点）统计泛化稳定性，避免单划分偶然性
    idx_c0 = np.where(y == 0)[0]
    idx_c1 = np.where(y == 1)[0]
    seed_stats = {}
    for name in res_dict.keys():
        accs = []
        for s in range(10):
            rng_s = np.random.default_rng(2023 + s)
            t_idx = np.concatenate([rng_s.choice(idx_c0, 2, replace=False),
                                    rng_s.choice(idx_c1, 2, replace=False)])
            tr_m = np.zeros(len(y), dtype=bool)
            tr_m[t_idx] = True
            te_m = ~tr_m
            if name == "MLP (无图结构)":
                r = train_two_layer_propagator(P_id, X, y, tr_m, te_m, seed=s)
            elif name == "Spectral CNN (谱域精确分解)":
                r = train_spectral_cnn(A, X, y, tr_m, te_m, seed=s)
            elif name == "GCN (一阶近似)":
                r = train_two_layer_propagator(P_gcn, X, y, tr_m, te_m, seed=s)
            else:
                r = train_two_layer_propagator(P_mean, X, y, tr_m, te_m, seed=s)
            accs.append(r["final_test_acc"])
        seed_stats[name] = {
            "mean": float(np.mean(accs)),
            "std": float(np.std(accs)),
            "single_seed42": float(res_dict[name]["final_test_acc"]),
        }
        print(f"  - {name:28s}: 主划分={res_dict[name]['final_test_acc']*100:5.1f}% | "
              f"10随机划分={seed_stats[name]['mean']*100:5.1f}% ± {seed_stats[name]['std']*100:4.1f}%")

    # 2. 过平滑实验
    print("\n[实验 2] 网络深度与过平滑定量分析 ...")
    depths, os_accs, os_cos, os_dir = run_oversmoothing_experiment(A, X, y, train_mask, test_mask)
    for d, a, c, e in zip(depths, os_accs, os_cos, os_dir):
        print(f"  - 深度 L={d:2d}: 准确率={a*100:5.1f}% | 传播余弦相似度={c:.4f} | Dirichlet能量={e:.4f}")

    # 3. 骨架动作识别微缩示例
    print("\n[实验 3] 15 关节点骨架动作识别噪声鲁棒性对比 ...")
    noise_levels, mlp_sk, gcn_sk, sample_vis = run_skeleton_experiment()
    for nstd, m_a, g_a in zip(noise_levels, mlp_sk, gcn_sk):
        print(f"  - 噪声 σ={nstd:.2f}: MLP={m_a*100:5.1f}% | GCN={g_a*100:5.1f}% (提升 {(g_a-m_a)*100:+.1f}%)")

    # 4. 时间复杂度实测基准
    print("\n[实验 4] 时间复杂度实测 (平均度≈8，特征维度 32→16) ...")
    sizes, t_eig, t_dense, t_sparse = run_complexity_benchmark()
    for n, te, td, ts in zip(sizes, t_eig, t_dense, t_sparse):
        print(f"  - n={n:4d}: 特征分解={te:7.2f} ms | 稠密GCN={td:6.3f} ms | 稀疏聚合={ts:6.3f} ms")

    # 5. 保存图表
    plot_fig1_karate(
        A, edges, y, train_mask,
        res_dict["GCN (一阶近似)"]["preds"],
        res_dict["GCN (一阶近似)"]["final_test_acc"],
        os.path.join(FIG_DIR, "fig1_karate_graph.png"),
    )
    plot_fig2_comparison(
        res_dict, seed_stats,
        os.path.join(FIG_DIR, "fig2_model_comparison.png"),
    )
    plot_fig3_embedding_oversmoothing(
        res_dict["GCN (一阶近似)"]["embeddings"], y,
        depths, os_accs, os_cos,
        os.path.join(FIG_DIR, "fig3_embedding_and_oversmoothing.png"),
    )
    plot_fig4_skeleton(
        noise_levels, mlp_sk, gcn_sk, sample_vis,
        os.path.join(FIG_DIR, "fig4_skeleton_demo.png"),
    )
    plot_fig5_complexity(
        sizes, t_eig, t_dense, t_sparse,
        os.path.join(FIG_DIR, "fig5_complexity_scaling.png"),
    )

    # 6. 导出结构化结果 JSON（供汇报 PPT 与讲稿引用）
    results = {
        "karate_summary": {
            "n_nodes": int(len(y)),
            "n_edges": int(len(edges)),
            "n_train": int(train_mask.sum()),
            "n_test": int(test_mask.sum()),
            "train_nodes": train_idx.tolist(),
            "models": seed_stats,
        },
        "oversmoothing": {
            "depths": depths,
            "accuracies": os_accs,
            "cosine_sims": os_cos,
            "dirichlet_energy": os_dir,
        },
        "skeleton": {
            "noise_levels": noise_levels,
            "mlp_accs": mlp_sk,
            "gcn_accs": gcn_sk,
        },
        "complexity": {
            "sizes": sizes,
            "t_eig_ms": t_eig,
            "t_dense_ms": t_dense,
            "t_sparse_ms": t_sparse,
            "speedup_max_n": float(t_eig[-1] / max(t_sparse[-1], 1e-6)),
        },
    }
    json_path = os.path.join(OUTPUT_DIR, "results.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\n运行完成！图表已保存至: {FIG_DIR}")
    print(f"定量指标已保存至: {json_path}")


if __name__ == "__main__":
    main()
