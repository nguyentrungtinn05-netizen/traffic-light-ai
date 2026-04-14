"""
=============================================================
FILE: utils.py
MÔ TẢ: Các hàm tiện ích dùng chung cho toàn bộ project:
       - Tạo & lưu dữ liệu giao thông (CSV)
       - Vẽ đồ thị (matplotlib)
       - Lưu / tải Q-table (pickle)
=============================================================
"""

import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec


# Màu sắc nhất quán cho 3 phương pháp xuyên suốt tất cả đồ thị
COLORS = {
    "Q-Learning": "#1565C0",   # Xanh đậm
    "ANN":        "#2E7D32",   # Xanh lá
    "DQN":        "#6A1B9A",   # Tím
    "DQN+LSTM":   "#00838F",   # Xanh cyan
    "Rule-Based": "#E65100",   # Cam
}
# Alias cho tiện dùng trong plot_dqn_training
_DQN_COLOR = COLORS["DQN"]


# ================================================================
#  PHẦN 1: TẠO VÀ LƯU DỮ LIỆU
# ================================================================

def generate_traffic_data(n_samples: int = 1000,
                          max_cars:  int = 20,
                          save_path: str = "data/traffic_data.csv") -> pd.DataFrame:
    """
    Tạo dataset mô phỏng giao thông ngẫu nhiên và lưu vào CSV.

    Mỗi hàng = một trạng thái giao thông tại một thời điểm.
    Cột: north, south, east, west = số xe ở mỗi hướng.

    Args:
        n_samples : Số mẫu cần tạo
        max_cars  : Số xe tối đa mỗi hướng
        save_path : Đường dẫn file CSV

    Returns:
        pd.DataFrame: Dữ liệu đã tạo
    """
    print(f"  Dang tao {n_samples} mau du lieu giao thong...")

    data = {
        "north": np.random.randint(0, max_cars + 1, size=n_samples),
        "south": np.random.randint(0, max_cars + 1, size=n_samples),
        "east":  np.random.randint(0, max_cars + 1, size=n_samples),
        "west":  np.random.randint(0, max_cars + 1, size=n_samples),
    }
    df = pd.DataFrame(data)
    df.to_csv(save_path, index=False)

    print(f"  Da luu vao '{save_path}'")
    print(df.describe().round(2).to_string())
    return df


def load_traffic_data(path: str = "data/traffic_data.csv") -> pd.DataFrame:
    """Đọc dữ liệu giao thông từ CSV."""
    df = pd.read_csv(path)
    print(f"  Da doc {len(df)} mau tu '{path}'")
    return df


# ================================================================
#  PHẦN 2: LƯU / TẢI MÔ HÌNH Q-TABLE
# ================================================================

def save_model(q_table: dict, path: str = "models/q_table.pkl") -> None:
    """Lưu Q-table (dictionary) ra file pickle."""
    with open(path, "wb") as f:
        pickle.dump(q_table, f)
    print(f"  Da luu Q-table ({len(q_table)} muc) -> '{path}'")


def load_model(path: str = "models/q_table.pkl") -> dict:
    """Tải Q-table từ file pickle."""
    with open(path, "rb") as f:
        q_table = pickle.load(f)
    print(f"  Da tai Q-table ({len(q_table)} muc) <- '{path}'")
    return q_table


# ================================================================
#  PHẦN 3: ĐỒ THỊ HUẤN LUYỆN Q-LEARNING
# ================================================================

def plot_rewards(rewards:   list,
                 save_path: str = "plots/reward_plot.png",
                 window:    int = 50) -> None:
    """
    Vẽ đồ thị phần thưởng Q-Learning theo số episode.

    Hai đường:
      - Đường mờ : phần thưởng từng episode (biến động cao)
      - Đường đỏ : trung bình động (moving average) – thấy xu hướng rõ hơn

    Args:
        rewards  : Danh sách phần thưởng mỗi episode
        save_path: File ảnh đầu ra
        window   : Cửa sổ trung bình động
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    eps = range(1, len(rewards) + 1)

    # Đường thô (mờ)
    ax.plot(eps, rewards, color="#90CAF9", alpha=0.45,
            linewidth=0.7, label="Reward moi episode")

    # Trung bình động (nổi bật hơn)
    if len(rewards) >= window:
        mv_avg = pd.Series(rewards).rolling(window=window).mean()
        ax.plot(eps, mv_avg, color="#D32F2F", linewidth=2.3,
                label=f"Trung binh dong ({window} ep)")

    ax.set_xlabel("Episode", fontsize=12)
    ax.set_ylabel("Tong phan thuong", fontsize=12)
    ax.set_title("Qua trinh hoc cua Q-Learning Agent\n"
                 "(Phan thuong tang dan = agent hoc duoc cach giam tac nghen)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Da luu do thi huan luyen RL -> '{save_path}'")


def plot_training_progress(rewards:   list,
                           save_path: str = "plots/training_progress.png") -> None:
    """
    Vẽ biểu đồ cột so sánh phần thưởng trung bình qua 4 giai đoạn.

    Thấy rõ sự cải thiện từ đầu đến cuối quá trình huấn luyện.

    Args:
        rewards  : Danh sách phần thưởng
        save_path: File ảnh đầu ra
    """
    n  = len(rewards)
    q1, q2, q3 = n // 4, n // 2, 3 * n // 4

    labels = [
        f"Giai doan 1\n(ep 1-{q1})",
        f"Giai doan 2\n(ep {q1+1}-{q2})",
        f"Giai doan 3\n(ep {q2+1}-{q3})",
        f"Giai doan 4\n(ep {q3+1}-{n})",
    ]
    segment_rewards = [
        rewards[:q1], rewards[q1:q2], rewards[q2:q3], rewards[q3:]
    ]
    means = [np.mean(s) for s in segment_rewards]
    colors = ["#EF9A9A", "#FFCC80", "#A5D6A7", "#80DEEA"]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(labels, means, color=colors, edgecolor="black", linewidth=0.8)

    for bar, val in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() - 3,
                f"{val:.0f}",
                ha="center", va="top", fontsize=10, fontweight="bold")

    ax.set_ylabel("Phan thuong TB", fontsize=12)
    ax.set_title("Tien trinh hoc qua cac giai doan\n"
                 "(Phan thuong tang dan = Agent hoc duoc tot hon)",
                 fontsize=12, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Da luu do thi tien trinh -> '{save_path}'")


# ================================================================
#  PHẦN 4: ĐỒ THỊ HUẤN LUYỆN ANN
# ================================================================

def plot_ann_loss(train_loss: list,
                 val_loss:   list,
                 save_path:  str = "plots/ann_loss.png") -> None:
    """
    Vẽ đồ thị loss của ANN trong quá trình huấn luyện.

    Hai đường:
      - Train loss   : loss trên tập huấn luyện
      - Val loss     : loss trên tập kiểm định (phát hiện overfitting)

    Dấu hiệu overfitting: train loss giảm nhưng val loss tăng.

    Args:
        train_loss: Danh sách train loss mỗi epoch
        val_loss  : Danh sách validation loss mỗi epoch
        save_path : File ảnh đầu ra
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    epochs = range(1, len(train_loss) + 1)

    ax.plot(epochs, train_loss, color=COLORS["ANN"],
            linewidth=2, label="Train Loss")
    ax.plot(epochs, val_loss, color="#E65100",
            linewidth=2, linestyle="--", label="Validation Loss")

    # Đánh dấu điểm loss thấp nhất
    best_ep  = int(np.argmin(val_loss)) + 1
    best_val = min(val_loss)
    ax.axvline(best_ep, color="gray", linestyle=":", linewidth=1.2)
    ax.annotate(f"Val loss thap nhat\nEpoch {best_ep}: {best_val:.4f}",
                xy=(best_ep, best_val),
                xytext=(best_ep + len(epochs) * 0.08, best_val + 0.02),
                arrowprops=dict(arrowstyle="->", color="gray"),
                fontsize=9, color="gray")

    ax.set_xlabel("Epoch", fontsize=12)
    ax.set_ylabel("Binary Cross-Entropy Loss", fontsize=12)
    ax.set_title("Qua trinh huan luyen ANN\n"
                 "(Loss giam dan = ANN hoc duoc chinh sach tu Q-agent)",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Da luu do thi ANN loss -> '{save_path}'")


# ================================================================
#  PHẦN 5: ĐỒ THỊ SO SÁNH 3 PHƯƠNG PHÁP
# ================================================================

def plot_dqn_training(rewards:   list,
                      losses:    list,
                      save_path: str = "plots/dqn_training.png",
                      window:    int = 50) -> None:
    """
    Vẽ đồ thị huấn luyện DQN: reward + loss theo episode.

    DQN có thêm đường Loss (MSE) — điều mà Q-Learning bảng không có.
    Loss giảm = mạng học tốt hơn cách xấp xỉ Q-values.

    Args:
        rewards  : Phần thưởng mỗi episode
        losses   : Loss mỗi bước gradient (nhiều hơn rewards)
        save_path: File ảnh
        window   : Cửa sổ trung bình động
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 8), sharex=False)
    fig.suptitle("Qua Trinh Huan Luyen DQN",
                 fontsize=13, fontweight="bold")

    # ── Reward ────────────────────────────────────────────────────
    eps = range(1, len(rewards) + 1)
    ax1.plot(eps, rewards, color="#90CAF9", alpha=0.4,
             linewidth=0.7, label="Reward moi episode")
    if len(rewards) >= window:
        mv = pd.Series(rewards).rolling(window=window).mean()
        ax1.plot(eps, mv, color=COLORS["DQN"], linewidth=2.2,
                 label=f"Trung binh dong ({window} ep)")
    ax1.set_ylabel("Tong phan thuong", fontsize=11)
    ax1.set_title("A. Phan Thuong Theo Episode", fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)

    # ── Loss ──────────────────────────────────────────────────────
    step_xs = range(1, len(losses) + 1)
    ax2.plot(step_xs, losses, color="#FFCDD2", alpha=0.4,
             linewidth=0.5, label="Loss moi buoc")
    if len(losses) >= window * 10:
        mv_loss = pd.Series(losses).rolling(window=window * 10).mean()
        ax2.plot(step_xs, mv_loss, color="#C62828", linewidth=1.8,
                 label=f"Trung binh dong")
    ax2.set_xlabel("Buoc gradient", fontsize=11)
    ax2.set_ylabel("MSE Loss", fontsize=11)
    ax2.set_title("B. Q-Network Loss Theo Buoc", fontsize=11)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Da luu do thi DQN -> '{save_path}'")


def plot_lstm_results(train_loss: list, val_loss: list,
                      predictions: np.ndarray, actuals: np.ndarray,
                      save_path: str = "plots/lstm_results.png") -> None:
    """
    Vẽ đồ thị kết quả LSTM: loss + so sánh dự đoán vs thực tế.

    Args:
        train_loss  : MSE loss huấn luyện mỗi epoch
        val_loss    : MSE loss validation mỗi epoch
        predictions : Dự đoán của LSTM, shape (n, 4)
        actuals     : Giá trị thực, shape (n, 4)
        save_path   : File ảnh
    """
    directions = ["Bac", "Nam", "Dong", "Tay"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Ket Qua LSTM Traffic Predictor",
                 fontsize=13, fontweight="bold")

    # ── Loss curve ────────────────────────────────────────────────
    axes[0].plot(train_loss, color=COLORS["DQN"], linewidth=2,
                 label="Train MSE")
    axes[0].plot(val_loss,   color="#E65100", linewidth=2,
                 linestyle="--", label="Val MSE")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("MSE Loss")
    axes[0].set_title("A. LSTM Training Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    # ── Prediction vs Actual ──────────────────────────────────────
    n_show = min(50, len(predictions))
    xs = range(n_show)
    colors = ["#1565C0", "#2E7D32", "#E65100", "#6A1B9A"]

    for d_idx, (d_name, color) in enumerate(zip(directions, colors)):
        axes[1].plot(xs, actuals[:n_show, d_idx],
                     color=color, linewidth=1.5,
                     label=f"Thuc te - {d_name}")
        axes[1].plot(xs, predictions[:n_show, d_idx],
                     color=color, linewidth=1.5, linestyle="--",
                     alpha=0.7, label=f"Du doan - {d_name}")

    axes[1].set_xlabel("Mau")
    axes[1].set_ylabel("So xe (chuan hoa)")
    axes[1].set_title("B. Du Doan vs Thuc Te (50 mau)")
    axes[1].legend(fontsize=7, ncol=2)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Da luu do thi LSTM -> '{save_path}'")


def plot_three_way_comparison(results:   dict,
                              save_path: str = "plots/comparison_plot.png") -> None:
    """
    Vẽ bộ đồ thị so sánh 3 phương pháp: Q-Learning, ANN, Rule-Based.

    Layout 2×2:
      [A] Biểu đồ cột: Phần thưởng TB
      [B] Biểu đồ cột: Số xe TB còn lại
      [C] Histogram: Phân phối phần thưởng
      [D] Box plot: Độ phân tán phần thưởng

    Args:
        results  : dict { 'TenPhuongPhap': {'rewards': [...], 'cars': [...]} }
        save_path: File ảnh đầu ra
    """
    names  = list(results.keys())
    colors = [COLORS.get(n, "#757575") for n in names]

    avg_rewards = [np.mean(results[n]["rewards"]) for n in names]
    avg_cars    = [np.mean(results[n]["cars"])    for n in names]
    all_rewards = [results[n]["rewards"]           for n in names]

    fig = plt.figure(figsize=(14, 10))
    fig.suptitle("So sanh 3 Phuong Phap Dieu Khien Den Giao Thong",
                 fontsize=15, fontweight="bold", y=0.98)

    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.42, wspace=0.35)

    # ── A: Phần thưởng TB ────────────────────────────────────────
    ax_a = fig.add_subplot(gs[0, 0])
    bars = ax_a.bar(names, avg_rewards, color=colors,
                    edgecolor="black", linewidth=0.7, width=0.5)
    for bar, val in zip(bars, avg_rewards):
        ax_a.text(bar.get_x() + bar.get_width() / 2,
                  bar.get_height() * 0.97,
                  f"{val:.0f}",
                  ha="center", va="top", fontsize=10,
                  fontweight="bold", color="white")
    ax_a.set_title("A. Phan Thuong Trung Binh\n(cao hon = tot hon)",
                   fontsize=11, fontweight="bold")
    ax_a.set_ylabel("Phan thuong TB")
    ax_a.grid(axis="y", alpha=0.3)

    # ── B: Số xe TB còn lại ───────────────────────────────────────
    ax_b = fig.add_subplot(gs[0, 1])
    bars_b = ax_b.bar(names, avg_cars, color=colors,
                      edgecolor="black", linewidth=0.7, width=0.5)
    for bar, val in zip(bars_b, avg_cars):
        ax_b.text(bar.get_x() + bar.get_width() / 2,
                  bar.get_height() * 0.97,
                  f"{val:.1f}",
                  ha="center", va="top", fontsize=10,
                  fontweight="bold", color="white")
    ax_b.set_title("B. So Xe TB Con Lai\n(thap hon = thong thoang hon)",
                   fontsize=11, fontweight="bold")
    ax_b.set_ylabel("So xe TB")
    ax_b.grid(axis="y", alpha=0.3)

    # ── C: Histogram phân phối ────────────────────────────────────
    ax_c = fig.add_subplot(gs[1, 0])
    for name, color, rews in zip(names, colors, all_rewards):
        ax_c.hist(rews, bins=25, alpha=0.6, color=color,
                  label=f"{name} (TB={np.mean(rews):.0f})",
                  edgecolor="white", linewidth=0.4)
        ax_c.axvline(np.mean(rews), color=color,
                     linestyle="--", linewidth=1.8)
    ax_c.set_title("C. Phan Phoi Phan Thuong", fontsize=11, fontweight="bold")
    ax_c.set_xlabel("Tong phan thuong")
    ax_c.set_ylabel("So episode")
    ax_c.legend(fontsize=8)
    ax_c.grid(alpha=0.3)

    # ── D: Box plot ────────────────────────────────────────────────
    ax_d = fig.add_subplot(gs[1, 1])
    bp = ax_d.boxplot(all_rewards, patch_artist=True,
                      medianprops=dict(color="white", linewidth=2))
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    ax_d.set_xticklabels(names, fontsize=9)
    ax_d.set_title("D. Do Phan Tan Phan Thuong\n(box plot)",
                   fontsize=11, fontweight="bold")
    ax_d.set_ylabel("Tong phan thuong")
    ax_d.grid(axis="y", alpha=0.3)

    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Da luu do thi so sanh 3 phuong phap -> '{save_path}'")


def plot_cars_comparison(results:   dict,
                         save_path: str = "plots/cars_comparison.png") -> None:
    """
    Vẽ đồ thị số xe còn lại theo episode cho cả 3 phương pháp.

    Args:
        results  : dict { 'TenPhuongPhap': {'rewards': [...], 'cars': [...]} }
        save_path: File ảnh đầu ra
    """
    fig, ax = plt.subplots(figsize=(12, 5))
    names = list(results.keys())

    for name in names:
        cars = results[name]["cars"]
        color = COLORS.get(name, "#757575")
        ax.plot(range(1, len(cars) + 1), cars,
                color=color, alpha=0.7, linewidth=1.4,
                label=f"{name} (TB={np.mean(cars):.1f})")
        ax.axhline(np.mean(cars), color=color,
                   linestyle="--", linewidth=1.2, alpha=0.5)

    ax.set_xlabel("Episode danh gia", fontsize=12)
    ax.set_ylabel("Tong so xe con lai", fontsize=12)
    ax.set_title("So Xe Con Lai Cuoi Moi Episode\n"
                 "(cang it xe = giao thong cang thong thoang)",
                 fontsize=13, fontweight="bold")
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Da luu do thi so xe -> '{save_path}'")
