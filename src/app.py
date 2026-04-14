"""
=============================================================
FILE: app.py
MÔ TẢ: Giao diện web mô phỏng đèn giao thông AI (Streamlit)

CÁCH CHẠY:
  streamlit run app.py
  hoặc double-click run_app.bat

TÍNH NĂNG:
  Tab 1 - Mô phỏng : Chọn thuật toán, xem giao lộ real-time
  Tab 2 - So sánh  : Đánh giá & biểu đồ 5 thuật toán
  Tab 3 - Giới thiệu: Mô tả hệ thống
=============================================================
"""

import os
import sys
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import time
import pickle
import random
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import streamlit as st

from simulation     import TrafficEnv
from evaluate       import (rule_based_action, evaluate_rl_agent,
                             evaluate_ann_agent, evaluate_dqn_agent,
                             evaluate_dqn_lstm_agent, evaluate_rule_based)
from ann_model      import normalize
from train          import epsilon_greedy


# ================================================================
#  CẤU HÌNH TRANG
# ================================================================

st.set_page_config(
    page_title="Traffic Light AI",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    [data-testid="stMetricValue"] { font-size: 26px !important; }
    .stTabs [data-baseweb="tab"] { font-size: 15px; font-weight: 600; }
    .block-container { padding-top: 1.5rem; }
    .algo-card {
        background: #1a1a2e; border: 1px solid #2a2a3e;
        border-radius: 10px; padding: 1rem; margin-bottom: .5rem;
    }
    .hero-title { font-size: 2rem; font-weight: 800; }
</style>
""", unsafe_allow_html=True)


# ================================================================
#  HẰNG SỐ
# ================================================================

MAX_CARS  = 20
LSTM_SEQ  = 8
ALGO_COLORS = {
    "Q-Learning": "#1565C0",
    "ANN":        "#2E7D32",
    "DQN":        "#6A1B9A",
    "DQN+LSTM":   "#00838F",
    "Rule-Based": "#E65100",
}


# ================================================================
#  TẢI MÔ HÌNH (cache để không tải lại mỗi lần click)
# ================================================================

@st.cache_resource
def load_models() -> dict:
    """Tải tất cả mô hình .pkl đã huấn luyện."""
    m = {}
    for key, path in [
        ("q_table",  "models/q_table.pkl"),
        ("ann",      "models/ann_model.pkl"),
        ("dqn",      "models/dqn_agent.pkl"),
        ("dqn_lstm", "models/dqn_lstm.pkl"),
        ("lstm",     "models/lstm_model.pkl"),
    ]:
        try:
            with open(path, "rb") as f:
                m[key] = pickle.load(f)
        except FileNotFoundError:
            m[key] = None
    return m


# ================================================================
#  CHỌN HÀNH ĐỘNG THEO THUẬT TOÁN
# ================================================================

def get_action(algo: str, env: TrafficEnv, models: dict,
               lstm_hist: list) -> int:
    """Trả về action (0 hoặc 1) theo thuật toán đã chọn."""
    raw = env.get_state_raw()

    if algo == "Rule-Based":
        return rule_based_action(raw)

    if algo == "Q-Learning":
        qt = models["q_table"]
        if qt is None:
            return random.randint(0, 1)
        return epsilon_greedy(qt, env._get_discrete_state(), epsilon=0.0)

    if algo == "ANN":
        ann = models["ann"]
        if ann is None:
            return random.randint(0, 1)
        X = normalize(raw.reshape(1, -1).astype(float), MAX_CARS)
        return int(ann.predict(X)[0])

    if algo == "DQN":
        dqn = models["dqn"]
        if dqn is None:
            return random.randint(0, 1)
        saved = dqn.epsilon
        dqn.epsilon = 0.0
        a = dqn.select_action(raw.astype(float) / MAX_CARS)
        dqn.epsilon = saved
        return a

    if algo == "DQN+LSTM":
        dqn  = models["dqn_lstm"]
        lstm = models["lstm"]
        if dqn is None or lstm is None:
            return random.randint(0, 1)
        cur = raw.astype(float) / MAX_CARS
        lstm_hist.pop(0)
        lstm_hist.append(cur)
        pred = np.clip(lstm.predict_next(np.array(lstm_hist)), 0, 1)
        aug  = np.concatenate([cur, pred])
        saved = dqn.epsilon
        dqn.epsilon = 0.0
        a = dqn.select_action(aug)
        dqn.epsilon = saved
        return a

    return random.randint(0, 1)


# ================================================================
#  CHẠY MÔ PHỎNG → LƯU LỊCH SỬ
# ================================================================

def run_simulation(algo: str, models: dict,
                   n_steps: int = 100, seed: int = 42) -> list:
    """
    Chạy toàn bộ mô phỏng, lưu trạng thái mỗi bước.
    Trả về list[dict] với keys:
      step, north, south, east, west, action, reward, cum_reward, total_cars
    """
    random.seed(seed)
    np.random.seed(seed)

    env = TrafficEnv(max_cars=MAX_CARS, green_flow=4, arrival_rate=2.0)
    env.reset()

    lstm_hist = [env.get_state_raw().astype(float) / MAX_CARS] * LSTM_SEQ
    history   = []
    cum_rew   = 0.0

    for step in range(n_steps):
        n, s, e, w = env.get_state_raw()
        action     = get_action(algo, env, models, lstm_hist)
        _, reward, _ = env.step(action)
        cum_rew   += reward

        history.append({
            "step":       step + 1,
            "north":      int(n),
            "south":      int(s),
            "east":       int(e),
            "west":       int(w),
            "action":     action,
            "reward":     reward,
            "cum_reward": cum_rew,
            "total_cars": env.get_total_cars(),
        })

    return history


# ================================================================
#  VẼ GIAO LỘ
# ================================================================

def draw_intersection(d: dict) -> plt.Figure:
    """
    Vẽ giao lộ 4 hướng, dark-mode.
    d: dict từ run_simulation (1 bước).
    """
    n, s, e, w = d["north"], d["south"], d["east"], d["west"]
    action     = d["action"]
    step       = d["step"]

    BG   = "#0f0f1a"
    ROAD = "#1e1e30"
    CTR  = "#252535"

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_aspect("equal")
    ax.axis("off")

    # ── Đường ────────────────────────────────────────────────────
    # Đường ngang (Đông-Tây)
    ax.add_patch(patches.Rectangle((0, 3.8), 10, 2.4,
                                   facecolor=ROAD, zorder=1))
    # Đường dọc (Bắc-Nam)
    ax.add_patch(patches.Rectangle((3.8, 0), 2.4, 10,
                                   facecolor=ROAD, zorder=1))
    # Giao lộ trung tâm
    ax.add_patch(patches.Rectangle((3.8, 3.8), 2.4, 2.4,
                                   facecolor=CTR, zorder=2))

    # ── Vạch kẻ đường ────────────────────────────────────────────
    dash_kw = dict(color="#444455", lw=1.2, zorder=3)
    for x in np.arange(0.4, 3.5, 0.9):
        ax.plot([x, x + 0.5], [5, 5], **dash_kw)
    for x in np.arange(6.2, 9.5, 0.9):
        ax.plot([x, x + 0.5], [5, 5], **dash_kw)
    for y in np.arange(0.4, 3.5, 0.9):
        ax.plot([5, 5], [y, y + 0.5], **dash_kw)
    for y in np.arange(6.2, 9.5, 0.9):
        ax.plot([5, 5], [y, y + 0.5], **dash_kw)

    # ── Đèn giao thông ───────────────────────────────────────────
    # action=0 → Bắc-Nam xanh; action=1 → Đông-Tây xanh
    ns_c = "#00e676" if action == 0 else "#ff1744"
    ew_c = "#00e676" if action == 1 else "#ff1744"

    # 4 hộp đèn ở 4 góc giao lộ
    light_specs = [
        (3.3, 6.2, ns_c),  # góc Bắc-Tây
        (6.2, 3.3, ns_c),  # góc Nam-Đông
        (6.2, 6.2, ew_c),  # góc Bắc-Đông
        (3.3, 3.3, ew_c),  # góc Nam-Tây
    ]
    for lx, ly, lc in light_specs:
        ax.add_patch(patches.FancyBboxPatch(
            (lx, ly), 0.5, 0.5,
            boxstyle="round,pad=0.07",
            facecolor=lc, alpha=0.92, zorder=6,
            linewidth=0))
        # Hào quang (glow)
        ax.add_patch(patches.Circle(
            (lx + 0.25, ly + 0.25), 0.35,
            facecolor=lc, alpha=0.18, zorder=5))

    # ── Hàng xe (thanh màu vàng) ──────────────────────────────────
    CAR_C = "#ffd700"

    def _vbar(cx: float, base_y: float, count: int, up: bool) -> None:
        h = (count / MAX_CARS) * 2.8
        y = base_y if up else base_y - h
        if h > 0.05:
            ax.add_patch(patches.Rectangle(
                (cx - 0.45, y), 0.9, h,
                facecolor=CAR_C, alpha=0.78, zorder=4, linewidth=0))

    def _hbar(cy: float, base_x: float, count: int, right: bool) -> None:
        w = (count / MAX_CARS) * 2.8
        x = base_x if right else base_x - w
        if w > 0.05:
            ax.add_patch(patches.Rectangle(
                (x, cy - 0.45), w, 0.9,
                facecolor=CAR_C, alpha=0.78, zorder=4, linewidth=0))

    _vbar(4.5, 6.2, n, up=True)      # Bắc
    _vbar(5.5, 3.8, s, up=False)     # Nam
    _hbar(5.5, 6.2, e, right=True)   # Đông
    _hbar(4.5, 3.8, w, right=False)  # Tây

    # ── Số xe ────────────────────────────────────────────────────
    ts = dict(fontsize=17, fontweight="bold", color="white",
              ha="center", va="center", zorder=8)
    ax.text(4.5, 9.1, f"{n}", **ts)
    ax.text(5.5, 0.9, f"{s}", **ts)
    ax.text(9.1, 5.5, f"{e}", **ts)
    ax.text(0.9, 4.5, f"{w}", **ts)

    # ── Nhãn hướng ───────────────────────────────────────────────
    dl = dict(fontsize=9, color="#7788aa",
              ha="center", va="center", zorder=8)
    ax.text(4.5, 8.4,  "BẮC ↓", **dl)
    ax.text(5.5, 1.55, "↑ NAM", **dl)
    ax.text(8.5, 5.5,  "ĐÔNG ←", **dl)
    ax.text(1.5, 4.5,  "→ TÂY", **dl)

    # ── Nhãn trung tâm ───────────────────────────────────────────
    lbl = "🟢 Bắc–Nam" if action == 0 else "🟢 Đông–Tây"
    ax.text(5, 5, f"Bước {step}\n{lbl}",
            fontsize=8.5, color="white",
            ha="center", va="center", zorder=9,
            bbox=dict(boxstyle="round,pad=0.35",
                      facecolor="#000015", alpha=0.80))

    plt.tight_layout(pad=0.1)
    return fig


# ================================================================
#  TAB 1: MÔ PHỎNG
# ================================================================

def tab_simulation(models: dict) -> None:
    st.subheader("🚦 Mô phỏng giao lộ")

    # ── Cột điều khiển | Giao lộ | Biểu đồ ──────────────────────
    col_ctrl, col_vis, col_chart = st.columns([1.1, 1.8, 2.1])

    with col_ctrl:
        algo = st.selectbox(
            "Thuật toán",
            ["DQN", "DQN+LSTM", "ANN", "Q-Learning", "Rule-Based"],
            help="Chọn AI để điều khiển đèn"
        )
        n_steps = st.slider("Số bước", 40, 300, 100, step=10)
        speed   = st.slider("Giây/bước (phát tự động)",
                            0.05, 2.0, 0.4, step=0.05)
        seed    = st.number_input("Seed", 0, 9999, 42)
        st.markdown("---")
        run_btn   = st.button("▶  Chạy mô phỏng",
                              type="primary", use_container_width=True)
        auto_play = st.checkbox("⏯  Tự động phát", value=False)
        reset_btn = st.button("🔄  Reset", use_container_width=True)

    # ── Session state ─────────────────────────────────────────────
    ss = st.session_state
    if "history"  not in ss: ss.history  = []
    if "sim_step" not in ss: ss.sim_step = 0

    if reset_btn:
        ss.history  = []
        ss.sim_step = 0
        st.rerun()

    if run_btn:
        with st.spinner(f"Đang chạy {algo} ({n_steps} bước)..."):
            ss.history  = run_simulation(algo, models, n_steps, int(seed))
            ss.sim_step = 0

    # ── Chưa có dữ liệu ──────────────────────────────────────────
    if not ss.history:
        with col_vis:
            st.info("👈 Nhấn **▶ Chạy mô phỏng** để bắt đầu")
        return

    history = ss.history
    total   = len(history)

    # ── Slider bước ──────────────────────────────────────────────
    with col_ctrl:
        idx = st.slider("📍 Bước", 0, total - 1,
                        ss.sim_step, key="step_sl")
        ss.sim_step = idx

    d = history[idx]

    # ── Metrics ───────────────────────────────────────────────────
    with col_ctrl:
        st.metric("Tổng xe",        d["total_cars"])
        st.metric("Reward bước",    f"{d['reward']:.0f}")
        st.metric("Reward tích lũy",f"{d['cum_reward']:.0f}")
        lbl = "🟢 Bắc–Nam" if d["action"] == 0 else "🟢 Đông–Tây"
        st.markdown(f"**Đèn xanh:** {lbl}")

    # ── Giao lộ ───────────────────────────────────────────────────
    with col_vis:
        fig = draw_intersection(d)
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    # ── Biểu đồ ───────────────────────────────────────────────────
    with col_chart:
        df = pd.DataFrame(history[: idx + 1])

        BG2  = "#0f0f1a"
        PLOT = "#1a1a2e"
        fig2, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(5.2, 5.2), facecolor=BG2)

        for ax in (ax1, ax2):
            ax.set_facecolor(PLOT)
            ax.tick_params(colors="#888")
            for sp in ax.spines.values():
                sp.set_edgecolor("#333")

        # Reward tích lũy
        c = ALGO_COLORS.get(algo, "#888")
        ax1.plot(df["step"], df["cum_reward"],
                 color=c, lw=2, zorder=3)
        ax1.fill_between(df["step"], df["cum_reward"],
                         alpha=0.18, color=c)
        ax1.set_title("Reward Tích Lũy", color="white", fontsize=10)
        ax1.set_ylabel("Reward", color="#888", fontsize=9)
        ax1.grid(alpha=0.15)

        # Số xe mỗi bước
        bar_c = ["#ff4d4d" if v > 50 else "#ffd93d"
                 for v in df["total_cars"]]
        ax2.bar(df["step"], df["total_cars"],
                color=bar_c, width=0.9, alpha=0.85)
        ax2.set_title("Tổng Xe Tại Giao Lộ", color="white", fontsize=10)
        ax2.set_ylabel("Số xe", color="#888", fontsize=9)
        ax2.set_xlabel("Bước", color="#888", fontsize=9)
        ax2.grid(alpha=0.15, axis="y")

        plt.tight_layout(pad=1.0)
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

    # ── Tự động phát ─────────────────────────────────────────────
    if auto_play:
        if idx < total - 1:
            time.sleep(speed)
            ss.sim_step = idx + 1
            st.rerun()
        else:
            st.success("✅ Đã phát hết mô phỏng. Nhấn Reset hoặc chạy lại.")


# ================================================================
#  TAB 2: SO SÁNH
# ================================================================

def tab_comparison(models: dict) -> None:
    st.subheader("📊 So sánh 5 thuật toán")

    col_l, col_r = st.columns([1, 3])

    with col_l:
        ep  = st.slider("Số episode đánh giá", 30, 300, 100, step=10)
        stp = st.slider("Bước / episode",       20, 100,  50, step=10)
        go  = st.button("🔍 Chạy đánh giá", type="primary",
                        use_container_width=True)

    ss = st.session_state
    if "cmp_res" not in ss:
        ss.cmp_res = None

    if go:
        env = TrafficEnv(max_cars=MAX_CARS, green_flow=4, arrival_rate=2.0)
        res = {}
        tasks = []

        if models["q_table"]:
            tasks.append(("Q-Learning",
                          lambda: evaluate_rl_agent(env, models["q_table"], ep, stp)))
        if models["ann"]:
            tasks.append(("ANN",
                          lambda: evaluate_ann_agent(env, models["ann"],
                                                     MAX_CARS, ep, stp)))
        if models["dqn"]:
            tasks.append(("DQN",
                          lambda: evaluate_dqn_agent(env, models["dqn"], ep, stp)))
        if models["dqn_lstm"] and models["lstm"]:
            tasks.append(("DQN+LSTM",
                          lambda: evaluate_dqn_lstm_agent(
                              env, models["dqn_lstm"], models["lstm"],
                              LSTM_SEQ, ep, stp)))
        tasks.append(("Rule-Based",
                      lambda: evaluate_rule_based(env, ep, stp)))

        pb = st.progress(0, text="Bắt đầu đánh giá...")
        for i, (name, fn) in enumerate(tasks):
            pb.progress((i + 1) / len(tasks),
                        text=f"Đang đánh giá {name}...")
            r, c = fn()
            res[name] = {"rewards": r, "cars": c}
        pb.empty()
        ss.cmp_res = res
        st.success("✅ Đánh giá hoàn tất!")

    if not ss.cmp_res:
        with col_r:
            st.info("👈 Nhấn **🔍 Chạy đánh giá** để xem kết quả so sánh.")
        return

    res   = ss.cmp_res
    names = list(res.keys())

    # ── Bảng tổng hợp ────────────────────────────────────────────
    rows = []
    for name in names:
        r = res[name]["rewards"]
        c = res[name]["cars"]
        rows.append({
            "Thuật toán":       name,
            "Reward TB":        round(float(np.mean(r)), 1),
            "Reward tốt nhất":  round(float(np.max(r)),  1),
            "Độ lệch chuẩn":    round(float(np.std(r)),  1),
            "Xe TB còn lại":    round(float(np.mean(c)), 1),
        })

    rows.sort(key=lambda x: x["Reward TB"], reverse=True)
    for i, row in enumerate(rows):
        row["Hạng"] = f"#{i + 1}"

    with col_r:
        df_table = pd.DataFrame(rows)[
            ["Hạng", "Thuật toán", "Reward TB",
             "Reward tốt nhất", "Độ lệch chuẩn", "Xe TB còn lại"]
        ]
        st.dataframe(df_table, use_container_width=True, hide_index=True)

    # ── Biểu đồ ───────────────────────────────────────────────────
    BG3 = "#0f0f1a"
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), facecolor=BG3)
    clrs = [ALGO_COLORS.get(n, "#888") for n in names]

    avg_r = [np.mean(res[n]["rewards"]) for n in names]
    avg_c = [np.mean(res[n]["cars"])    for n in names]

    for ax in axes:
        ax.set_facecolor("#1a1a2e")
        ax.tick_params(colors="#aaa")
        for sp in ax.spines.values():
            sp.set_edgecolor("#333")

    # A: Reward TB
    bars = axes[0].bar(names, avg_r, color=clrs,
                       edgecolor="#555", linewidth=0.7)
    for bar, val in zip(bars, avg_r):
        axes[0].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() * 0.97,
                     f"{val:.0f}",
                     ha="center", va="top", fontsize=9,
                     fontweight="bold", color="white")
    axes[0].set_title("Reward Trung Bình\n(cao hơn = tốt hơn)",
                      color="white", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Reward TB", color="#888")
    axes[0].tick_params(axis="x", colors="white", labelsize=8)
    axes[0].grid(axis="y", alpha=0.15)

    # B: Số xe TB
    bars2 = axes[1].bar(names, avg_c, color=clrs,
                        edgecolor="#555", linewidth=0.7)
    for bar, val in zip(bars2, avg_c):
        axes[1].text(bar.get_x() + bar.get_width() / 2,
                     bar.get_height() * 0.97,
                     f"{val:.1f}",
                     ha="center", va="top", fontsize=9,
                     fontweight="bold", color="white")
    axes[1].set_title("Số Xe TB Còn Lại\n(thấp hơn = tốt hơn)",
                      color="white", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("Số xe TB", color="#888")
    axes[1].tick_params(axis="x", colors="white", labelsize=8)
    axes[1].grid(axis="y", alpha=0.15)

    # C: Box plot phân phối reward
    bp = axes[2].boxplot(
        [res[n]["rewards"] for n in names],
        patch_artist=True,
        medianprops=dict(color="white", linewidth=2),
        whiskerprops=dict(color="#888"),
        capprops=dict(color="#888"),
        flierprops=dict(marker="o", markerfacecolor="#888",
                        markersize=3, alpha=0.5),
    )
    for patch, c in zip(bp["boxes"], clrs):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    axes[2].set_xticklabels(names, color="white", fontsize=8)
    axes[2].set_title("Phân Phối Reward\n(box plot)",
                      color="white", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("Reward", color="#888")
    axes[2].grid(axis="y", alpha=0.15)

    plt.tight_layout(pad=1.5)
    with col_r:
        st.pyplot(fig, use_container_width=True)
    plt.close(fig)


# ================================================================
#  TAB 3: GIỚI THIỆU
# ================================================================

def tab_about() -> None:
    st.subheader("ℹ️ Giới thiệu hệ thống")

    st.markdown("""
    ### 🎯 Mục tiêu
    So sánh **5 thuật toán AI** điều khiển đèn giao thông tại giao lộ 4 hướng.
    Phần thưởng = **âm tổng số xe** → tối thiểu hóa tắc nghẽn.
    """)

    st.markdown("---")

    algos = [
        ("📏 Rule-Based",
         "Quy tắc cứng: bật xanh cho trục có nhiều xe hơn.",
         "Đơn giản, không cần học",
         "Không tối ưu, không thích nghi"),
        ("📊 Q-Learning",
         "Học bảng Q(s,a). State rời rạc 5 mức × 4 hướng = **625 trạng thái**.",
         "Lý thuyết đảm bảo hội tụ",
         "State phải rời rạc, không scale tốt"),
        ("🧠 ANN",
         "Mạng nơ-ron 3 lớp học **Behavioral Cloning** từ Q-agent.",
         "State liên tục, inference nhanh",
         "Phụ thuộc chất lượng Q-agent"),
        ("⚡ DQN",
         "Deep Q-Network: mạng nơ-ron xấp xỉ Q(s,a). **Experience Replay + Target Network**.",
         "State liên tục, ổn định, không cần rời rạc hóa",
         "Cần warmup & nhiều episode hơn"),
        ("🔮 DQN+LSTM",
         "State 8D = current 4D + **LSTM predicted 4D**. Biết trước xe sắp đến.",
         "Quyết định proactive, tận dụng thông tin tương lai",
         "Phức tạp hơn, cần train 2 model"),
    ]

    cols = st.columns(len(algos))
    for col, (name, desc, pro, con) in zip(cols, algos):
        with col:
            st.markdown(f"**{name}**")
            st.caption(desc)
            st.markdown(f"✅ {pro}")
            st.markdown(f"⚠️ {con}")

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.markdown("""
        ### 🏗️ Môi trường
        | Thuộc tính     | Giá trị                        |
        |----------------|--------------------------------|
        | State          | `[north, south, east, west]`   |
        | Action         | 0 = Bắc-Nam xanh / 1 = Đông-Tây xanh |
        | Reward         | `-sum(state)` mỗi bước         |
        | Xe đến         | Poisson(λ = 2.0)               |
        | Max xe/hướng   | 20                             |
        | State space    | 5⁴ = 625 (rời rạc)             |
        """)

    with c2:
        st.markdown("""
        ### 📁 Cấu trúc project
        ```
        simulation.py     ← Môi trường TrafficEnv
        train.py          ← Q-Learning tabular
        ann_model.py      ← ANN numpy thuần
        dqn_model.py      ← DQN + ReplayBuffer
        lstm_predictor.py ← LSTM BPTT numpy
        evaluate.py       ← Đánh giá & so sánh
        utils.py          ← Đồ thị & tiện ích
        app.py            ← Streamlit UI (file này)
        ```
        """)

    st.markdown("---")
    st.markdown("""
    ### 📈 Kết quả đã ghi nhận (200 episode đánh giá)

    | Hạng | Thuật toán | Reward TB | Xe TB | Cải thiện vs Rule-Based |
    |------|-----------|-----------|-------|------------------------|
    | 🥇 1 | **DQN**   | -2322.9   | 48.7  | **+28.5%**             |
    | 🥈 2 | ANN       | -2363.5   | 49.2  | +27.3%                 |
    | 🥉 3 | DQN+LSTM  | -2550.9   | 52.7  | +21.5%                 |
    | 4    | Q-Learning| -2629.0   | 55.6  | +19.1%                 |
    | 5    | Rule-Based| -3251.0   | 76.6  | baseline               |
    """)


# ================================================================
#  TAB 4: BIỂU ĐỒ TRAINING
# ================================================================

PLOT_FILES = [
    ("reward_plot.png",      "Reward qua 2500 episodes huấn luyện",
     "Moving average reward tăng dần — DQN học cách tối ưu hóa hàng đợi."),
    ("dqn_training.png",     "Quá trình huấn luyện DQN",
     "Loss giảm và reward ổn định — dấu hiệu hội tụ tốt."),
    ("comparison_plot.png",  "So sánh 5 thuật toán",
     "DQN cải tiến đạt reward cao nhất, vượt Rule-Based 28%."),
    ("cars_comparison.png",  "Số xe theo thời gian",
     "DQN giữ hàng đợi thấp hơn đáng kể so với Fixed-Time."),
    ("ann_loss.png",         "ANN training loss",
     "Cross-entropy giảm qua các epochs — ANN học behavioral cloning từ Q-agent."),
    ("lstm_results.png",     "LSTM prediction accuracy",
     "LSTM dự đoán lưu lượng xe 1 bước tới — cung cấp state 8D cho DQN+LSTM."),
    ("training_progress.png","Tổng hợp quá trình học",
     "Convergence tổng hợp của DQN cải tiến với Adam optimizer."),
]


def tab_plots() -> None:
    st.subheader("📈 Biểu đồ Huấn luyện")
    st.caption("Kết quả thực nghiệm từ 2500 episodes, 375.000 Adam update steps.")

    # Tìm thư mục plots/
    plots_dir = Path(_ROOT) / "plots"

    available = [(f, t, d) for f, t, d in PLOT_FILES
                 if (plots_dir / f).exists()]

    if not available:
        st.warning(f"Không tìm thấy ảnh trong `{plots_dir}`. "
                   "Chạy `python src/main.py` để tạo plots.")
        return

    # Hiển thị 2 cột
    cols = st.columns(2)
    for i, (fname, title, desc) in enumerate(available):
        with cols[i % 2]:
            st.markdown(f"**{title}**")
            st.image(str(plots_dir / fname), use_container_width=True)
            st.caption(desc)
            st.markdown("")


# ================================================================
#  MAIN
# ================================================================

def main() -> None:
    # ── Hero ──────────────────────────────────────────────────────
    st.markdown(
        '<p class="hero-title">🚦 Traffic Light AI</p>',
        unsafe_allow_html=True
    )
    st.markdown(
        "Mô phỏng & so sánh **5 thuật toán AI** điều khiển đèn giao thông "
        "tại giao lộ 4 hướng — _Rule-Based · Q-Learning · ANN · DQN · DQN+LSTM_"
    )

    models = load_models()
    n_loaded = sum(1 for v in models.values() if v is not None)

    # ── Sidebar ───────────────────────────────────────────────────
    with st.sidebar:
        st.markdown("### 📦 Model")
        for lbl, key in [("Q-table",  "q_table"),
                          ("ANN",      "ann"),
                          ("DQN",      "dqn"),
                          ("DQN+LSTM", "dqn_lstm"),
                          ("LSTM",     "lstm")]:
            icon = "✅" if models[key] else "❌"
            st.markdown(f"{icon} `{lbl}`")

        st.markdown(f"**{n_loaded}/5 model sẵn sàng**")

        st.markdown("---")
        st.markdown("**Hướng dẫn nhanh**")
        st.markdown("1. Vào tab **Mô phỏng**")
        st.markdown("2. Chọn thuật toán AI")
        st.markdown("3. Nhấn **▶ Chạy mô phỏng**")
        st.markdown("4. Bật **⏯ Tự động phát** để xem real-time")
        st.markdown("5. Vào **So sánh** để benchmark tất cả")

        st.markdown("---")
        st.markdown("**Thông số môi trường**")
        st.markdown("- Max xe/hướng: `20`")
        st.markdown("- Xe đến: `Poisson(λ=2.0)`")
        st.markdown("- Action: `0=NS xanh / 1=EW xanh`")

        if n_loaded < 5:
            st.markdown("---")
            st.warning(
                f"⚠️ {5 - n_loaded} model chưa tải được.\n\n"
                "Chạy training:\n```\npython src/main.py\n```"
            )

    # ── Tabs ──────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🚦  Mô phỏng",
        "📊  So sánh",
        "📈  Biểu đồ",
        "ℹ️  Giới thiệu",
    ])

    with tab1:
        tab_simulation(models)
    with tab2:
        tab_comparison(models)
    with tab3:
        tab_plots()
    with tab4:
        tab_about()


if __name__ == "__main__":
    main()
