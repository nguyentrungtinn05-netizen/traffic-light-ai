"""
=============================================================
FILE: main.py
MÔ TẢ: Pipeline đầy đủ — 5 phương pháp so sánh + Bonus Multi-Phase

  BUOC 1 — Tao du lieu mo phong       (traffic_data.csv)
  BUOC 2 — Khoi tao moi truong
  BUOC 3 — Huan luyen Q-Learning       (q_table.pkl)
  BUOC 4 — Huan luyen ANN              (ann_model.pkl)  [Behavioral Cloning]
  BUOC 5 — Huan luyen DQN              (dqn_agent.pkl)  [Neural Q-function]
  BUOC 6 — Huan luyen LSTM             (lstm_model.pkl) [Traffic Predictor]
  BUOC 7 — Huan luyen DQN+LSTM         (dqn_lstm.pkl)   [Augmented State]
  BUOC 8 — [BONUS] Multi-Phase DQN     (dqn_mp.pkl)     [4 hanh dong, 8D state]
  BUOC 9 — Danh gia 5 phuong phap
  BUOC 10— Xuat do thi

CACH CHAY:
  python -X utf8 main.py
=============================================================
"""

import sys
import io
import os
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.chdir(_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

import random
import numpy as np

from simulation     import TrafficEnv, MultiPhaseTrafficEnv
from train          import train_q_learning
from ann_model      import (TrafficANN, collect_rl_experience,
                             normalize, train_val_split, save_ann)
from dqn_model      import DQNAgent, train_dqn, save_dqn
from lstm_predictor import (TrafficLSTM, generate_sequences,
                             split_sequences, save_lstm)
from evaluate       import (evaluate_rl_agent, evaluate_ann_agent,
                             evaluate_dqn_agent, evaluate_dqn_lstm_agent,
                             evaluate_dqn_multiphase, evaluate_rule_based,
                             print_comparison_table, demo_single_episode)
from utils          import (generate_traffic_data, plot_rewards,
                             plot_training_progress, plot_ann_loss,
                             plot_dqn_training, plot_lstm_results,
                             plot_three_way_comparison, plot_cars_comparison,
                             save_model)


# ================================================================
#  SIÊU THAM SỐ
# ================================================================

# ── Môi trường ────────────────────────────────────────────────────
MAX_CARS     = 20
GREEN_FLOW   = 4
ARRIVAL_RATE = 2.0
N_BINS       = 5

# ── Q-Learning ────────────────────────────────────────────────────
QL_EPISODES    = 1000
QL_STEPS       = 50
QL_ALPHA       = 0.1
QL_GAMMA       = 0.9
QL_EPS_START   = 1.0
QL_EPS_END     = 0.01
QL_EPS_DECAY   = 0.995

# ── ANN ──────────────────────────────────────────────────────────
ANN_SAMPLES    = 6000
ANN_EPOCHS     = 150
ANN_BATCH      = 32
ANN_LR         = 0.01

# ── DQN (5D state, 2 actions) — Dueling Double DQN + Adam ────────
# State 5D: [north/max, south/max, east/max, west/max, current_phase]
# Optimizer: Adam (thay SGD — hội tụ nhanh ~3×)
# Reward:    cleared×2 − total×0.3 − max_q×0.7 + clipping
DQN_EPISODES   = 2500      # 1500 → 2500  : train lâu hơn
DQN_STEPS      = 150       # 100  → 150   : mỗi episode dài hơn
DQN_WARMUP     = 3000      # 2000 → 3000  : buffer đủ đa dạng
DQN_LR         = 0.0005    # giữ nguyên, Adam không cần điều chỉnh nhiều
DQN_GAMMA      = 0.97
DQN_EPS_START  = 1.0
DQN_EPS_END    = 0.01
DQN_EPS_DECAY  = 0.9975    # 0.998 → 0.9975: khám phá lâu hơn với 2500 ep
DQN_BUFFER     = 50_000
DQN_BATCH      = 128
DQN_TARGET_UPD = 200       # (dự phòng, dùng soft update)

# ── LSTM ──────────────────────────────────────────────────────────
LSTM_SEQ_LEN   = 8
LSTM_HIDDEN    = 32
LSTM_SAMPLES   = 2000
LSTM_EPOCHS    = 80
LSTM_BATCH     = 64
LSTM_LR        = 0.001

# ── DQN+LSTM (8D state, 2 actions) ───────────────────────────────
DQL_EPISODES   = 800
DQL_STEPS      = 50
DQL_WARMUP     = 500

# ── Multi-Phase DQN (8D state, 4 actions) ────────────────────────
MP_EPISODES    = 600
MP_STEPS       = 50
MP_WARMUP      = 400

# ── Đánh giá ─────────────────────────────────────────────────────
EVAL_EPISODES  = 200
EVAL_STEPS     = 50

RANDOM_SEED    = 42


# ================================================================
#  MAIN
# ================================================================

def main() -> None:
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)

    _header("PIPELINE: RL + ANN + DQN + LSTM + MULTI-PHASE")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 1: DỮ LIỆU
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 1/10 — Tao du lieu giao thong mo phong")
    generate_traffic_data(n_samples=1000, max_cars=MAX_CARS,
                          save_path="data/traffic_data.csv")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 2: MÔI TRƯỜNG
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 2/10 — Khoi tao moi truong")
    env    = TrafficEnv(MAX_CARS, GREEN_FLOW, ARRIVAL_RATE, N_BINS)
    env_mp = MultiPhaseTrafficEnv(max_cars=15, arrival_rate=1.5)
    print(f"  TrafficEnv       : state 4D, 2 actions, {N_BINS}^4={N_BINS**4} states")
    print(f"  MultiPhaseEnv    : state 8D, 4 actions (4-phase traffic light)")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 3: Q-LEARNING
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 3/10 — Huan luyen Q-Learning (tabular)")
    q_table, ql_rewards, _ = train_q_learning(
        env, QL_EPISODES, QL_STEPS, QL_ALPHA, QL_GAMMA,
        QL_EPS_START, QL_EPS_END, QL_EPS_DECAY, print_every=200)
    save_model(q_table, "models/q_table.pkl")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 4: ANN
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 4/10 — Huan luyen ANN (Behavioral Cloning)")
    X_raw, y = collect_rl_experience(env, q_table, ANN_SAMPLES, QL_STEPS)
    X_norm   = normalize(X_raw, MAX_CARS)
    Xtr, Xvl, ytr, yvl = train_val_split(X_norm, y, val_ratio=0.2)
    print(f"  Train: {len(Xtr)} | Val: {len(Xvl)}")
    ann = TrafficANN(4, 16, 8, ANN_LR)
    ann.train(Xtr, ytr, Xvl, yvl, ANN_EPOCHS, ANN_BATCH, print_every=50)
    save_ann(ann, "models/ann_model.pkl")
    val_acc = np.mean(ann.predict(Xvl) == yvl.flatten()) * 100
    print(f"  Val accuracy: {val_acc:.1f}%")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 5: DQN
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 5/10 — Huan luyen DQN (Neural Q-function, state 5D)")
    dqn_agent = DQNAgent(
        state_dim=5, n_actions=2, hidden_sizes=(128, 64),
        lr=DQN_LR, gamma=DQN_GAMMA,
        epsilon_start=DQN_EPS_START, epsilon_end=DQN_EPS_END,
        epsilon_decay=DQN_EPS_DECAY,
        buffer_capacity=DQN_BUFFER, batch_size=DQN_BATCH,
        target_update_freq=DQN_TARGET_UPD)
    dqn_rewards = train_dqn(env, dqn_agent, DQN_EPISODES, DQN_STEPS,
                             DQN_WARMUP, print_every=200)
    save_dqn(dqn_agent, "models/dqn_agent.pkl")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 6: LSTM
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 6/10 — Huan luyen LSTM Traffic Predictor")
    print("  [6a] Tao chuoi thoi gian tu mo phong...")
    X_seq, Y_seq = generate_sequences(env, LSTM_SAMPLES, LSTM_SEQ_LEN, MAX_CARS)
    Xs_tr, Xs_vl, Ys_tr, Ys_vl = split_sequences(X_seq, Y_seq, val_ratio=0.2)

    print("  [6b] Huan luyen LSTM...")
    lstm = TrafficLSTM(4, LSTM_HIDDEN, 4, LSTM_LR)
    lstm.train(Xs_tr, Ys_tr, Xs_vl, Ys_vl,
               LSTM_EPOCHS, LSTM_BATCH, print_every=20)
    save_lstm(lstm, "models/lstm_model.pkl")

    # Tính RMSE trên validation
    val_pred_seq  = lstm._forward(Xs_vl)
    val_pred_last = val_pred_seq[:, -1, :]
    lstm_rmse     = float(np.sqrt(np.mean((val_pred_last - Ys_vl) ** 2)))
    print(f"  Val RMSE (normalized): {lstm_rmse:.4f}")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 7: DQN + LSTM
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 7/10 — Huan luyen DQN+LSTM (state 8D = current+predicted)")
    print("  LSTM da duoc dong bang — chi dung lam feature extractor")
    print(f"  State: 4D (hien tai) + 4D (LSTM du doan) = 8D")

    dql_agent = DQNAgent(
        state_dim=8, n_actions=2, hidden_sizes=(128, 64),
        lr=DQN_LR, gamma=DQN_GAMMA,
        epsilon_start=DQN_EPS_START, epsilon_end=DQN_EPS_END,
        epsilon_decay=DQN_EPS_DECAY,
        buffer_capacity=DQN_BUFFER, batch_size=DQN_BATCH,
        target_update_freq=DQN_TARGET_UPD)

    dql_rewards = _train_dqn_lstm(env, dql_agent, lstm,
                                  DQL_EPISODES, DQL_STEPS, DQL_WARMUP,
                                  LSTM_SEQ_LEN, MAX_CARS, print_every=200)
    save_dqn(dql_agent, "models/dqn_lstm.pkl")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 8: BONUS — MULTI-PHASE DQN
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 8/10 — [BONUS] Multi-Phase DQN (4 hanh dong, state 8D)")
    print("  MultiPhaseEnv: moi huong co 2 lan (thang + re trai)")
    print("  State space: 5^8 = 390,625 trang thai → Q-table khong kha thi")
    print("  DQN xu ly tot: chi can 8D input cho mang no-ron")

    dqn_mp = DQNAgent(
        state_dim=8, n_actions=4, hidden_sizes=(128, 64),
        lr=DQN_LR, gamma=DQN_GAMMA,
        epsilon_start=1.0, epsilon_end=0.02, epsilon_decay=0.996,
        buffer_capacity=DQN_BUFFER, batch_size=DQN_BATCH,
        target_update_freq=DQN_TARGET_UPD)
    mp_rewards = _train_dqn_multiphase(env_mp, dqn_mp,
                                       MP_EPISODES, MP_STEPS, MP_WARMUP,
                                       print_every=150)
    save_dqn(dqn_mp, "models/dqn_mp.pkl")

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 9: ĐÁNH GIÁ
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 9/10 — Danh gia 5 phuong phap (cung TrafficEnv)")

    print("  [1/5] Q-Learning...")
    rl_r,  rl_c  = evaluate_rl_agent(env, q_table,   EVAL_EPISODES, EVAL_STEPS)
    print("  [2/5] ANN...")
    ann_r, ann_c = evaluate_ann_agent(env, ann, MAX_CARS, EVAL_EPISODES, EVAL_STEPS)
    print("  [3/5] DQN...")
    dqn_r, dqn_c = evaluate_dqn_agent(env, dqn_agent, EVAL_EPISODES, EVAL_STEPS)
    print("  [4/5] DQN+LSTM...")
    dql_r, dql_c = evaluate_dqn_lstm_agent(env, dql_agent, lstm,
                                            LSTM_SEQ_LEN, EVAL_EPISODES, EVAL_STEPS)
    print("  [5/5] Rule-Based...")
    rb_r,  rb_c  = evaluate_rule_based(env, EVAL_EPISODES, EVAL_STEPS)

    results = {
        "Q-Learning": {"rewards": rl_r,  "cars": rl_c},
        "ANN":        {"rewards": ann_r,  "cars": ann_c},
        "DQN":        {"rewards": dqn_r,  "cars": dqn_c},
        "DQN+LSTM":   {"rewards": dql_r,  "cars": dql_c},
        "Rule-Based": {"rewards": rb_r,   "cars": rb_c},
    }
    print_comparison_table(results)

    # Demo so sánh quyết định
    demo_single_episode(env, q_table, ann, MAX_CARS, steps=8)

    # ─────────────────────────────────────────────────────────────
    # BƯỚC 10: ĐỒ THỊ
    # ─────────────────────────────────────────────────────────────
    _section("BUOC 10/10 — Xuat do thi")

    plot_rewards(ql_rewards,  "plots/reward_plot.png",       window=50)
    plot_training_progress(ql_rewards, "plots/training_progress.png")
    plot_ann_loss(ann.loss_history, ann.val_loss_history, "plots/ann_loss.png")
    plot_dqn_training(dqn_rewards, dqn_agent.loss_history, "plots/dqn_training.png")

    # LSTM: lấy predictions trên val để vẽ
    _vp = lstm._forward(Xs_vl[:50])[:, -1, :]
    plot_lstm_results(lstm.loss_history, lstm.val_loss_history,
                      _vp, Ys_vl[:50], "plots/lstm_results.png")

    plot_three_way_comparison(results, "plots/comparison_plot.png")
    plot_cars_comparison(results,      "plots/cars_comparison.png")

    # ─────────────────────────────────────────────────────────────
    _header("HOAN TAT")
    output_files = [
        ("Du lieu",  "data/traffic_data.csv",        "1000 mau giao thong"),
        ("Mo hinh",  "models/q_table.pkl",           "Q-Learning"),
        ("Mo hinh",  "models/ann_model.pkl",         "ANN (Behavioral Cloning)"),
        ("Mo hinh",  "models/dqn_agent.pkl",         "DQN (4D state)"),
        ("Mo hinh",  "models/dqn_lstm.pkl",          "DQN+LSTM (8D state)"),
        ("Mo hinh",  "models/lstm_model.pkl",        "LSTM Traffic Predictor"),
        ("Mo hinh",  "models/dqn_mp.pkl",            "DQN Multi-Phase (BONUS)"),
        ("Do thi",   "plots/reward_plot.png",        "Q-Learning training"),
        ("Do thi",   "plots/training_progress.png",  "Q-Learning 4 giai doan"),
        ("Do thi",   "plots/ann_loss.png",           "ANN loss"),
        ("Do thi",   "plots/dqn_training.png",       "DQN training"),
        ("Do thi",   "plots/lstm_results.png",       "LSTM predictions"),
        ("Do thi",   "plots/comparison_plot.png",    "So sanh 5 phuong phap"),
        ("Do thi",   "plots/cars_comparison.png",    "So xe con lai"),
    ]
    for cat, fname, desc in output_files:
        print(f"  [{cat:<8}] {fname:<28} <- {desc}")
    print()


# ================================================================
#  HELPER: TRAIN DQN+LSTM
# ================================================================

def _train_dqn_lstm(env, agent, lstm, episodes, steps, warmup,
                    seq_len, max_cars, print_every=100) -> list:
    """Training loop cho DQN+LSTM với augmented state (8D)."""
    import random as _rnd

    episode_rewards = []

    # Warmup với random policy
    print(f"  [Warmup] {warmup} buoc ngau nhien...")
    sc = 0
    while sc < warmup:
        env.reset()
        hist = [env.get_state_raw().astype(float) / max_cars] * seq_len
        for _ in range(steps):
            cur = env.get_state_raw().astype(float) / max_cars
            hist.pop(0); hist.append(cur)
            pred    = np.clip(lstm.predict_next(np.array(hist)), 0, 1)
            aug     = np.concatenate([cur, pred])
            action  = _rnd.randint(0, 1)
            _, reward, done = env.step(action)
            nxt_cur = env.get_state_raw().astype(float) / max_cars
            nxt_hist = hist[1:] + [nxt_cur]
            nxt_pred = np.clip(lstm.predict_next(np.array(nxt_hist)), 0, 1)
            nxt_aug  = np.concatenate([nxt_cur, nxt_pred])
            agent.store(aug, action, reward, nxt_aug, done)
            sc += 1
            if done: break

    print(f"  Buffer: {len(agent.replay)}")

    for episode in range(episodes):
        env.reset()
        hist = [env.get_state_raw().astype(float) / max_cars] * seq_len
        total_reward = 0.0

        for _ in range(steps):
            cur  = env.get_state_raw().astype(float) / max_cars
            hist.pop(0); hist.append(cur)
            pred = np.clip(lstm.predict_next(np.array(hist)), 0, 1)
            aug  = np.concatenate([cur, pred])

            action = agent.select_action(aug)
            _, reward, done = env.step(action)
            nxt_cur  = env.get_state_raw().astype(float) / max_cars
            nxt_hist = hist[1:] + [nxt_cur]
            nxt_pred = np.clip(lstm.predict_next(np.array(nxt_hist)), 0, 1)
            nxt_aug  = np.concatenate([nxt_cur, nxt_pred])

            agent.store(aug, action, reward, nxt_aug, done)
            agent.train_step()
            total_reward += reward
            if done: break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        if (episode + 1) % print_every == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"  Ep {episode+1:5d}/{episodes} | "
                  f"Reward TB: {avg:8.1f} | Eps: {agent.epsilon:.4f}")

    return episode_rewards


# ================================================================
#  HELPER: TRAIN DQN MULTI-PHASE
# ================================================================

def _train_dqn_multiphase(env_mp, agent, episodes, steps,
                           warmup, print_every=100) -> list:
    """Training loop cho DQN trên MultiPhaseTrafficEnv."""
    import random as _rnd

    episode_rewards = []

    print(f"  [Warmup] {warmup} buoc ngau nhien (4 hanh dong)...")
    sc = 0
    while sc < warmup:
        state = env_mp.reset()
        for _ in range(steps):
            action = _rnd.randint(0, 3)
            nxt, reward, done = env_mp.step(action)
            agent.store(state, action, reward, nxt, done)
            state = nxt; sc += 1
            if done: break
    print(f"  Buffer: {len(agent.replay)}")

    for episode in range(episodes):
        state = env_mp.reset()
        total_reward = 0.0

        for _ in range(steps):
            action = agent.select_action(state)
            nxt, reward, done = env_mp.step(action)
            agent.store(state, action, reward, nxt, done)
            agent.train_step()
            total_reward += reward
            state = nxt
            if done: break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        if (episode + 1) % print_every == 0:
            avg = np.mean(episode_rewards[-100:])
            print(f"  Ep {episode+1:5d}/{episodes} | "
                  f"Reward TB: {avg:8.1f} | Eps: {agent.epsilon:.4f}")

    return episode_rewards


# ================================================================
#  TIỆN ÍCH
# ================================================================

def _header(title: str) -> None:
    w = 65
    print("\n" + "#" * w)
    if title:
        print(f"#  {title:<{w-4}}#")
        print("#" * w)
    print()


def _section(title: str) -> None:
    print("\n" + "=" * 65)
    print(f"  {title}")
    print("=" * 65)


if __name__ == "__main__":
    main()
