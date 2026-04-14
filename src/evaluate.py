"""
=============================================================
FILE: evaluate.py
MÔ TẢ: Đánh giá và so sánh hiệu suất của 3 phương pháp:
       1. Q-Learning (RL)      ← thuật toán học tăng cường
       2. ANN (Deep Learning)  ← mạng nơ-ron học từ Q-agent
       3. Rule-Based           ← quy tắc cứng (baseline)

TIÊU CHÍ SO SÁNH:
   - Phần thưởng tích lũy (càng cao / ít âm → càng tốt)
   - Số xe còn lại cuối episode (càng ít → giao thông thông thoáng)
=============================================================
"""

import numpy as np
from simulation    import TrafficEnv
from train         import epsilon_greedy
from ann_model     import TrafficANN, normalize
from dqn_model     import DQNAgent
from lstm_predictor import TrafficLSTM


# ================================================================
#  PHẦN 1: THUẬT TOÁN RULE-BASED (BASELINE)
# ================================================================

def rule_based_action(raw_state: np.ndarray) -> int:
    """
    Quy tắc điều khiển đèn đơn giản (không cần học):

    Logic:
        - Đếm tổng xe trục Bắc-Nam  (north + south)
        - Đếm tổng xe trục Đông-Tây (east  + west)
        - Bật đèn xanh cho trục CÓ NHIỀU XE HƠN

    Đây là chiến lược phổ biến nhất trong hệ thống đèn giao thông
    cơ bản thực tế. Không học, chỉ phản ứng tức thời.

    Args:
        raw_state: Mảng [north, south, east, west] – số xe thực tế

    Returns:
        int: 0 = xanh Bắc-Nam | 1 = xanh Đông-Tây
    """
    north, south, east, west = raw_state
    return 0 if (north + south) >= (east + west) else 1


# ================================================================
#  PHẦN 2: ĐÁNH GIÁ Q-LEARNING AGENT
# ================================================================

def evaluate_rl_agent(env: TrafficEnv,
                      q_table: dict,
                      episodes: int          = 200,
                      steps_per_episode: int = 50) -> tuple:
    """
    Đánh giá Q-Learning agent sau huấn luyện.

    Chế độ đánh giá: epsilon = 0.0 (khai thác hoàn toàn, không khám phá).
    Agent luôn chọn hành động có Q-value cao nhất đã học được.

    Args:
        env              : Môi trường TrafficEnv
        q_table          : Q-table đã huấn luyện
        episodes         : Số episode đánh giá
        steps_per_episode: Số bước mỗi episode

    Returns:
        tuple: (episode_rewards, episode_cars)
    """
    episode_rewards, episode_cars = [], []

    for _ in range(episodes):
        state        = env.reset()
        total_reward = 0

        for _ in range(steps_per_episode):
            # Epsilon = 0: luôn chọn hành động tốt nhất
            action = epsilon_greedy(q_table, state, epsilon=0.0)
            state, reward, done = env.step(action)
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)
        episode_cars.append(env.get_total_cars())

    return episode_rewards, episode_cars


# ================================================================
#  PHẦN 3: ĐÁNH GIÁ ANN AGENT
# ================================================================

def evaluate_ann_agent(env:      TrafficEnv,
                       ann:      TrafficANN,
                       max_cars: int = 20,
                       episodes: int = 200,
                       steps_per_episode: int = 50) -> tuple:
    """
    Đánh giá ANN agent trong môi trường mô phỏng.

    Khác với Q-agent (dùng trạng thái rời rạc), ANN dùng
    trạng thái thô (số xe thực tế) đã chuẩn hóa làm đầu vào.

    Quy trình mỗi bước:
        1. Lấy raw_state = [north, south, east, west]
        2. Chuẩn hóa: X = raw_state / max_cars
        3. Đưa vào ANN → nhận xác suất → áp ngưỡng 0.5 → action

    Args:
        env              : Môi trường TrafficEnv
        ann              : ANN đã huấn luyện
        max_cars         : Giá trị tối đa để chuẩn hóa
        episodes         : Số episode đánh giá
        steps_per_episode: Số bước mỗi episode

    Returns:
        tuple: (episode_rewards, episode_cars)
    """
    episode_rewards, episode_cars = [], []

    for _ in range(episodes):
        env.reset()
        total_reward = 0

        for _ in range(steps_per_episode):
            # Lấy trạng thái thô và chuẩn hóa
            raw   = env.get_state_raw().reshape(1, -1).astype(float)
            X_in  = normalize(raw, max_cars=max_cars)

            # ANN dự đoán hành động
            action = int(ann.predict(X_in)[0])

            _, reward, done = env.step(action)
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)
        episode_cars.append(env.get_total_cars())

    return episode_rewards, episode_cars


# ================================================================
#  PHẦN 3B: ĐÁNH GIÁ DQN AGENT
# ================================================================

def evaluate_dqn_agent(env:      TrafficEnv,
                       agent:    DQNAgent,
                       episodes: int = 200,
                       steps_per_episode: int = 50) -> tuple:
    """
    Đánh giá DQN Agent (epsilon = 0 — khai thác hoàn toàn).

    DQN dùng trạng thái LIÊN TỤC (normalized float),
    không cần rời rạc hóa như Q-Learning bảng.

    Args:
        env    : Môi trường TrafficEnv
        agent  : DQNAgent đã huấn luyện
        episodes, steps_per_episode: Cấu hình đánh giá

    Returns:
        tuple: (episode_rewards, episode_cars)
    """
    prev_eps      = agent.epsilon
    agent.epsilon = 0.0   # Tắt khám phá khi đánh giá

    episode_rewards, episode_cars = [], []

    for _ in range(episodes):
        env.reset()
        state        = env.get_state_raw().astype(float) / env.max_cars
        total_reward = 0.0

        for _ in range(steps_per_episode):
            action = agent.select_action(state)
            _, reward, done = env.step(action)
            state        = env.get_state_raw().astype(float) / env.max_cars
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)
        episode_cars.append(env.get_total_cars())

    agent.epsilon = prev_eps   # Khôi phục epsilon
    return episode_rewards, episode_cars


def evaluate_dqn_lstm_agent(env:      TrafficEnv,
                             agent:    DQNAgent,
                             lstm:     TrafficLSTM,
                             seq_len:  int = 8,
                             episodes: int = 200,
                             steps_per_episode: int = 50) -> tuple:
    """
    Đánh giá DQN+LSTM Agent.

    State được mở rộng: [current_4D + lstm_predicted_4D] = 8D.
    LSTM đã được huấn luyện TRƯỚC và ĐÓNG BĂNG (không cập nhật).
    → Không có nguy cơ nonstationarity.

    Quy trình mỗi bước:
      1. Cập nhật lịch sử trạng thái (rolling window, độ dài seq_len)
      2. LSTM dự đoán trạng thái tiếp theo từ lịch sử
      3. State_aug = concat(current, predicted) = 8D
      4. DQN chọn hành động từ state_aug

    Args:
        env     : Môi trường
        agent   : DQN Agent 8D đã huấn luyện
        lstm    : TrafficLSTM đã huấn luyện (đóng băng)
        seq_len : Độ dài chuỗi lịch sử cho LSTM
        episodes, steps_per_episode: Cấu hình

    Returns:
        tuple: (episode_rewards, episode_cars)
    """
    prev_eps      = agent.epsilon
    agent.epsilon = 0.0

    episode_rewards, episode_cars = [], []

    for _ in range(episodes):
        env.reset()

        # Buffer lưu lịch sử trạng thái (FIFO, độ dài seq_len)
        history = [env.get_state_raw().astype(float) / env.max_cars
                   for _ in range(seq_len)]   # Khởi tạo bằng state ban đầu

        total_reward = 0.0

        for _ in range(steps_per_episode):
            current = env.get_state_raw().astype(float) / env.max_cars

            # Cập nhật rolling window
            history.pop(0)
            history.append(current)

            # LSTM dự đoán bước tiếp
            seq_arr  = np.array(history)          # (seq_len, 4)
            predicted = lstm.predict_next(seq_arr)  # (4,)
            predicted = np.clip(predicted, 0.0, 1.0)

            # Ghép state: 4D current + 4D predicted = 8D
            state_aug = np.concatenate([current, predicted])

            action = agent.select_action(state_aug)
            _, reward, done = env.step(action)
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)
        episode_cars.append(env.get_total_cars())

    agent.epsilon = prev_eps
    return episode_rewards, episode_cars


def evaluate_dqn_multiphase(env_mp, agent: DQNAgent,
                             episodes: int = 200,
                             steps_per_episode: int = 50) -> tuple:
    """
    Đánh giá DQN agent trên MultiPhaseTrafficEnv (4 hành động, 8D state).

    Args:
        env_mp : MultiPhaseTrafficEnv
        agent  : DQN Agent với state_dim=8, n_actions=4
        episodes, steps_per_episode: Cấu hình

    Returns:
        tuple: (episode_rewards, episode_cars)
    """
    prev_eps      = agent.epsilon
    agent.epsilon = 0.0

    episode_rewards, episode_cars = [], []

    for _ in range(episodes):
        state        = env_mp.reset()   # 8D normalized
        total_reward = 0.0

        for _ in range(steps_per_episode):
            action = agent.select_action(state)
            state, reward, done = env_mp.step(action)
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)
        episode_cars.append(env_mp.get_total_cars())

    agent.epsilon = prev_eps
    return episode_rewards, episode_cars


# ================================================================
#  PHẦN 4: ĐÁNH GIÁ RULE-BASED AGENT
# ================================================================

def evaluate_rule_based(env: TrafficEnv,
                        episodes: int          = 200,
                        steps_per_episode: int = 50) -> tuple:
    """
    Đánh giá Rule-Based agent (baseline không học).

    Args:
        env              : Môi trường TrafficEnv
        episodes         : Số episode đánh giá
        steps_per_episode: Số bước mỗi episode

    Returns:
        tuple: (episode_rewards, episode_cars)
    """
    episode_rewards, episode_cars = [], []

    for _ in range(episodes):
        env.reset()
        total_reward = 0

        for _ in range(steps_per_episode):
            raw_state = env.get_state_raw()
            action    = rule_based_action(raw_state)
            _, reward, done = env.step(action)
            total_reward += reward
            if done:
                break

        episode_rewards.append(total_reward)
        episode_cars.append(env.get_total_cars())

    return episode_rewards, episode_cars


# ================================================================
#  PHẦN 5: IN BẢNG SO SÁNH 3 PHƯƠNG PHÁP
# ================================================================

def print_comparison_table(results: dict) -> None:
    """
    In bảng so sánh chi tiết kết quả của 3 phương pháp.

    Args:
        results: dict với keys là tên phương pháp, values là
                 {'rewards': list, 'cars': list}
                 Ví dụ: {'Q-Learning': {'rewards': [...], 'cars': [...]}, ...}
    """
    names = list(results.keys())

    # Thu thập số liệu
    stats = {}
    for name, data in results.items():
        r = data["rewards"]
        c = data["cars"]
        stats[name] = {
            "avg_reward" : np.mean(r),
            "best_reward": np.max(r),
            "worst_reward": np.min(r),
            "std_reward" : np.std(r),
            "avg_cars"   : np.mean(c),
        }

    col_w = 14   # chiều rộng mỗi cột

    print("\n" + "=" * (37 + col_w * len(names)))
    print("   KET QUA SO SANH: " + " | ".join(f"{n:^{col_w}}" for n in names))
    print("=" * (37 + col_w * len(names)))

    rows = [
        ("Phan thuong TB",        "avg_reward",   "{:>12.1f}"),
        ("Phan thuong tot nhat",  "best_reward",  "{:>12.1f}"),
        ("Phan thuong te nhat",   "worst_reward", "{:>12.1f}"),
        ("Do lech chuan",         "std_reward",   "{:>12.1f}"),
        ("So xe TB con lai",      "avg_cars",     "{:>12.1f}"),
    ]

    for label, key, fmt in rows:
        vals = " | ".join(fmt.format(stats[n][key]) for n in names)
        print(f"  {label:<33} {vals}")

    print("=" * (37 + col_w * len(names)))

    # ── Xếp hạng theo phần thưởng trung bình ─────────────────────
    ranked = sorted(names, key=lambda n: stats[n]["avg_reward"], reverse=True)

    print("\n  XEP HANG (tot nhat → te nhat):")
    for i, name in enumerate(ranked, 1):
        avg = stats[name]["avg_reward"]
        cars = stats[name]["avg_cars"]
        marker = " <-- TOT NHAT" if i == 1 else ""
        print(f"    {i}. {name:<18} Reward TB: {avg:8.1f} | Xe TB: {cars:5.1f}{marker}")

    # ── Tỷ lệ cải thiện ──────────────────────────────────────────
    best_name  = ranked[0]
    worst_name = ranked[-1]
    best_avg   = stats[best_name]["avg_reward"]
    worst_avg  = stats[worst_name]["avg_reward"]

    if worst_avg != 0:
        improve = (best_avg - worst_avg) / abs(worst_avg) * 100
        print(f"\n  {best_name} tot hon {worst_name}: {improve:.1f}%")

    print("=" * (37 + col_w * len(names)))


# ================================================================
#  PHẦN 6: DEMO TỪNG BƯỚC
# ================================================================

def demo_single_episode(env: TrafficEnv,
                        q_table: dict,
                        ann: TrafficANN,
                        max_cars: int = 20,
                        steps: int    = 10) -> None:
    """
    So sánh quyết định của 3 agent tại cùng một trạng thái giao thông.

    Với mỗi bước: in trạng thái và hành động của từng agent.
    Hữu ích để minh họa trực quan trong báo cáo.

    Args:
        env     : Môi trường
        q_table : Q-table đã huấn luyện
        ann     : ANN đã huấn luyện
        max_cars: Dùng để chuẩn hóa cho ANN
        steps   : Số bước demo
    """
    print("\n" + "=" * 75)
    print("   DEMO: SO SANH QUYET DINH CUA 3 AGENT (10 buoc)")
    print("=" * 75)
    print(f"  {'Buoc':>4} | {'Bac':>3} {'Nam':>3} {'Dong':>3} {'Tay':>3} "
          f"| {'Q-Learning':<18} | {'ANN':<18} | {'Rule-Based':<18}")
    print("  " + "-" * 71)

    action_label = {0: "Xanh Bac-Nam", 1: "Xanh Dong-Tay"}

    # Đặt lại cùng trạng thái ban đầu cho 3 agent
    # (thực tế sẽ diverge sau bước đầu vì env thay đổi)
    state_rl = env.reset()

    for step in range(1, steps + 1):
        raw = env.get_state_raw()

        # Q-Learning: dùng trạng thái rời rạc
        act_rl   = epsilon_greedy(q_table, state_rl, epsilon=0.0)
        # ANN: dùng trạng thái thô, chuẩn hóa
        X_in     = normalize(raw.reshape(1, -1).astype(float), max_cars)
        act_ann  = int(ann.predict(X_in)[0])
        # Rule-Based: dùng trạng thái thô
        act_rule = rule_based_action(raw)

        print(f"  {step:>4} | {raw[0]:>3} {raw[1]:>3} {raw[2]:>3} {raw[3]:>3} "
              f"| {action_label[act_rl]:<18} "
              f"| {action_label[act_ann]:<18} "
              f"| {action_label[act_rule]:<18}")

        # Tiến môi trường theo quyết định của Q-agent
        state_rl, _, _ = env.step(act_rl)

    print("=" * 75)
