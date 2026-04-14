"""
=============================================================
FILE: train.py
MÔ TẢ: Thuật toán Q-Learning để huấn luyện agent điều khiển
       đèn giao thông tối ưu.

THUẬT TOÁN Q-LEARNING:
  Q(s, a) ← Q(s, a) + α × [r + γ × max_a' Q(s', a') − Q(s, a)]

  Trong đó:
    s   = trạng thái hiện tại (số xe tại giao lộ)
    a   = hành động (0: đèn xanh Bắc-Nam, 1: Đông-Tây)
    r   = phần thưởng nhận được
    s'  = trạng thái tiếp theo
    α   = learning rate (tốc độ học)
    γ   = discount factor (hệ số chiết khấu)
=============================================================
"""

import random
import numpy as np
from simulation import TrafficEnv


# ================================================================
#  PHẦN 1: Q-TABLE (BẢNG GIÁ TRỊ Q)
# ================================================================

def init_q_table() -> dict:
    """
    Khởi tạo Q-table rỗng (dictionary).

    Cấu trúc: { (state_tuple, action_int): q_value_float }

    Dùng dictionary thay vì mảng vì state space rất lớn
    (5^4 = 625 trạng thái) nhưng chỉ một số trạng thái được thăm,
    nên dictionary tiết kiệm bộ nhớ hơn.

    Returns:
        dict: Q-table rỗng
    """
    return {}


def get_q_value(q_table: dict, state: tuple, action: int) -> float:
    """
    Lấy giá trị Q(s, a) từ Q-table.

    Nếu cặp (state, action) chưa được thăm → trả về 0.0
    (giá trị khởi tạo mặc định = 0).

    Args:
        q_table: Q-table hiện tại
        state  : Tuple trạng thái đã rời rạc hóa
        action : Hành động (0 hoặc 1)

    Returns:
        float: Giá trị Q(s, a)
    """
    return q_table.get((state, action), 0.0)


def get_best_action(q_table: dict, state: tuple, n_actions: int = 2) -> int:
    """
    Chọn hành động có giá trị Q cao nhất tại trạng thái s (tham lam).

    Args:
        q_table  : Q-table hiện tại
        state    : Trạng thái hiện tại
        n_actions: Số hành động có thể

    Returns:
        int: Hành động tốt nhất
    """
    q_values = [get_q_value(q_table, state, a) for a in range(n_actions)]
    return int(np.argmax(q_values))


# ================================================================
#  PHẦN 2: CHÍNH SÁCH EPSILON-GREEDY
# ================================================================

def epsilon_greedy(q_table: dict,
                   state: tuple,
                   epsilon: float,
                   n_actions: int = 2) -> int:
    """
    Chọn hành động theo chính sách Epsilon-Greedy.

    Ý tưởng:
      - Với xác suất ε : chọn hành động NGẪU NHIÊN (Exploration - Khám phá)
        → Giúp agent thử nghiệm các hành động mới, tránh bị kẹt
      - Với xác suất 1-ε: chọn hành động TỐT NHẤT (Exploitation - Khai thác)
        → Tận dụng kiến thức đã học

    Giai đoạn đầu: ε cao → khám phá nhiều
    Giai đoạn sau: ε thấp → khai thác kiến thức đã học

    Args:
        q_table  : Q-table hiện tại
        state    : Trạng thái hiện tại
        epsilon  : Xác suất khám phá (0.0 – 1.0)
        n_actions: Số hành động có thể

    Returns:
        int: Hành động được chọn (0 hoặc 1)
    """
    if random.random() < epsilon:
        # KHÁM PHÁ: chọn ngẫu nhiên
        return random.randint(0, n_actions - 1)
    else:
        # KHAI THÁC: chọn hành động tốt nhất
        return get_best_action(q_table, state, n_actions)


# ================================================================
#  PHẦN 3: VÒNG LẶP HUẤN LUYỆN Q-LEARNING
# ================================================================

def train_q_learning(env: TrafficEnv,
                     episodes: int       = 1000,
                     steps_per_episode: int = 50,
                     alpha: float        = 0.1,
                     gamma: float        = 0.9,
                     epsilon_start: float= 1.0,
                     epsilon_end: float  = 0.01,
                     epsilon_decay: float= 0.995,
                     print_every: int    = 100) -> tuple:
    """
    Huấn luyện Q-Learning agent điều khiển đèn giao thông.

    QUY TRÌNH MỖI EPISODE:
      1. Reset môi trường → lấy trạng thái đầu
      2. Lặp qua steps_per_episode bước:
         a. Chọn action theo ε-greedy
         b. Thực hiện action → nhận (next_state, reward)
         c. Cập nhật Q-table theo công thức Bellman
         d. Chuyển sang trạng thái tiếp theo
      3. Giảm epsilon (ít khám phá hơn theo thời gian)

    CÔNG THỨC CẬP NHẬT (Bellman):
      Q(s,a) ← Q(s,a) + α × [r + γ × max_a' Q(s',a') − Q(s,a)]

    Args:
        env              : Môi trường TrafficEnv
        episodes         : Tổng số episode huấn luyện
        steps_per_episode: Số bước mỗi episode
        alpha            : Tốc độ học (0 < α ≤ 1)
                           α lớn → học nhanh nhưng không ổn định
                           α nhỏ → học chậm nhưng ổn định hơn
        gamma            : Hệ số chiết khấu (0 ≤ γ ≤ 1)
                           γ gần 1 → quan tâm phần thưởng tương lai
                           γ gần 0 → chỉ quan tâm phần thưởng hiện tại
        epsilon_start    : Epsilon ban đầu (1.0 = 100% khám phá)
        epsilon_end      : Epsilon tối thiểu (0.01 = 1% khám phá)
        epsilon_decay    : Hệ số giảm epsilon mỗi episode
        print_every      : In thông tin mỗi bao nhiêu episode

    Returns:
        tuple: (q_table, episode_rewards, epsilon_history)
    """
    # Khởi tạo Q-table rỗng
    q_table = init_q_table()

    # Danh sách lưu phần thưởng & epsilon theo thời gian
    episode_rewards  = []
    epsilon_history  = []
    epsilon          = epsilon_start

    print("=" * 60)
    print("   BẮT ĐẦU HUẤN LUYỆN Q-LEARNING")
    print("=" * 60)
    print(f"   Episodes         : {episodes}")
    print(f"   Bước/episode     : {steps_per_episode}")
    print(f"   Learning rate α  : {alpha}")
    print(f"   Discount γ       : {gamma}")
    print(f"   Epsilon bắt đầu  : {epsilon_start}")
    print(f"   Epsilon kết thúc : {epsilon_end}")
    print(f"   Epsilon decay    : {epsilon_decay}")
    print("=" * 60)

    for episode in range(episodes):

        # ── Reset môi trường → lấy trạng thái đầu ────────────────
        state = env.reset()
        total_reward = 0

        for step in range(steps_per_episode):

            # ── Bước 1: Chọn hành động ε-greedy ─────────────────
            action = epsilon_greedy(q_table, state, epsilon)

            # ── Bước 2: Thực hiện hành động ──────────────────────
            next_state, reward, done = env.step(action)
            total_reward += reward

            # ── Bước 3: Cập nhật Q-table (Bellman) ───────────────
            #
            # old_q = Q(s, a)  ← giá trị Q hiện tại
            old_q = get_q_value(q_table, state, action)

            # max_next_q = max_a' Q(s', a')  ← Q tốt nhất ở s'
            max_next_q = max(
                get_q_value(q_table, next_state, a)
                for a in range(2)
            )

            # TD target = r + γ × max_next_q
            td_target = reward + gamma * max_next_q

            # TD error  = td_target − old_q
            td_error  = td_target - old_q

            # new_q = old_q + α × TD_error
            new_q = old_q + alpha * td_error

            # Lưu vào Q-table
            q_table[(state, action)] = new_q

            # ── Bước 4: Chuyển trạng thái ────────────────────────
            state = next_state

            if done:
                break

        # ── Giảm epsilon sau mỗi episode ─────────────────────────
        # Công thức: ε = max(ε_min, ε × decay)
        epsilon = max(epsilon_end, epsilon * epsilon_decay)

        # Lưu lịch sử
        episode_rewards.append(total_reward)
        epsilon_history.append(epsilon)

        # ── In tiến trình ─────────────────────────────────────────
        if (episode + 1) % print_every == 0:
            # Phần thưởng trung bình 100 episode gần nhất
            window = min(100, episode + 1)
            avg_rew = np.mean(episode_rewards[-window:])

            print(f"  Episode {episode + 1:5d}/{episodes}  |  "
                  f"Reward TB(100): {avg_rew:8.1f}  |  "
                  f"Epsilon: {epsilon:.4f}  |  "
                  f"Q-states: {len(q_table):5d}")

    # ── Tổng kết ─────────────────────────────────────────────────
    print("=" * 60)
    print("   HUẤN LUYỆN HOÀN TẤT!")
    print(f"   Tổng trạng thái đã học : {len(q_table)}")
    print(f"   Phần thưởng TB (1000ep): {np.mean(episode_rewards):.1f}")
    print(f"   Phần thưởng 100ep cuối: {np.mean(episode_rewards[-100:]):.1f}")
    print("=" * 60)

    return q_table, episode_rewards, epsilon_history
