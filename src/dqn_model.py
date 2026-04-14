"""
=============================================================
FILE: dqn_model.py
MÔ TẢ: Deep Q-Network với các cải tiến hiện đại.

KIẾN TRÚC: Dueling Double DQN
  Q(s,a) = V(s) + A(s,a) - mean(A)

CẢI TIẾN SO VỚI PHIÊN BẢN TRƯỚC:
  1. Adam optimizer     — thay SGD thuần, hội tụ nhanh hơn ~3×
  2. State 5D           — thêm pha hiện tại làm ngữ cảnh cho agent
  3. Reward tốt hơn     — thêm phạt starvation (xem simulation.py)
  4. Train lâu hơn      — 2500 episodes, 150 steps/ep
  5. Dueling DQN        — tách Value và Advantage stream
  6. Double DQN         — main net chọn, target net đánh giá
  7. N-step returns     — R = r0 + γr1 + γ²r2
  8. Huber loss         — robust hơn MSE với outlier
  9. Soft target update — Polyak averaging
  10. Gradient clipping — ngăn exploding gradient
=============================================================
"""

import random
import pickle
import numpy as np
from collections import deque


# ================================================================
#  PHẦN 1: Q-NETWORK VỚI ADAM OPTIMIZER
# ================================================================

class QNetwork:
    """
    Dueling QNetwork — tách thành nhánh Value V(s) và Advantage A(s,a).
    Q(s,a) = V(s) + A(s,a) - mean_a'(A(s,a'))

    Kiến trúc với hidden_sizes=(128,64), state_dim=5:
      Input(5) → Shared(128) → [Value: 64→1] + [Advantage: 64→2] → Q

    Optimizer: Adam (β1=0.9, β2=0.999) thay SGD thuần.
    """

    def __init__(self, state_dim: int, n_actions: int,
                 hidden_sizes: tuple = (128, 64), lr: float = 0.0005):
        # KHÔNG đặt np.random.seed ở đây — tránh phá global state
        self.lr        = lr
        self.n_actions = n_actions
        h1, h2         = hidden_sizes[0], hidden_sizes[-1]

        # ── Trọng số mạng (He initialization) ────────────────────
        self.W  = [np.random.randn(state_dim, h1) * np.sqrt(2.0 / state_dim)]
        self.b  = [np.zeros((1, h1))]

        self.Wv = [np.random.randn(h1, h2) * np.sqrt(2.0 / h1),
                   np.random.randn(h2, 1)  * np.sqrt(2.0 / h2)]
        self.bv = [np.zeros((1, h2)), np.zeros((1, 1))]

        self.Wa = [np.random.randn(h1, h2)         * np.sqrt(2.0 / h1),
                   np.random.randn(h2, n_actions)   * np.sqrt(2.0 / h2)]
        self.ba = [np.zeros((1, h2)), np.zeros((1, n_actions))]

        # ── Adam optimizer state ──────────────────────────────────
        # Lưu moment bậc 1 (m) và bậc 2 (v) cho từng tham số
        # Không copy sang target network (target dùng SGD-đơn giản hơn)
        self._adam_t  = 0         # timestep (bias correction)
        self._adam_b1 = 0.9       # decay rate moment bậc 1
        self._adam_b2 = 0.999     # decay rate moment bậc 2
        self._adam_ep = 1e-8      # epsilon tránh chia 0
        self._adam_m: dict = {}   # first moments
        self._adam_v: dict = {}   # second moments

        # ── Cache cho backward ────────────────────────────────────
        self._X = self._zs = self._hs = None
        self._zv1 = self._hv = None
        self._za1 = self._ha = None

    # ── Activation ───────────────────────────────────────────────
    @staticmethod
    def _relu(x):      return np.maximum(0.0, x)
    @staticmethod
    def _relu_grad(x): return (x > 0).astype(float)

    # ── Forward pass ─────────────────────────────────────────────
    def forward(self, X: np.ndarray) -> np.ndarray:
        self._X  = X
        zs       = X @ self.W[0] + self.b[0]
        self._zs = zs
        hs       = self._relu(zs)
        self._hs = hs

        # Value head
        zv1 = hs @ self.Wv[0] + self.bv[0]; self._zv1 = zv1
        hv  = self._relu(zv1);               self._hv  = hv
        V   = hv @ self.Wv[1] + self.bv[1]             # (batch, 1)

        # Advantage head
        za1 = hs @ self.Wa[0] + self.ba[0]; self._za1 = za1
        ha  = self._relu(za1);              self._ha  = ha
        A   = ha @ self.Wa[1] + self.ba[1]             # (batch, n_actions)

        return V + A - A.mean(axis=1, keepdims=True)

    # ── Adam update helper ────────────────────────────────────────
    def _adam_step(self, key: str, param: np.ndarray,
                   grad: np.ndarray) -> None:
        """
        Cập nhật một tham số bằng Adam.
        param được cập nhật IN-PLACE.
        """
        if key not in self._adam_m:
            self._adam_m[key] = np.zeros_like(param)
            self._adam_v[key] = np.zeros_like(param)

        m = self._adam_b1 * self._adam_m[key] + (1 - self._adam_b1) * grad
        v = self._adam_b2 * self._adam_v[key] + (1 - self._adam_b2) * grad ** 2
        self._adam_m[key] = m
        self._adam_v[key] = v

        # Bias correction
        bc1 = 1.0 - self._adam_b1 ** self._adam_t
        bc2 = 1.0 - self._adam_b2 ** self._adam_t
        m_hat = m / bc1
        v_hat = v / bc2

        param -= self.lr * m_hat / (np.sqrt(v_hat) + self._adam_ep)

    # ── Backward pass (Huber loss + Adam) ────────────────────────
    def backward(self, X: np.ndarray, Q_target: np.ndarray,
                 clip_grad: float = 1.0) -> float:
        n      = X.shape[0]
        Q_pred = self.forward(X)
        diff   = Q_pred - Q_target

        # Huber gradient: L1 khi |diff|>1, L2 khi |diff|≤1
        delta = np.where(np.abs(diff) <= 1.0, diff, np.sign(diff)) / n

        # Global gradient norm clipping
        g_norm = float(np.sqrt(np.sum(delta ** 2))) + 1e-8
        if g_norm > clip_grad:
            delta = delta * (clip_grad / g_norm)

        # ── Chain rule: Q = V + A - mean(A) ──────────────────────
        grad_A = delta - delta.mean(axis=1, keepdims=True)
        grad_V = delta.sum(axis=1, keepdims=True)

        # Advantage head gradients
        dWa2  = self._ha.T @ grad_A
        dba2  = grad_A.sum(axis=0, keepdims=True)
        d_ha  = grad_A @ self.Wa[1].T
        d_za1 = d_ha * self._relu_grad(self._za1)
        dWa1  = self._hs.T @ d_za1
        dba1  = d_za1.sum(axis=0, keepdims=True)
        g_adv = d_za1 @ self.Wa[0].T

        # Value head gradients
        dWv2  = self._hv.T @ grad_V
        dbv2  = grad_V.sum(axis=0, keepdims=True)
        d_hv  = grad_V @ self.Wv[1].T
        d_zv1 = d_hv * self._relu_grad(self._zv1)
        dWv1  = self._hs.T @ d_zv1
        dbv1  = d_zv1.sum(axis=0, keepdims=True)
        g_val = d_zv1 @ self.Wv[0].T

        # Shared layer gradients
        d_zs = (g_adv + g_val) * self._relu_grad(self._zs)
        dWs  = self._X.T @ d_zs
        dbs  = d_zs.sum(axis=0, keepdims=True)

        # ── Adam updates (thay vì SGD đơn giản) ──────────────────
        self._adam_t += 1
        self._adam_step("Ws",  self.W[0],  dWs)
        self._adam_step("bs",  self.b[0],  dbs)
        self._adam_step("Wv0", self.Wv[0], dWv1)
        self._adam_step("bv0", self.bv[0], dbv1)
        self._adam_step("Wv1", self.Wv[1], dWv2)
        self._adam_step("bv1", self.bv[1], dbv2)
        self._adam_step("Wa0", self.Wa[0], dWa1)
        self._adam_step("ba0", self.ba[0], dba1)
        self._adam_step("Wa1", self.Wa[1], dWa2)
        self._adam_step("ba1", self.ba[1], dba2)

        huber = np.where(np.abs(diff) <= 1.0,
                         0.5 * diff ** 2, np.abs(diff) - 0.5)
        return float(np.mean(huber))

    def predict(self, state: np.ndarray) -> np.ndarray:
        return self.forward(state.reshape(1, -1)).flatten()

    def copy_weights_from(self, other: "QNetwork") -> None:
        """Chỉ copy trọng số — KHÔNG copy Adam state."""
        self.W  = [W.copy() for W in other.W]
        self.b  = [b.copy() for b in other.b]
        self.Wv = [W.copy() for W in other.Wv]
        self.bv = [b.copy() for b in other.bv]
        self.Wa = [W.copy() for W in other.Wa]
        self.ba = [b.copy() for b in other.ba]


# ================================================================
#  PHẦN 2: EXPERIENCE REPLAY BUFFER
# ================================================================

class ReplayBuffer:
    """
    Bộ nhớ tái trải nghiệm.

    Lưu (s, a, r, s', done) và lấy mẫu ngẫu nhiên để phá vỡ
    tương quan thời gian trong huấn luyện.
    """

    def __init__(self, capacity: int = 50_000):
        self.buffer: deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        self.buffer.append((state.copy(), action, float(reward),
                            next_state.copy(), bool(done)))

    def sample(self, batch_size: int) -> tuple:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states,      dtype=float),
            np.array(actions,     dtype=int),
            np.array(rewards,     dtype=float),
            np.array(next_states, dtype=float),
            np.array(dones,       dtype=bool),
        )

    def __len__(self) -> int:
        return len(self.buffer)


# ================================================================
#  PHẦN 3: DQN AGENT
# ================================================================

class DQNAgent:
    """
    Dueling Double DQN Agent.

    State: 5D = [n/max, s/max, e/max, w/max, current_phase]
      Thêm current_phase (0=NS, 1=EW) giúp agent biết ngữ cảnh
      hiện tại và quyết định có nên đổi pha hay không.
    """

    def __init__(self,
                 state_dim:          int   = 5,
                 n_actions:          int   = 2,
                 hidden_sizes:       tuple = (128, 64),
                 lr:                 float = 0.0005,
                 gamma:              float = 0.97,
                 epsilon_start:      float = 1.0,
                 epsilon_end:        float = 0.01,
                 epsilon_decay:      float = 0.998,
                 buffer_capacity:    int   = 50_000,
                 batch_size:         int   = 128,
                 target_update_freq: int   = 200,
                 tau:                float = 0.005,
                 use_soft_update:    bool  = True):

        self.n_actions          = n_actions
        self.gamma              = gamma
        self.batch_size         = batch_size
        self.target_update_freq = target_update_freq
        self.tau                = tau
        self.use_soft_update    = use_soft_update

        self.epsilon       = epsilon_start
        self.epsilon_end   = epsilon_end
        self.epsilon_decay = epsilon_decay

        self.q_net   = QNetwork(state_dim, n_actions, hidden_sizes, lr)
        self.tgt_net = QNetwork(state_dim, n_actions, hidden_sizes, lr)
        self.tgt_net.copy_weights_from(self.q_net)

        self.replay = ReplayBuffer(buffer_capacity)

        self._steps_done = 0
        self.loss_history: list = []

    # ── Chọn hành động (ε-greedy) ─────────────────────────────────
    def select_action(self, state: np.ndarray) -> int:
        if random.random() < self.epsilon:
            return random.randint(0, self.n_actions - 1)
        return int(np.argmax(self.q_net.predict(state)))

    def store(self, state, action, reward, next_state, done) -> None:
        self.replay.push(state, action, reward, next_state, done)

    # ── Bước cập nhật Q-network ───────────────────────────────────
    def train_step(self) -> float | None:
        if len(self.replay) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = \
            self.replay.sample(self.batch_size)

        # Q hiện tại
        Q_curr   = self.q_net.forward(states)
        Q_target = Q_curr.copy()

        # Double DQN: main chọn action, target đánh giá giá trị
        best_next = np.argmax(self.q_net.forward(next_states), axis=1)
        Q_next    = self.tgt_net.forward(next_states)
        max_Q_next = Q_next[np.arange(self.batch_size), best_next]

        # Bellman target
        for i in range(self.batch_size):
            t = rewards[i]
            if not dones[i]:
                t += self.gamma * max_Q_next[i]
            Q_target[i, actions[i]] = t

        loss = self.q_net.backward(states, Q_target)
        self.loss_history.append(loss)

        # Target network update
        self._steps_done += 1
        if self.use_soft_update:
            self._soft_update()
        elif self._steps_done % self.target_update_freq == 0:
            self.tgt_net.copy_weights_from(self.q_net)

        return loss

    def _soft_update(self) -> None:
        """Polyak averaging: θ_tgt ← τ·θ_main + (1-τ)·θ_tgt"""
        tau = self.tau
        for attr in ("W", "b", "Wv", "bv", "Wa", "ba"):
            src = getattr(self.q_net,  attr)
            tgt = getattr(self.tgt_net, attr)
            for i in range(len(src)):
                tgt[i] = tau * src[i] + (1 - tau) * tgt[i]

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_end,
                           self.epsilon * self.epsilon_decay)


# ================================================================
#  PHẦN 4: VÒNG LẶP HUẤN LUYỆN
# ================================================================

def train_dqn(env,
              agent:             DQNAgent,
              episodes:          int   = 2500,
              steps_per_episode: int   = 150,
              warmup_steps:      int   = 3000,
              print_every:       int   = 100,
              n_step:            int   = 3) -> list:
    """
    Huấn luyện Dueling Double DQN với:
      - Adam optimizer (trong QNetwork.backward)
      - N-step returns (n=3)
      - Soft target update (Polyak)
      - LR decay mỗi 200 episode
      - State 5D: [n, s, e, w, current_phase]
      - Reward clipping (xem simulation.py)

    State 5D:
      Thêm pha hiện tại vào state giúp agent biết cần đổi hay giữ:
        state = [north/max, south/max, east/max, west/max, phase]
      phase: 0.0 = NS đang xanh, 1.0 = EW đang xanh
    """
    from collections import deque as _dq

    episode_rewards: list = []
    gamma_n = agent.gamma ** n_step

    def _build_state(raw_state: np.ndarray, phase: float) -> np.ndarray:
        """Ghép queue counts + current_phase thành state 5D."""
        return np.append(raw_state.astype(float) / env.max_cars, phase)

    print("=" * 62)
    print("   HUAN LUYEN DUELING DOUBLE DQN  (Adam + 5D State)")
    print("=" * 62)
    print(f"   Episodes    : {episodes}")
    print(f"   Steps/ep    : {steps_per_episode}")
    print(f"   N-step      : {n_step}")
    print(f"   State       : {agent.q_net.W[0].shape[0]}D "
          f"(queue×4 + current_phase)")
    print(f"   Arch        : Shared({agent.q_net.W[0].shape[1]}) → "
          f"V({agent.q_net.Wv[0].shape[1]}→1) + "
          f"A({agent.q_net.Wa[0].shape[1]}→{agent.n_actions})")
    print(f"   Optimizer   : Adam (lr={agent.q_net.lr})")
    print(f"   Buffer      : {agent.replay.buffer.maxlen:,}")
    print(f"   Batch       : {agent.batch_size}")
    print("=" * 62)

    # ── Warmup: thu thập dữ liệu ngẫu nhiên ──────────────────────
    print(f"  [Warmup] {warmup_steps} buoc ngau nhien...")
    step_count = 0
    while step_count < warmup_steps:
        env.reset()
        phase = 0.0   # pha khởi đầu: NS green
        state = _build_state(env.get_state_raw(), phase)

        for _ in range(steps_per_episode):
            action             = random.randint(0, agent.n_actions - 1)
            _, reward, done    = env.step(action)
            reward             = float(np.clip(reward, -20.0, 15.0))
            next_phase         = float(action)
            next_state         = _build_state(env.get_state_raw(), next_phase)

            agent.store(state, action, reward, next_state, done)
            state      = next_state
            phase      = next_phase
            step_count += 1
            if done: break

    print(f"  [Warmup] Hoan tat — buffer: {len(agent.replay):,} transitions")

    # ── Training loop ─────────────────────────────────────────────
    for episode in range(episodes):
        env.reset()
        phase        = 0.0
        state        = _build_state(env.get_state_raw(), phase)
        total_reward = 0.0
        n_buf        = _dq(maxlen=n_step)

        for _ in range(steps_per_episode):
            action = agent.select_action(state)
            _, reward, done = env.step(action)
            reward = float(np.clip(reward, -20.0, 15.0))

            next_phase = float(action)
            next_state = _build_state(env.get_state_raw(), next_phase)

            n_buf.append((state, action, reward, next_state, done))

            if len(n_buf) == n_step:
                # N-step return: R = r0 + γ·r1 + γ²·r2
                R_n    = sum(agent.gamma ** i * n_buf[i][2]
                             for i in range(n_step))
                s0     = n_buf[0][0]
                a0     = n_buf[0][1]
                sn     = n_buf[-1][3]
                done_n = any(x[4] for x in n_buf)
                agent.store(s0, a0, R_n, sn, done_n)

            agent.train_step()
            total_reward += reward
            state = next_state
            phase = next_phase
            if done:
                break

        agent.decay_epsilon()
        episode_rewards.append(total_reward)

        # LR decay mỗi 200 episode (×0.92, sàn 8e-5)
        if (episode + 1) % 200 == 0:
            new_lr = max(agent.q_net.lr * 0.92, 8e-5)
            agent.q_net.lr = new_lr
            print(f"  [LR decay] → {new_lr:.6f}")

        if (episode + 1) % print_every == 0:
            w       = min(100, episode + 1)
            avg_r   = np.mean(episode_rewards[-w:])
            avg_l   = np.mean(agent.loss_history[-200:]) \
                      if agent.loss_history else 0.0
            print(f"  Ep {episode+1:5d}/{episodes} | "
                  f"Reward(100): {avg_r:8.1f} | "
                  f"Loss: {avg_l:.5f} | "
                  f"Eps: {agent.epsilon:.4f} | "
                  f"LR: {agent.q_net.lr:.6f}")

    print("=" * 62)
    print("  HUAN LUYEN HOAN TAT!")
    print(f"  Reward TB (100ep cuoi): "
          f"{np.mean(episode_rewards[-100:]):.1f}")
    print("=" * 62)
    return episode_rewards


# ================================================================
#  PHẦN 5: LƯU / TẢI
# ================================================================

def save_dqn(agent: DQNAgent, path: str = "models/dqn_agent.pkl") -> None:
    with open(path, "wb") as f:
        pickle.dump(agent, f)
    print(f"  Da luu DQN Agent → '{path}'")


def load_dqn(path: str = "models/dqn_agent.pkl") -> DQNAgent:
    with open(path, "rb") as f:
        agent = pickle.load(f)
    print(f"  Da tai DQN Agent ← '{path}'")
    return agent
