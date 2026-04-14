"""
=============================================================
FILE: lstm_predictor.py
MÔ TẢ: LSTM (Long Short-Term Memory) — mạng nơ-ron hồi tiếp
       dùng để dự đoán lưu lượng giao thông trong tương lai.

CÁCH HOẠT ĐỘNG:
  Cho chuỗi trạng thái quá khứ: s_{t-k}, ..., s_{t-1}, s_t
  → LSTM dự đoán: ŝ_{t+1}  (lưu lượng bước tiếp theo)

TÍCH HỢP VỚI DQN:
  state_aug = [current_state(4D), lstm_prediction(4D)] = 8D
  → DQN+LSTM sử dụng state 8D để ra quyết định tốt hơn
    (biết trước xe sẽ đến từ hướng nào)

KIẾN TRÚC LSTM (1 lớp):
  - Input: 4D (north, south, east, west) / bước
  - Hidden: 32 neurons
  - Output: 4D (dự đoán bước tiếp theo)

CÔNG THỨC CÁC CỔNG (GATES):
  f_t = σ(W·[h_{t-1}, x_t] + b_f)  ← Forget gate (quên gì?)
  i_t = σ(W·[h_{t-1}, x_t] + b_i)  ← Input gate  (học gì mới?)
  g_t = tanh(W·[h_{t-1}, x_t] + b_g)  ← Cell gate (nội dung mới)
  o_t = σ(W·[h_{t-1}, x_t] + b_o)  ← Output gate (xuất gì?)
  c_t = f_t⊙c_{t-1} + i_t⊙g_t       ← Cell state update
  h_t = o_t⊙tanh(c_t)               ← Hidden state

BPTT (Backpropagation Through Time):
  Gradient lan truyền ngược qua toàn bộ chuỗi.
  Gradient clipping (norm ≤ 5) để tránh exploding gradient.
=============================================================
"""

import random
import pickle
import numpy as np


CLIP_NORM = 5.0    # Ngưỡng gradient clipping


# ================================================================
#  PHẦN 1: LSTM CELL THUẦN NUMPY
# ================================================================

class TrafficLSTM:
    """
    LSTM 1 lớp để dự đoán lưu lượng giao thông.
    Cài đặt hoàn toàn bằng numpy, kể cả BPTT.
    """

    def __init__(self,
                 input_size:  int   = 4,
                 hidden_size: int   = 32,
                 output_size: int   = 4,
                 lr:          float = 0.001):
        """
        Args:
            input_size : Số chiều đầu vào (= số hướng = 4)
            hidden_size: Số neuron hidden state
            output_size: Số chiều đầu ra (= dự đoán bước tiếp = 4)
            lr         : Tốc độ học
        """
        np.random.seed(42)

        self.input_size  = input_size
        self.hidden_size = hidden_size
        self.output_size = output_size
        self.lr          = lr

        H, I = hidden_size, input_size

        # ── Trọng số LSTM (gom 4 cổng vào 1 ma trận để tính nhanh) ──
        # W: shape (H+I, 4H) — ghép theo thứ tự [forget, input, cell, output]
        self.W = np.random.randn(H + I, 4 * H) * 0.01
        self.b = np.zeros((1, 4 * H))

        # ── Lớp output tuyến tính: h_t → ŷ_{t+1} ────────────────────
        self.W_y = np.random.randn(H, output_size) * 0.01
        self.b_y = np.zeros((1, output_size))

        # Lịch sử loss
        self.loss_history:     list = []
        self.val_loss_history: list = []

    # ── Hàm kích hoạt ─────────────────────────────────────────────
    @staticmethod
    def _sig(x):  return 1.0 / (1.0 + np.exp(-np.clip(x, -500, 500)))

    @staticmethod
    def _sig_grad(s): return s * (1.0 - s)

    @staticmethod
    def _tanh_grad(t): return 1.0 - t ** 2

    # ── Forward pass qua 1 chuỗi ──────────────────────────────────

    def _forward(self, X_seq: np.ndarray) -> np.ndarray:
        """
        Lan truyền xuôi qua toàn bộ chuỗi và lưu cache cho BPTT.

        Args:
            X_seq: shape (batch, seq_len, input_size)

        Returns:
            Y_pred: shape (batch, seq_len, output_size)
                    Y_pred[:, t, :] = dự đoán cho bước t+1
        """
        batch, seq_len, _ = X_seq.shape
        H = self.hidden_size

        # Trạng thái ban đầu
        h = np.zeros((batch, H))
        c = np.zeros((batch, H))

        # Cache: lưu toàn bộ intermediate values để dùng trong BPTT
        self._hs  = [h.copy()]   # h_0, h_1, ..., h_T
        self._cs  = [c.copy()]   # c_0, c_1, ..., c_T
        self._fs  = []           # forget gate tại mỗi bước
        self._is  = []           # input gate
        self._gs  = []           # cell gate
        self._os  = []           # output gate
        self._cbs = []           # combined [h, x] tại mỗi bước

        outputs = []

        for t in range(seq_len):
            x_t = X_seq[:, t, :]                   # (batch, input_size)
            cb  = np.concatenate([h, x_t], axis=1)  # (batch, H+I)

            # Tính tất cả gates cùng lúc: (batch, 4H)
            gates = cb @ self.W + self.b

            f = self._sig(gates[:, 0*H : 1*H])     # Forget gate
            i = self._sig(gates[:, 1*H : 2*H])     # Input gate
            g = np.tanh (gates[:, 2*H : 3*H])      # Cell gate
            o = self._sig(gates[:, 3*H : 4*H])     # Output gate

            # Cập nhật cell state và hidden state
            c = f * c + i * g
            h = o * np.tanh(c)

            # Lưu cache
            self._fs.append(f);   self._is.append(i)
            self._gs.append(g);   self._os.append(o)
            self._cbs.append(cb)
            self._hs.append(h.copy())
            self._cs.append(c.copy())

            # Output tại bước t: dự đoán bước t+1
            y_t = h @ self.W_y + self.b_y   # (batch, output_size)
            outputs.append(y_t)

        return np.stack(outputs, axis=1)   # (batch, seq_len, output_size)

    # ── BPTT ──────────────────────────────────────────────────────

    def _backward(self, X_seq: np.ndarray,
                  Y_pred: np.ndarray,
                  Y_true: np.ndarray) -> float:
        """
        Backpropagation Through Time (BPTT).

        Chỉ tính gradient từ dự đoán CUỐI chuỗi (predict step T+1).
        → Gradient lan truyền ngược qua toàn bộ T timesteps.

        Args:
            X_seq : (batch, seq_len, input_size)
            Y_pred: (batch, seq_len, output_size) — output từ forward
            Y_true: (batch, output_size)           — nhãn thực (bước cuối)

        Returns:
            float: MSE loss
        """
        batch, seq_len, _ = X_seq.shape
        H = self.hidden_size

        # Khởi tạo gradient tích lũy
        dW   = np.zeros_like(self.W)
        db   = np.zeros_like(self.b)
        dW_y = np.zeros_like(self.W_y)
        db_y = np.zeros_like(self.b_y)

        # ── Gradient từ lớp output (chỉ bước cuối) ───────────────
        # Loss = MSE(ŷ_T, y_true) → dL/dŷ = 2*(ŷ-y)/batch
        dL_last = 2.0 * (Y_pred[:, -1, :] - Y_true) / batch  # (batch, output)

        # Gradient w.r.t output layer weights
        dW_y = self._hs[-1].T @ dL_last   # h_T.T @ dL → (H, output)
        db_y = np.sum(dL_last, axis=0, keepdims=True)

        # Gradient w.r.t h_T (từ output layer)
        dh = dL_last @ self.W_y.T   # (batch, H)
        dc = np.zeros((batch, H))

        # ── BPTT qua từng timestep ────────────────────────────────
        for t in reversed(range(seq_len)):
            f = self._fs[t];  i = self._is[t]
            g = self._gs[t];  o = self._os[t]

            c_curr = self._cs[t + 1]   # cell state SAU bước t
            c_prev = self._cs[t]       # cell state TRƯỚC bước t

            # ── Gradient qua h_t = o_t * tanh(c_t) ───────────────
            tanh_c   = np.tanh(c_curr)
            do = dh * tanh_c                              # dL/do
            dc += dh * o * self._tanh_grad(tanh_c)       # dL/dc_t (tích lũy)

            # ── Gradient qua c_t = f_t*c_{t-1} + i_t*g_t ─────────
            df     = dc * c_prev                          # dL/df
            dc_prev = dc * f                              # dL/dc_{t-1} → bước sau
            di     = dc * g                               # dL/di
            dg     = dc * i                               # dL/dg

            # ── Gradient qua activation functions ─────────────────
            dz_f = df * self._sig_grad(f)     # (batch, H)
            dz_i = di * self._sig_grad(i)
            dz_g = dg * self._tanh_grad(g)
            dz_o = do * self._sig_grad(o)

            # Ghép 4 gradients: (batch, 4H)
            dz = np.concatenate([dz_f, dz_i, dz_g, dz_o], axis=1)

            # ── Gradient w.r.t trọng số W ─────────────────────────
            cb = self._cbs[t]       # combined [h_{t-1}, x_t]: (batch, H+I)
            dW += cb.T @ dz         # (H+I, 4H)
            db += np.sum(dz, axis=0, keepdims=True)

            # ── Gradient về h_{t-1} (truyền vào bước tiếp) ────────
            d_cb = dz @ self.W.T    # (batch, H+I)
            dh   = d_cb[:, :H]      # gradient đến h_{t-1}
            dc   = dc_prev          # gradient đến c_{t-1}

        # ── Gradient Clipping (tránh exploding gradient) ──────────
        # Nếu norm tổng gradient > CLIP_NORM → rescale
        total_norm = np.sqrt(
            np.sum(dW**2) + np.sum(db**2) +
            np.sum(dW_y**2) + np.sum(db_y**2)
        )
        if total_norm > CLIP_NORM:
            scale = CLIP_NORM / (total_norm + 1e-8)
            dW   *= scale;  db   *= scale
            dW_y *= scale;  db_y *= scale

        # ── Cập nhật trọng số (Gradient Descent) ──────────────────
        self.W   -= self.lr * dW
        self.b   -= self.lr * db
        self.W_y -= self.lr * dW_y
        self.b_y -= self.lr * db_y

        # Trả về loss MSE
        return float(np.mean((Y_pred[:, -1, :] - Y_true) ** 2))

    # ── Huấn luyện ────────────────────────────────────────────────

    def train(self,
              X_train:    np.ndarray,
              Y_train:    np.ndarray,
              X_val:      np.ndarray,
              Y_val:      np.ndarray,
              epochs:     int   = 80,
              batch_size: int   = 64,
              print_every:int   = 20) -> None:
        """
        Huấn luyện LSTM với mini-batch gradient descent.

        Args:
            X_train   : (n_train, seq_len, input_size)
            Y_train   : (n_train, output_size) — bước kế tiếp (nhãn)
            X_val     : (n_val, seq_len, input_size)
            Y_val     : (n_val, output_size)
            epochs    : Số vòng lặp
            batch_size: Kích thước mini-batch
            print_every: In mỗi bao nhiêu epoch
        """
        n = X_train.shape[0]

        print("  " + "-" * 52)
        print(f"  {'Epoch':>6} | {'Train MSE':>10} | {'Val MSE':>10}")
        print("  " + "-" * 52)

        for epoch in range(1, epochs + 1):
            # Shuffle
            idx = np.random.permutation(n)
            X_s, Y_s = X_train[idx], Y_train[idx]

            batch_losses = []

            for start in range(0, n, batch_size):
                X_b = X_s[start: start + batch_size]
                Y_b = Y_s[start: start + batch_size]

                Y_pred = self._forward(X_b)
                loss   = self._backward(X_b, Y_pred, Y_b)
                batch_losses.append(loss)

            train_mse = float(np.mean(batch_losses))
            self.loss_history.append(train_mse)

            # Validation
            val_pred = self._forward(X_val)
            val_mse  = float(np.mean((val_pred[:, -1, :] - Y_val) ** 2))
            self.val_loss_history.append(val_mse)

            if epoch % print_every == 0 or epoch == 1:
                print(f"  {epoch:>6} | {train_mse:>10.5f} | {val_mse:>10.5f}")

        print("  " + "-" * 52)

    # ── Dự đoán ───────────────────────────────────────────────────

    def predict_next(self, state_history: np.ndarray) -> np.ndarray:
        """
        Dự đoán trạng thái giao thông bước tiếp theo.

        Args:
            state_history: (seq_len, input_size) — chuỗi quá khứ

        Returns:
            np.ndarray: Dự đoán bước tiếp, shape (input_size,)
        """
        X = state_history.reshape(1, -1, self.input_size)  # (1, seq_len, 4)
        Y_pred = self._forward(X)
        return Y_pred[0, -1, :]   # Lấy prediction của bước cuối


# ================================================================
#  PHẦN 2: TẠO DỮ LIỆU CHUỖI THỜI GIAN TỪ MÔ PHỎNG
# ================================================================

def generate_sequences(env,
                       n_sequences:  int = 2000,
                       seq_len:      int = 8,
                       max_cars:     int = 20) -> tuple:
    """
    Tạo dữ liệu chuỗi thời gian từ môi trường mô phỏng.

    Với mỗi chuỗi:
      - X: seq_len bước liên tiếp (chuỗi đầu vào) — chuẩn hóa [0,1]
      - Y: bước tiếp theo (nhãn cần dự đoán)         — chuẩn hóa [0,1]

    Args:
        env         : Môi trường TrafficEnv
        n_sequences : Số chuỗi cần tạo
        seq_len     : Độ dài mỗi chuỗi
        max_cars    : Giá trị tối đa (để chuẩn hóa)

    Returns:
        tuple: (X, Y) với shape (n_sequences, seq_len, 4) và (n_sequences, 4)
    """
    print(f"  Dang tao {n_sequences} chuoi thoi gian (do dai={seq_len})...")

    X_list, Y_list = [], []

    while len(X_list) < n_sequences:
        env.reset()
        # Buffer lưu seq_len+1 bước (cần thêm 1 để làm nhãn)
        history = []

        for _ in range(seq_len + 1):
            raw = env.get_state_raw().astype(float) / max_cars
            history.append(raw)
            env.step(random.randint(0, 1))   # random policy

        # X = seq_len bước đầu, Y = bước cuối
        X_list.append(np.array(history[:seq_len]))   # (seq_len, 4)
        Y_list.append(history[seq_len])               # (4,)

    X = np.array(X_list[:n_sequences])   # (n_seq, seq_len, 4)
    Y = np.array(Y_list[:n_sequences])   # (n_seq, 4)

    print(f"  Tao xong: X={X.shape}, Y={Y.shape}")
    return X, Y


def split_sequences(X: np.ndarray, Y: np.ndarray,
                    val_ratio: float = 0.2) -> tuple:
    """Chia train/validation."""
    n      = X.shape[0]
    idx    = np.random.permutation(n)
    split  = int(n * (1 - val_ratio))
    return (X[idx[:split]], X[idx[split:]],
            Y[idx[:split]], Y[idx[split:]])


# ================================================================
#  PHẦN 3: LƯU / TẢI LSTM
# ================================================================

def save_lstm(model: TrafficLSTM, path: str = "models/lstm_model.pkl") -> None:
    """Lưu LSTM ra file pickle."""
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  Da luu LSTM -> '{path}'")


def load_lstm(path: str = "models/lstm_model.pkl") -> TrafficLSTM:
    """Tải LSTM từ file."""
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"  Da tai LSTM <- '{path}'")
    return model
