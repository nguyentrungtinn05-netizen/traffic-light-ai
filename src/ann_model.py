"""
=============================================================
FILE: ann_model.py
MÔ TẢ: Mạng nơ-ron nhân tạo (ANN) huấn luyện bằng numpy thuần.
       Học cách điều khiển đèn giao thông qua kỹ thuật
       "Behavioral Cloning" (bắt chước hành vi Q-agent).

KIẾN TRÚC:
    Input(4) ──ReLU──> Hidden(16) ──ReLU──> Hidden(8) ──Sigmoid──> Output(1)

    - Input  : [north, south, east, west] (chuẩn hóa về [0,1])
    - Output : xác suất chọn action=1 (Đông-Tây)
               >= 0.5 → action 1 | < 0.5 → action 0

QUY TRÌNH HUẤN LUYỆN:
    1. Chạy Q-agent đã học để tạo dữ liệu (state, action)
    2. Dùng dữ liệu đó huấn luyện ANN theo kiểu supervised learning
    3. ANN học cách bắt chước chính sách tối ưu của Q-agent

CÔNG THỨC TOÁN HỌC:
    Forward:
        z1 = X  @ W1 + b1  ;  a1 = ReLU(z1)
        z2 = a1 @ W2 + b2  ;  a2 = ReLU(z2)
        z3 = a2 @ W3 + b3  ;  ŷ  = σ(z3)

    Loss (Binary Cross-Entropy):
        L = -1/n Σ [ y·log(ŷ) + (1-y)·log(1-ŷ) ]

    Cập nhật trọng số (SGD):
        W ← W - α × ∂L/∂W
=============================================================
"""

import numpy as np
import pickle

# Seed cố định → kết quả tái hiện được
SEED = 42


# ================================================================
#  PHẦN 1: LỚP ANN THUẦN NUMPY
# ================================================================

class TrafficANN:
    """
    Mạng nơ-ron nhân tạo 3 lớp để phân loại hành động đèn giao thông.
    Được cài đặt hoàn toàn bằng numpy (không dùng TensorFlow/PyTorch).
    """

    def __init__(self,
                 input_size:    int   = 4,
                 hidden1:       int   = 16,
                 hidden2:       int   = 8,
                 learning_rate: float = 0.01):
        """
        Khởi tạo ANN với các siêu tham số và trọng số ban đầu.

        Args:
            input_size   : Số đặc trưng đầu vào (= 4 hướng)
            hidden1      : Số neuron lớp ẩn 1
            hidden2      : Số neuron lớp ẩn 2
            learning_rate: Tốc độ học (α)
        """
        np.random.seed(SEED)

        self.lr         = learning_rate
        self.input_size = input_size
        self.loss_history      = []   # loss train mỗi epoch
        self.val_loss_history  = []   # loss validation mỗi epoch

        # ── Khởi tạo trọng số (He Initialization) ────────────────
        # He init: std = sqrt(2 / n_neurons_vào)
        # Lý do: phù hợp với hàm kích hoạt ReLU, giúp lan truyền
        #        gradient ổn định, tránh vanishing/exploding gradient
        self.W1 = np.random.randn(input_size, hidden1) * np.sqrt(2 / input_size)
        self.b1 = np.zeros((1, hidden1))

        self.W2 = np.random.randn(hidden1, hidden2) * np.sqrt(2 / hidden1)
        self.b2 = np.zeros((1, hidden2))

        self.W3 = np.random.randn(hidden2, 1) * np.sqrt(2 / hidden2)
        self.b3 = np.zeros((1, 1))

    # ── Hàm kích hoạt ─────────────────────────────────────────────

    @staticmethod
    def relu(z: np.ndarray) -> np.ndarray:
        """
        ReLU(z) = max(0, z)
        Dùng cho lớp ẩn: chỉ truyền giá trị dương, loại bỏ âm.
        """
        return np.maximum(0.0, z)

    @staticmethod
    def relu_grad(z: np.ndarray) -> np.ndarray:
        """
        Đạo hàm của ReLU: 1 nếu z > 0, ngược lại 0.
        Dùng trong backward pass.
        """
        return (z > 0).astype(float)

    @staticmethod
    def sigmoid(z: np.ndarray) -> np.ndarray:
        """
        σ(z) = 1 / (1 + e^{-z})
        Dùng cho lớp output: ép giá trị về [0, 1] (xác suất).
        Clipping tránh overflow khi z rất lớn/nhỏ.
        """
        z_clipped = np.clip(z, -500, 500)
        return 1.0 / (1.0 + np.exp(-z_clipped))

    # ── Forward Pass ──────────────────────────────────────────────

    def forward(self, X: np.ndarray) -> np.ndarray:
        """
        Lan truyền xuôi: tính dự đoán ŷ từ đầu vào X.

        Lưu các giá trị trung gian (z, a) để dùng trong backward.

        Args:
            X: Ma trận đầu vào, shape (n_samples, 4)

        Returns:
            np.ndarray: Xác suất dự đoán, shape (n_samples, 1)
        """
        # Lớp 1: tuyến tính + ReLU
        self.z1 = X  @ self.W1 + self.b1   # (n, 16)
        self.a1 = self.relu(self.z1)        # (n, 16)

        # Lớp 2: tuyến tính + ReLU
        self.z2 = self.a1 @ self.W2 + self.b2   # (n, 8)
        self.a2 = self.relu(self.z2)             # (n, 8)

        # Lớp output: tuyến tính + Sigmoid
        self.z3     = self.a2 @ self.W3 + self.b3   # (n, 1)
        self.y_hat  = self.sigmoid(self.z3)          # (n, 1)

        return self.y_hat

    # ── Loss Function ─────────────────────────────────────────────

    @staticmethod
    def bce_loss(y_hat: np.ndarray, y: np.ndarray) -> float:
        """
        Binary Cross-Entropy Loss:
            L = -1/n × Σ [ y·log(ŷ) + (1-y)·log(1-ŷ) ]

        Đây là hàm mất mát tiêu chuẩn cho bài toán phân loại nhị phân.
        Giá trị nhỏ = dự đoán chính xác.

        Args:
            y_hat: Xác suất dự đoán (n, 1)
            y    : Nhãn thực tế (n, 1), giá trị 0 hoặc 1

        Returns:
            float: Giá trị loss
        """
        eps = 1e-8   # Tránh log(0) → -∞
        return -float(np.mean(
            y * np.log(y_hat + eps) + (1.0 - y) * np.log(1.0 - y_hat + eps)
        ))

    # ── Backward Pass ─────────────────────────────────────────────

    def backward(self, X: np.ndarray, y: np.ndarray) -> None:
        """
        Lan truyền ngược (Backpropagation):
        Tính gradient của loss theo từng trọng số, rồi cập nhật.

        Quy tắc chuỗi (Chain Rule):
            ∂L/∂W = ∂L/∂ŷ × ∂ŷ/∂z × ∂z/∂W

        Args:
            X: Đầu vào batch, shape (batch, 4)
            y: Nhãn thực tế, shape (batch, 1)
        """
        n = X.shape[0]   # kích thước batch

        # Gradient tại output layer
        # Đạo hàm BCE × Sigmoid rút gọn thành: (ŷ - y) / n
        dL_dz3 = (self.y_hat - y) / n          # (n, 1)

        # Gradient trọng số lớp 3
        dW3 = self.a2.T @ dL_dz3               # (8, 1)
        db3 = np.sum(dL_dz3, axis=0, keepdims=True)

        # Lan truyền gradient về lớp 2
        dL_da2 = dL_dz3 @ self.W3.T            # (n, 8)
        dL_dz2 = dL_da2 * self.relu_grad(self.z2)

        dW2 = self.a1.T @ dL_dz2              # (16, 8)
        db2 = np.sum(dL_dz2, axis=0, keepdims=True)

        # Lan truyền gradient về lớp 1
        dL_da1 = dL_dz2 @ self.W2.T            # (n, 16)
        dL_dz1 = dL_da1 * self.relu_grad(self.z1)

        dW1 = X.T @ dL_dz1                    # (4, 16)
        db1 = np.sum(dL_dz1, axis=0, keepdims=True)

        # Cập nhật trọng số: W ← W - α × ∂L/∂W
        self.W3 -= self.lr * dW3
        self.b3 -= self.lr * db3
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    # ── Vòng lặp huấn luyện ───────────────────────────────────────

    def train(self,
              X_train:    np.ndarray,
              y_train:    np.ndarray,
              X_val:      np.ndarray,
              y_val:      np.ndarray,
              epochs:     int   = 150,
              batch_size: int   = 32,
              print_every:int   = 30) -> None:
        """
        Huấn luyện ANN bằng Mini-Batch Stochastic Gradient Descent.

        Mỗi epoch:
          1. Shuffle dữ liệu
          2. Chia thành các mini-batch
          3. Với mỗi batch: forward → tính loss → backward → cập nhật W
          4. Tính train loss và validation loss để theo dõi

        Args:
            X_train  : Tập huấn luyện, shape (n_train, 4)
            y_train  : Nhãn train, shape (n_train, 1)
            X_val    : Tập kiểm định, shape (n_val, 4)
            y_val    : Nhãn validation, shape (n_val, 1)
            epochs   : Số vòng lặp qua toàn bộ dữ liệu
            batch_size: Kích thước mini-batch
            print_every: In thông tin mỗi bao nhiêu epoch
        """
        n = X_train.shape[0]

        print("  " + "-" * 52)
        print(f"  {'Epoch':>6} | {'Train Loss':>10} | {'Val Loss':>10} | {'Val Acc':>8}")
        print("  " + "-" * 52)

        for epoch in range(1, epochs + 1):
            # Shuffle dữ liệu để tránh bias theo thứ tự
            idx = np.random.permutation(n)
            X_shuf = X_train[idx]
            y_shuf = y_train[idx]

            batch_losses = []

            # Mini-batch loop
            for start in range(0, n, batch_size):
                X_b = X_shuf[start: start + batch_size]
                y_b = y_shuf[start: start + batch_size]

                # Forward → Loss → Backward
                self.forward(X_b)
                loss = self.bce_loss(self.y_hat, y_b)
                self.backward(X_b, y_b)
                batch_losses.append(loss)

            # Tính loss train và validation
            train_loss = float(np.mean(batch_losses))
            self.loss_history.append(train_loss)

            val_pred  = self.forward(X_val)
            val_loss  = self.bce_loss(val_pred, y_val)
            val_acc   = float(np.mean((val_pred >= 0.5) == y_val))
            self.val_loss_history.append(val_loss)

            if epoch % print_every == 0 or epoch == 1:
                print(f"  {epoch:>6} | {train_loss:>10.4f} | {val_loss:>10.4f} | {val_acc*100:>7.1f}%")

        print("  " + "-" * 52)

    # ── Dự đoán ───────────────────────────────────────────────────

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Dự đoán hành động: trả về 0 hoặc 1.
        Ngưỡng quyết định: ŷ >= 0.5 → action 1, ngược lại → action 0.

        Args:
            X: Đầu vào, shape (n, 4)

        Returns:
            np.ndarray: Mảng nhãn dự đoán (int, 0 hoặc 1)
        """
        proba = self.forward(X)
        return (proba >= 0.5).astype(int).flatten()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """
        Trả về xác suất dự đoán (trước khi áp ngưỡng).

        Args:
            X: Đầu vào, shape (n, 4)

        Returns:
            np.ndarray: Xác suất (float, trong [0,1])
        """
        return self.forward(X).flatten()


# ================================================================
#  PHẦN 2: TẠO DỮ LIỆU HUẤN LUYỆN TỪ Q-AGENT (Behavioral Cloning)
# ================================================================

def collect_rl_experience(env,
                          q_table: dict,
                          n_samples: int = 5000,
                          steps_per_ep: int = 50) -> tuple:
    """
    Thu thập dữ liệu huấn luyện bằng cách chạy Q-agent đã học.

    Kỹ thuật này gọi là "Behavioral Cloning" (Bắt chước hành vi):
      - Q-agent (thầy) chạy trong môi trường
      - Ghi lại (trạng thái thô, hành động được chọn)
      - ANN (học sinh) học để bắt chước chính sách của Q-agent

    Args:
        env         : Môi trường TrafficEnv
        q_table     : Q-table đã huấn luyện
        n_samples   : Số mẫu cần thu thập
        steps_per_ep: Số bước mỗi episode

    Returns:
        tuple: (X, y)  với shape (n_samples, 4) và (n_samples, 1)
    """
    from train import epsilon_greedy

    X_list: list = []
    y_list: list = []

    print(f"  Thu thập {n_samples} mẫu từ Q-agent...")

    while len(X_list) < n_samples:
        state = env.reset()

        for _ in range(steps_per_ep):
            # Lưu trạng thái thô (số xe thực, chưa rời rạc hóa)
            raw = env.get_state_raw().copy()

            # Q-agent chọn hành động (ít khám phá = hành động tốt hơn)
            action = epsilon_greedy(q_table, state, epsilon=0.02)

            X_list.append(raw)
            y_list.append(float(action))

            next_state, _, done = env.step(action)
            state = next_state

            if done or len(X_list) >= n_samples:
                break

    X = np.array(X_list[:n_samples], dtype=float)
    y = np.array(y_list[:n_samples], dtype=float).reshape(-1, 1)

    # Kiểm tra phân phối nhãn (phát hiện mất cân bằng)
    n_action0 = int(np.sum(y == 0))
    n_action1 = int(np.sum(y == 1))
    print(f"  Phân phối nhãn: action=0 ({n_action0}) | action=1 ({n_action1})")

    ratio = max(n_action0, n_action1) / len(y) * 100
    if ratio > 75:
        print(f"  [CANH BAO] Mat can bang nhan: {ratio:.0f}% cho 1 nhan")

    return X, y


def normalize(X: np.ndarray, max_cars: int = 20) -> np.ndarray:
    """
    Chuẩn hóa đầu vào về khoảng [0, 1] bằng cách chia cho max_cars.

    Lý do chuẩn hóa:
      - Tránh gradient bị chi phối bởi đặc trưng có giá trị lớn
      - Giúp quá trình huấn luyện hội tụ nhanh và ổn định hơn

    Args:
        X       : Ma trận đầu vào gốc, shape (n, 4)
        max_cars: Giá trị tối đa (dùng làm mẫu số)

    Returns:
        np.ndarray: Đầu vào đã chuẩn hóa
    """
    return X / float(max_cars)


def train_val_split(X: np.ndarray,
                    y: np.ndarray,
                    val_ratio: float = 0.2,
                    seed: int = SEED) -> tuple:
    """
    Chia dữ liệu thành tập huấn luyện (train) và kiểm định (validation).

    Tỷ lệ mặc định: 80% train, 20% validation.
    Validation set dùng để phát hiện overfitting trong quá trình huấn luyện.

    Args:
        X        : Ma trận đặc trưng
        y        : Vector nhãn
        val_ratio: Tỷ lệ validation (0.0 – 1.0)
        seed     : Seed ngẫu nhiên

    Returns:
        tuple: (X_train, X_val, y_train, y_val)
    """
    np.random.seed(seed)
    n     = X.shape[0]
    idx   = np.random.permutation(n)
    split = int(n * (1 - val_ratio))

    return (X[idx[:split]], X[idx[split:]],
            y[idx[:split]], y[idx[split:]])


# ================================================================
#  PHẦN 3: LƯU / TẢI MÔ HÌNH ANN
# ================================================================

def save_ann(model: TrafficANN, path: str = "models/ann_model.pkl") -> None:
    """
    Lưu toàn bộ đối tượng ANN (trọng số + lịch sử) ra file pickle.

    Args:
        model: Đối tượng TrafficANN đã huấn luyện
        path : Đường dẫn file đầu ra
    """
    with open(path, "wb") as f:
        pickle.dump(model, f)
    print(f"  Da luu ANN -> '{path}'")


def load_ann(path: str = "models/ann_model.pkl") -> "TrafficANN":
    """
    Tải ANN từ file pickle.

    Args:
        path: Đường dẫn file ANN

    Returns:
        TrafficANN: Mô hình đã tải
    """
    with open(path, "rb") as f:
        model = pickle.load(f)
    print(f"  Da tai ANN <- '{path}'")
    return model
