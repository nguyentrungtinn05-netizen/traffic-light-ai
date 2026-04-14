"""
=============================================================
FILE: simulation.py
MÔ TẢ: Môi trường mô phỏng giao thông tại giao lộ 4 hướng.
       Đây là "sân chơi" (environment) cho thuật toán RL.
=============================================================
"""

import numpy as np
import random


class TrafficEnv:
    """
    Lớp mô phỏng giao lộ 4 hướng: Bắc (North), Nam (South),
    Đông (East), Tây (West).

    - STATE  (Trạng thái): số xe ở mỗi hướng (đã rời rạc hóa)
    - ACTION (Hành động) : 0 = đèn xanh Bắc-Nam
                           1 = đèn xanh Đông-Tây
    - REWARD (Phần thưởng): âm tổng số xe (càng ít xe càng tốt)
    """

    def __init__(self, max_cars: int = 20, green_flow: int = 4,
                 arrival_rate: float = 2.0, n_bins: int = 5):
        """
        Khởi tạo môi trường giao thông.

        Args:
            max_cars    : Số xe tối đa mỗi hướng có thể chứa
            green_flow  : Số xe tối đa thoát ra khi đèn xanh mỗi bước
            arrival_rate: Tốc độ xe đến trung bình (phân phối Poisson)
            n_bins      : Số mức rời rạc hóa cho mỗi hướng
        """
        self.max_cars     = max_cars
        self.green_flow   = green_flow
        self.arrival_rate = arrival_rate
        self.n_bins       = n_bins

        # Kích thước mỗi bin = max_cars / n_bins
        # Ví dụ: max_cars=20, n_bins=5 → mỗi bin chứa 4 xe
        self.bin_size = max_cars / n_bins

        # Trạng thái thô: mảng 4 phần tử [north, south, east, west]
        self.state: np.ndarray = np.zeros(4, dtype=int)

        # Đặt lại môi trường lần đầu
        self.reset()

    # ------------------------------------------------------------------
    def reset(self) -> tuple:
        """
        Đặt lại môi trường về trạng thái ban đầu (mỗi episode mới).

        Returns:
            tuple: Trạng thái rời rạc (discrete_state)
        """
        # Khởi tạo số xe ngẫu nhiên từ 0 đến max_cars // 2
        # (không bắt đầu quá đầy hoặc quá trống)
        self.state = np.array([
            random.randint(0, self.max_cars // 2),   # Bắc
            random.randint(0, self.max_cars // 2),   # Nam
            random.randint(0, self.max_cars // 2),   # Đông
            random.randint(0, self.max_cars // 2),   # Tây
        ], dtype=int)

        return self._get_discrete_state()

    # ------------------------------------------------------------------
    def _get_discrete_state(self) -> tuple:
        """
        Chuyển số xe thực (continuous) → mức rời rạc (discrete).

        Ví dụ với n_bins=5, max_cars=20 (bin_size=4):
            0–3  xe → mức 0
            4–7  xe → mức 1
            8–11 xe → mức 2
            12–15 xe → mức 3
            16–20 xe → mức 4

        Returns:
            tuple: (north_bin, south_bin, east_bin, west_bin)
        """
        # Chia số xe cho bin_size, lấy nguyên, giới hạn tối đa n_bins-1
        discrete = np.clip(
            (self.state / self.bin_size).astype(int),
            0, self.n_bins - 1
        )
        return tuple(discrete)

    # ------------------------------------------------------------------
    def step(self, action: int) -> tuple:
        """
        Thực hiện một bước trong môi trường.

        Quy trình mỗi bước:
          1. Xe thoát ra theo hướng đèn xanh
          2. Xe mới đến ở tất cả các hướng (ngẫu nhiên)
          3. Tính phần thưởng = âm tổng số xe còn lại

        Args:
            action (int): 0 = đèn xanh Bắc-Nam | 1 = đèn xanh Đông-Tây

        Returns:
            tuple: (next_discrete_state, reward, done)
        """
        north, south, east, west = self.state

        # --- Bước 1: Xe thoát ra theo hướng đèn xanh ---
        flow = random.randint(1, self.green_flow)

        if action == 0:
            cleared = min(north, flow) + min(south, flow)
            north = max(0, north - flow)
            south = max(0, south - flow)
        else:
            cleared = min(east, flow) + min(west, flow)
            east = max(0, east - flow)
            west = max(0, west - flow)

        # --- Bước 2: Xe mới đến (phân phối Poisson) ---
        arrivals = np.random.poisson(self.arrival_rate, size=4)

        north = min(self.max_cars, north + arrivals[0])
        south = min(self.max_cars, south + arrivals[1])
        east  = min(self.max_cars, east  + arrivals[2])
        west  = min(self.max_cars, west  + arrivals[3])

        self.state = np.array([north, south, east, west], dtype=int)

        # --- Bước 3: Reward đa thành phần ---
        #
        # Thiết kế:
        #   +2.0 × cleared  : thưởng mỗi xe thực sự thoát (throughput)
        #   -0.3 × total    : phạt tổng xe đang chờ (congestion)
        #   -0.7 × max_q    : phạt hướng bị "đói" nặng nhất (starvation)
        #
        # Tại sao thêm max_q?
        #   Nếu chỉ dùng total, agent học giỏi 2 hướng nhưng có thể bỏ
        #   qua hướng thứ 3/4 → xe xếp hàng dài vô hạn một chiều.
        #   max_q phạt mạnh khi có bất kỳ hướng nào bị nghẽn nặng,
        #   buộc agent cân bằng giữa các pha.
        #
        # Clipping [-20, 15] tránh reward quá cực đoan destabilize training.
        total_cars = int(np.sum(self.state))
        max_q      = int(np.max(self.state))
        reward     = (cleared * 2.0
                      - total_cars * 0.3
                      - max_q * 0.7)
        reward     = float(np.clip(reward, -20.0, 15.0))

        done = False

        return self._get_discrete_state(), reward, done

    # ------------------------------------------------------------------
    def get_total_cars(self) -> int:
        """
        Trả về tổng số xe đang có tại giao lộ.

        Returns:
            int: Tổng số xe (north + south + east + west)
        """
        return int(np.sum(self.state))

    # ------------------------------------------------------------------
    def get_state_raw(self) -> np.ndarray:
        """
        Trả về trạng thái thô (số xe thực tế, chưa rời rạc hóa).
        Dùng cho thuật toán Rule-Based cần biết chính xác số xe.

        Returns:
            np.ndarray: Mảng [north, south, east, west]
        """
        return self.state.copy()

    # ------------------------------------------------------------------
    def render(self) -> None:
        """In trạng thái hiện tại ra màn hình."""
        n, s, e, w = self.state
        print(f"  Bac={n:2d} | Nam={s:2d} | Dong={e:2d} | Tay={w:2d} "
              f"| Tong={self.get_total_cars():3d}")


# ================================================================
#  LỚP MÔI TRƯỜNG 4 PHA (MULTI-PHASE)
# ================================================================

class MultiPhaseTrafficEnv:
    """
    Môi trường giao lộ 4 pha — mở rộng thực tế hơn TrafficEnv.

    MÔ HÌNH HÓA:
      Mỗi hướng có 2 làn: thẳng (straight) và rẽ trái (left-turn).
      → State 8D: [n_str, n_left, s_str, s_left, e_str, e_left, w_str, w_left]

    4 HÀNH ĐỘNG (4 PHA ĐÈN):
      0: NS_through   — Bắc-Nam thẳng (flow cao: 4 xe/bước)
      1: EW_through   — Đông-Tây thẳng (flow cao: 4 xe/bước)
      2: NS_left      — Bắc-Nam rẽ trái (flow thấp: 2 xe/bước, pha bảo vệ)
      3: EW_left      — Đông-Tây rẽ trái (flow thấp: 2 xe/bước, pha bảo vệ)

    TẠI SAO CẦN DQN?
      State space = 5^8 = 390,625 trạng thái → Q-table quá lớn
      DQN xấp xỉ Q(s,a) bằng mạng nơ-ron → không cần bảng

    PHẦN THƯỞNG:
      Âm tổng xe ở tất cả làn (minimize total congestion)
    """

    # Flow khi đèn xanh mỗi loại pha
    _FLOW = {
        0: {"ns_str": 4, "ns_left": 0, "ew_str": 0, "ew_left": 0},  # NS through
        1: {"ns_str": 0, "ns_left": 0, "ew_str": 4, "ew_left": 0},  # EW through
        2: {"ns_str": 0, "ns_left": 2, "ew_str": 0, "ew_left": 0},  # NS left-turn
        3: {"ns_str": 0, "ns_left": 0, "ew_str": 0, "ew_left": 2},  # EW left-turn
    }

    def __init__(self,
                 max_cars:     int   = 15,
                 arrival_rate: float = 1.5,
                 left_ratio:   float = 0.3):
        """
        Args:
            max_cars    : Sức chứa mỗi làn
            arrival_rate: Xe đến TB mỗi bước (Poisson)
            left_ratio  : Tỷ lệ xe rẽ trái so với thẳng
        """
        self.max_cars     = max_cars
        self.arrival_rate = arrival_rate
        self.left_ratio   = left_ratio   # Xe rẽ trái ≈ 30% tổng

        # state[i]: số xe, thứ tự = [n_str, n_left, s_str, s_left,
        #                             e_str, e_left, w_str, w_left]
        self.state = np.zeros(8, dtype=int)
        self.reset()

    def reset(self) -> np.ndarray:
        """Đặt lại môi trường, trả về state 8D."""
        self.state = np.array([
            random.randint(0, self.max_cars // 2),   # n_straight
            random.randint(0, self.max_cars // 4),   # n_left (ít hơn)
            random.randint(0, self.max_cars // 2),   # s_straight
            random.randint(0, self.max_cars // 4),   # s_left
            random.randint(0, self.max_cars // 2),   # e_straight
            random.randint(0, self.max_cars // 4),   # e_left
            random.randint(0, self.max_cars // 2),   # w_straight
            random.randint(0, self.max_cars // 4),   # w_left
        ], dtype=int)
        return self.state.astype(float) / self.max_cars   # Normalized

    def step(self, action: int) -> tuple:
        """
        Thực hiện hành động và trả về (next_state_norm, reward, done).

        Args:
            action: 0, 1, 2, hoặc 3 (4 pha đèn)

        Returns:
            tuple: (next_state_normalized, reward, done)
        """
        flow = self._FLOW[action]

        # Xe thoát ra theo pha đèn
        n_str, n_left, s_str, s_left, e_str, e_left, w_str, w_left = self.state

        n_str  = max(0, n_str  - random.randint(1, max(1, flow["ns_str"])))   if flow["ns_str"]   else n_str
        s_str  = max(0, s_str  - random.randint(1, max(1, flow["ns_str"])))   if flow["ns_str"]   else s_str
        n_left = max(0, n_left - random.randint(1, max(1, flow["ns_left"])))  if flow["ns_left"]  else n_left
        s_left = max(0, s_left - random.randint(1, max(1, flow["ns_left"])))  if flow["ns_left"]  else s_left
        e_str  = max(0, e_str  - random.randint(1, max(1, flow["ew_str"])))   if flow["ew_str"]   else e_str
        w_str  = max(0, w_str  - random.randint(1, max(1, flow["ew_str"])))   if flow["ew_str"]   else w_str
        e_left = max(0, e_left - random.randint(1, max(1, flow["ew_left"])))  if flow["ew_left"]  else e_left
        w_left = max(0, w_left - random.randint(1, max(1, flow["ew_left"])))  if flow["ew_left"]  else w_left

        # Xe mới đến (Poisson, phân tách straight vs left-turn)
        r  = self.arrival_rate
        lr = self.left_ratio
        arrivals = np.random.poisson([r*(1-lr), r*lr, r*(1-lr), r*lr,
                                      r*(1-lr), r*lr, r*(1-lr), r*lr])

        new = np.array([n_str + arrivals[0], n_left + arrivals[1],
                         s_str + arrivals[2], s_left + arrivals[3],
                         e_str + arrivals[4], e_left + arrivals[5],
                         w_str + arrivals[6], w_left + arrivals[7]])

        self.state = np.clip(new, 0, self.max_cars).astype(int)

        total  = int(np.sum(self.state))
        reward = -total
        return self.state.astype(float) / self.max_cars, reward, False

    def get_total_cars(self) -> int:
        """Tổng xe tất cả làn."""
        return int(np.sum(self.state))

    def get_state_raw(self) -> np.ndarray:
        """Trạng thái thô."""
        return self.state.copy()
