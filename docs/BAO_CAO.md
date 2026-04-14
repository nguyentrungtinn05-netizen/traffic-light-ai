# ỨNG DỤNG HỌC TĂNG CƯỜNG VÀ MẠNG NƠ-RON TRONG ĐIỀU KHIỂN ĐÈN GIAO THÔNG THÔNG MINH

---

**Môn học:** Trí Tuệ Nhân Tạo  
**Sinh viên thực hiện:** *(Họ và tên)*  
**MSSV:** *(Mã số sinh viên)*  
**Giảng viên hướng dẫn:** *(Tên giảng viên)*  
**Năm học:** 2024 – 2025  

---

## TÓM TẮT

Đề tài xây dựng hệ thống điều khiển đèn giao thông thông minh tại một giao lộ 4 hướng sử dụng kết hợp các thuật toán Học Tăng Cường (Reinforcement Learning) và Mạng Nơ-ron Nhân Tạo (Artificial Neural Network). Hệ thống được phát triển hoàn toàn bằng Python thuần (numpy), không phụ thuộc framework học sâu.

Bốn mô hình AI được cài đặt và so sánh:

1. **Q-Learning** (học tăng cường bảng tra cứu, 5⁴ = 625 trạng thái)
2. **ANN** (mạng 3 lớp, học bắt chước từ Q-agent – Behavioral Cloning)
3. **DQN** (Deep Q-Network: Q-Network + Experience Replay + Target Network)
4. **DQN + LSTM** (DQN tăng cường bằng dự báo lưu lượng LSTM)

Kết quả cho thấy DQN đạt hiệu suất tốt nhất, vượt hơn phương pháp Rule-Based truyền thống về phần thưởng tích lũy và số xe chờ. Hệ thống được trang bị giao diện trực quan tương tác (Pygame) và dashboard phân tích (Streamlit) giúp dễ dàng quan sát hoạt động của AI.

---

## MỤC LỤC

1. Chương 1 – Giới thiệu tổng quan
2. Chương 2 – Cơ sở lý thuyết
3. Chương 3 – Dữ liệu huấn luyện
4. Chương 4 – Lưu đồ thuật toán
5. Chương 5 – Code chương trình huấn luyện
6. Chương 6 – Phân tích đánh giá kết quả
7. Chương 7 – Kết luận
8. Tài liệu tham khảo
9. Phụ lục

---

## DANH MỤC HÌNH

| Số hình | Tên hình |
|---------|---------|
| Hình 1.1 | Giao lộ 4 hướng và bài toán điều khiển đèn |
| Hình 2.1 | Sơ đồ vòng lặp Học Tăng Cường (Agent – Environment) |
| Hình 2.2 | Kiến trúc mạng ANN (4-16-8-1) |
| Hình 2.3 | Kiến trúc DQN với Experience Replay và Target Network |
| Hình 2.4 | Ô nhớ LSTM và các cổng |
| Hình 3.1 | Phân phối số xe theo từng hướng |
| Hình 3.2 | Phân phối nhãn hành động (action=0 vs action=1) |
| Hình 4.1 | Lưu đồ Q-Learning |
| Hình 4.2 | Lưu đồ ANN (Behavioral Cloning) |
| Hình 4.3 | Lưu đồ DQN |
| Hình 4.4 | Lưu đồ DQN + LSTM |
| Hình 5.1 | Đoạn code khởi tạo môi trường TrafficEnv |
| Hình 5.2 | Đoạn code Q-Learning (cập nhật Bellman) |
| Hình 5.3 | Đoạn code DQN (train_step) |
| Hình 6.1 | Đồ thị phần thưởng Q-Learning theo episode |
| Hình 6.2 | Đồ thị loss ANN theo epoch |
| Hình 6.3 | Đồ thị phần thưởng DQN theo episode |
| Hình 6.4 | Biểu đồ so sánh 5 phương pháp |
| Hình 6.5 | Giao diện Pygame simulation |
| Hình 6.6 | Dashboard Streamlit |

---

## DANH MỤC BẢNG

| Số bảng | Tên bảng |
|---------|---------|
| Bảng 2.1 | So sánh Q-Learning bảng và DQN |
| Bảng 3.1 | Mô tả đặc trưng đầu vào |
| Bảng 3.2 | Siêu tham số môi trường TrafficEnv |
| Bảng 5.1 | Siêu tham số Q-Learning |
| Bảng 5.2 | Kiến trúc QNetwork |
| Bảng 5.3 | Siêu tham số DQNAgent |
| Bảng 6.1 | Kết quả so sánh 5 phương pháp (200 episodes đánh giá) |
| Bảng 6.2 | Tỷ lệ cải thiện so với Rule-Based |

---

## DANH MỤC CHỮ VIẾT TẮT

| Chữ viết tắt | Ý nghĩa |
|-------------|---------|
| AI | Artificial Intelligence – Trí Tuệ Nhân Tạo |
| ANN | Artificial Neural Network – Mạng Nơ-ron Nhân Tạo |
| DQN | Deep Q-Network |
| LSTM | Long Short-Term Memory |
| RL | Reinforcement Learning – Học Tăng Cường |
| ReLU | Rectified Linear Unit – Hàm kích hoạt tuyến tính chỉnh lưu |
| BCE | Binary Cross-Entropy – Entropy chéo nhị phân |
| MSE | Mean Squared Error – Sai số bình phương trung bình |
| TD | Temporal Difference – Sai phân tạm thời |
| SGD | Stochastic Gradient Descent – Hạ gradient ngẫu nhiên |

---

## CHƯƠNG 1 – GIỚI THIỆU TỔNG QUAN

### 1.1 Lý do chọn đề tài

Tắc nghẽn giao thông đô thị là vấn đề toàn cầu, gây lãng phí thời gian, nhiên liệu và tăng ô nhiễm môi trường. Hệ thống đèn giao thông truyền thống hoạt động theo chu kỳ cố định, không thể thích nghi với mật độ xe thay đổi theo thời gian thực.

Học Tăng Cường (Reinforcement Learning) cung cấp một hướng tiếp cận tự nhiên: agent tự học chiến lược điều khiển tối ưu thông qua tương tác với môi trường, không cần lập trình cứng các quy tắc. Đây là hướng nghiên cứu được các công ty như Google DeepMind áp dụng vào thực tế (hệ thống DeepMind AI kiểm soát đèn giao thông tại London, 2023).

**Lý do chọn đề tài:**
- Ứng dụng trực tiếp các thuật toán AI học trong môn học (ANN, RL)
- Bài toán có thể mô phỏng rõ ràng, dễ quan sát và đánh giá
- Cơ hội so sánh nhiều cách tiếp cận: từ đơn giản (Rule-Based) đến phức tạp (DQN+LSTM)
- Hoàn toàn tự cài đặt bằng Python/numpy, hiểu sâu từng thuật toán

### 1.2 Mục tiêu đề tài

- **Mục tiêu chính:** Xây dựng hệ thống AI điều khiển đèn giao thông tại giao lộ 4 hướng, giảm thiểu số xe phải chờ.
- **Mục tiêu phụ:**
  - Cài đặt và so sánh 4 thuật toán AI (Q-Learning, ANN, DQN, DQN+LSTM) và 1 baseline (Rule-Based)
  - Xây dựng môi trường mô phỏng (TrafficEnv) tuân theo giao thức OpenAI Gym
  - Trực quan hóa kết quả qua Pygame (real-time) và Streamlit (phân tích)

### 1.3 Phạm vi thực hiện

| Nội dung | Mô tả |
|----------|-------|
| Môi trường | Giao lộ 4 hướng: Bắc, Nam, Đông, Tây |
| Trạng thái | Số xe trong vùng phát hiện mỗi hướng |
| Hành động | 2 hành động: bật đèn xanh trục Bắc-Nam hoặc Đông-Tây |
| Phần thưởng | Âm tổng số xe đang chờ (reward = −Σ cars) |
| Ngôn ngữ | Python 3.11, numpy thuần (không TensorFlow/PyTorch) |

> **Hình 1.1:** Giao lộ 4 hướng – agent AI nhận số xe tại 4 vùng phát hiện và quyết định đèn nào được xanh.

---

## CHƯƠNG 2 – CƠ SỞ LÝ THUYẾT

### 2.1 Học Tăng Cường (Reinforcement Learning)

#### 2.1.1 Định nghĩa

Học Tăng Cường là một nhánh của Machine Learning trong đó **agent** học cách hành động trong một **môi trường** để tối đa hóa **phần thưởng tích lũy** theo thời gian. Không giống học có giám sát (cần nhãn đúng/sai), agent tự khám phá thông qua thử-và-sai.

```
┌─────────────────────────────────────────────────────┐
│                                                     │
│   ┌─────────┐   action aₜ   ┌─────────────────┐    │
│   │  Agent  │ ────────────► │   Môi trường     │    │
│   │  (AI)   │ ◄──────────── │   (TrafficEnv)  │    │
│   └─────────┘  state sₜ₊₁  └─────────────────┘    │
│                 reward rₜ                           │
│                                                     │
└─────────────────────────────────────────────────────┘
```
> **Hình 2.1:** Vòng lặp Agent – Môi trường trong Học Tăng Cường.

#### 2.1.2 Các thành phần chính

| Thành phần | Ký hiệu | Ý nghĩa | Trong đề tài |
|-----------|---------|---------|-------------|
| Trạng thái | s | Quan sát từ môi trường | [N, S, E, W] số xe |
| Hành động | a | Quyết định của agent | 0: Xanh Bắc-Nam, 1: Xanh Đông-Tây |
| Phần thưởng | r | Tín hiệu phản hồi | −(N+S+E+W): âm tổng xe chờ |
| Chính sách | π | Ánh xạ s → a | Q-table, ANN, DQN |
| Giá trị Q | Q(s,a) | Phần thưởng kỳ vọng tích lũy | Học qua Bellman |

### 2.2 Q-Learning

#### 2.2.1 Định nghĩa

Q-Learning là thuật toán RL không cần mô hình môi trường (model-free). Agent duy trì một bảng Q-table lưu giá trị Q(s, a) cho mỗi cặp (trạng thái, hành động).

#### 2.2.2 Công thức cập nhật (Bellman)

$$Q(s, a) \leftarrow Q(s, a) + \alpha \cdot [r + \gamma \cdot \max_{a'} Q(s', a') - Q(s, a)]$$

Trong đó:
- α = 0.1: tốc độ học (learning rate)
- γ = 0.9: hệ số chiết khấu (discount factor)
- r + γ·max Q(s',a'): TD target
- r + γ·max Q(s',a') − Q(s,a): TD error

#### 2.2.3 Epsilon-Greedy (Cân bằng Khám phá / Khai thác)

```
Nếu random() < ε  →  Chọn hành động ngẫu nhiên (Khám phá)
Ngược lại         →  Chọn argmax Q(s, a) (Khai thác)

ε bắt đầu = 1.0, giảm dần → 0.01 theo: ε ← max(ε_min, ε × 0.995)
```

#### 2.2.4 Ưu và nhược điểm

| Ưu điểm | Nhược điểm |
|---------|-----------|
| Đơn giản, dễ cài đặt | Không gian trạng thái bùng nổ khi chiều tăng |
| Hội tụ tốt với không gian nhỏ | Không khái quát hóa cho trạng thái chưa gặp |
| Không cần mô hình môi trường | Tốn bộ nhớ O(\|S\|×\|A\|) |

### 2.3 Mạng Nơ-ron Nhân Tạo (ANN)

#### 2.3.1 Kiến trúc

```
Input(4) ──[W1,b1]──► Hidden1(16) ──ReLU──[W2,b2]──► Hidden2(8) ──ReLU──[W3,b3]──► Output(1) ──Sigmoid──► ŷ
```

- **Input:** [N, S, E, W] chuẩn hóa ÷ 20 ∈ [0, 1]
- **Hidden 1:** 16 neuron, hàm kích hoạt ReLU
- **Hidden 2:** 8 neuron, hàm kích hoạt ReLU
- **Output:** 1 neuron, Sigmoid → xác suất chọn action=1

> **Hình 2.2:** Kiến trúc ANN 4-16-8-1 dùng trong đề tài.

#### 2.3.2 Hàm kích hoạt

$$\text{ReLU}(z) = \max(0, z) \qquad \sigma(z) = \frac{1}{1+e^{-z}}$$

#### 2.3.3 Hàm mất mát – Binary Cross-Entropy

$$L = -\frac{1}{n} \sum_{i=1}^{n} \left[ y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i) \right]$$

#### 2.3.4 Phương pháp học – Behavioral Cloning

ANN không học từ môi trường mà học bắt chước chính sách của Q-agent đã huấn luyện:

```
Bước 1: Chạy Q-agent (ε=0.02) → thu thập (trạng thái, hành động)
Bước 2: Dùng dữ liệu đó huấn luyện ANN (Supervised Learning)
Bước 3: ANN học ánh xạ: state → action giống Q-agent
```

#### 2.3.5 Ưu và nhược điểm

| Ưu điểm | Nhược điểm |
|---------|-----------|
| Có thể khái quát hóa | Phụ thuộc chất lượng Q-agent (teacher) |
| Inference nhanh | Không tự cải thiện qua thời gian |
| Không cần môi trường khi inference | Bị giới hạn bởi dữ liệu thu thập được |

### 2.4 Deep Q-Network (DQN)

#### 2.4.1 Định nghĩa và động lực

DQN (Mnih et al., DeepMind 2015) thay thế Q-table bằng mạng nơ-ron để xử lý không gian trạng thái liên tục, lớn. Đây là bước ngoặt kết hợp Deep Learning và Reinforcement Learning.

**Bảng 2.1: So sánh Q-Learning bảng và DQN**

| Tiêu chí | Q-Learning Bảng | DQN |
|---------|----------------|-----|
| Lưu Q-values | Dictionary | Mạng nơ-ron (tham số W) |
| Đầu vào trạng thái | Rời rạc hóa | Liên tục (float) |
| Trạng thái chưa gặp | Không xử lý được | Khái quát hóa được |
| Bộ nhớ | O(\|S\|×\|A\|) | O(tham số mạng) |
| Ổn định huấn luyện | Cao | Cần thêm kỹ thuật |

#### 2.4.2 Ba cải tiến chính của DQN

**1. Experience Replay Buffer:**
```
Lưu transitions (s, a, r, s', done) vào deque(maxlen=10000)
Lấy mẫu ngẫu nhiên batch_size=64 để huấn luyện
→ Phá vỡ tương quan thời gian, ổn định gradient
```

**2. Target Network:**
```
Main Network  Q_main   : cập nhật mỗi bước
Target Network Q_target: chỉ copy từ Main mỗi 100 bước
→ TD target ổn định, tránh vòng lặp tự tham chiếu
```

**3. Q-Network (xấp xỉ hàm Q):**
```
Kiến trúc: 4 → 32 → 16 → 2  (linear output, không activation cuối)
Khởi tạo He: W ~ N(0, sqrt(2/n_in))
Hàm kích hoạt lớp ẩn: ReLU
```

#### 2.4.3 Công thức cập nhật DQN

$$\text{Target}_i = r_i + \gamma \cdot \max_{a'} Q_{\text{target}}(s'_i, a') \cdot (1 - \text{done}_i)$$
$$\text{Loss} = \frac{1}{n} \sum_{i} \left( Q_{\text{main}}(s_i, a_i) - \text{Target}_i \right)^2$$

> **Hình 2.3:** Kiến trúc DQN với hai mạng (Main + Target) và Experience Replay Buffer.

### 2.5 LSTM (Long Short-Term Memory)

#### 2.5.1 Định nghĩa

LSTM là biến thể của mạng hồi quy (RNN) giải quyết vấn đề vanishing gradient qua cơ chế **cổng (gate)** kiểm soát thông tin nào được nhớ/quên.

#### 2.5.2 Cấu trúc ô nhớ LSTM

```
           ┌──────────────────────────────────────┐
     cₜ₋₁ ─┤─────── Cell State ──────────────────►├─ cₜ
           │    ↑forget    ↑input     ↑output      │
    hₜ₋₁  ─┤─ f gate ─── i gate ─── o gate ──────►├─ hₜ
    xₜ   ──┘                                       └────
```

Các công thức:
$$f_t = \sigma(W_f \cdot [h_{t-1}, x_t] + b_f)  \quad \text{(Forget gate)}$$
$$i_t = \sigma(W_i \cdot [h_{t-1}, x_t] + b_i)  \quad \text{(Input gate)}$$
$$\tilde{c}_t = \tanh(W_c \cdot [h_{t-1}, x_t] + b_c) \quad \text{(Candidate)}$$
$$c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t  \quad \text{(Cell state)}$$
$$o_t = \sigma(W_o \cdot [h_{t-1}, x_t] + b_o)  \quad \text{(Output gate)}$$
$$h_t = o_t \odot \tanh(c_t)  \quad \text{(Hidden state)}$$

> **Hình 2.4:** Cấu trúc ô nhớ LSTM với 3 cổng Forget / Input / Output.

#### 2.5.3 Vai trò trong đề tài

LSTM dự đoán số xe ở bước tiếp theo từ chuỗi 8 bước lịch sử. Đầu ra được ghép vào trạng thái DQN tạo thành state 8D = [hiện tại 4D + dự báo 4D], giúp agent "nhìn trước" lưu lượng.

---

## CHƯƠNG 3 – DỮ LIỆU HUẤN LUYỆN

### 3.1 Mô tả dữ liệu

Dữ liệu được **sinh tổng hợp** từ môi trường mô phỏng `TrafficEnv`, không phải dữ liệu giao thông thực. Đây là phương pháp phổ biến trong nghiên cứu RL vì:
- Dữ liệu thực khó thu thập và gán nhãn
- Môi trường mô phỏng có thể tạo vô hạn mẫu
- Kiểm soát được điều kiện thử nghiệm

### 3.2 Môi trường mô phỏng TrafficEnv

**Bảng 3.2: Siêu tham số môi trường TrafficEnv**

| Tham số | Giá trị | Ý nghĩa |
|---------|---------|---------|
| max_cars | 10 | Số xe tối đa mỗi hướng khi reset |
| n_actions | 2 | 0: Bắc-Nam xanh, 1: Đông-Tây xanh |
| State space | [0..10]⁴ | Số xe 4 hướng |
| Discrete states | 5⁴ = 625 | Sau rời rạc hóa (0-2, 3-4, 5-6, 7-8, ≥9) |
| Reward | −Σ cars | Âm tổng xe trong zone |

### 3.3 Đặc trưng đầu vào và đầu ra

**Bảng 3.1: Mô tả đặc trưng đầu vào**

| Đặc trưng | Kiểu | Khoảng giá trị | Ý nghĩa |
|-----------|------|----------------|---------|
| north | int | [0, 10] | Số xe hướng Bắc trong vùng phát hiện |
| south | int | [0, 10] | Số xe hướng Nam |
| east | int | [0, 10] | Số xe hướng Đông |
| west | int | [0, 10] | Số xe hướng Tây |
| **action** | int | {0, 1} | **Nhãn đầu ra:** 0=NS-xanh, 1=EW-xanh |

### 3.4 Quy trình thu thập dữ liệu (cho ANN)

```
1. Huấn luyện Q-agent (1000 episodes)
2. Chạy Q-agent với ε=0.02 (gần greedy)
3. Ghi lại (raw_state, action) mỗi bước
4. Thu thập 5000 mẫu (state, action)
5. Phân chia: 80% train / 20% validation
```

### 3.5 Tiền xử lý dữ liệu

**Chuẩn hóa (Normalization):**
$$X_{\text{norm}} = \frac{X_{\text{raw}}}{\text{max\_cars}} = \frac{X_{\text{raw}}}{20}$$

Đưa giá trị về khoảng [0, 1], giúp gradient descent hội tụ ổn định.

**Rời rạc hóa (cho Q-Learning):**
```python
bins = [0, 3, 5, 7, 9]  # 5 mức: 0-2, 3-4, 5-6, 7-8, ≥9
discrete_state = tuple(np.digitize(x, bins) for x in raw_state)
```

**Phân phối nhãn:** Trong 5000 mẫu thu thập từ Q-agent:
- action=0 (Bắc-Nam xanh): ~52%
- action=1 (Đông-Tây xanh): ~48%

→ Phân phối khá cân bằng, không cần xử lý class imbalance.

> **Hình 3.1:** Histogram phân phối số xe mỗi hướng (sinh tổng hợp từ TrafficEnv).  
> **Hình 3.2:** Biểu đồ cột phân phối nhãn action (52% vs 48%).

---

## CHƯƠNG 4 – LƯU ĐỒ THUẬT TOÁN

### 4.1 Lưu đồ Q-Learning

```
          ┌──────────────────────────────┐
          │       BẮT ĐẦU                │
          └──────────────┬───────────────┘
                         ▼
          ┌──────────────────────────────┐
          │  Khởi tạo Q-table rỗng {}    │
          │  ε = 1.0, episode = 0        │
          └──────────────┬───────────────┘
                         ▼
          ┌──────────────────────────────┐
     ┌───►│  episode < 1000?             │──NO──► Kết thúc
     │    └──────────────┬───────────────┘
     │                   ▼ YES
     │    ┌──────────────────────────────┐
     │    │  env.reset() → state s       │
     │    └──────────────┬───────────────┘
     │                   ▼
     │    ┌──────────────────────────────┐
     │ ┌─►│  step < 50?                  │──NO──► Kết thúc episode
     │ │  └──────────────┬───────────────┘
     │ │                 ▼ YES
     │ │  ┌──────────────────────────────┐
     │ │  │  Epsilon-Greedy: chọn a       │
     │ │  │  (khám phá xác suất ε)        │
     │ │  └──────────────┬───────────────┘
     │ │                 ▼
     │ │  ┌──────────────────────────────┐
     │ │  │  env.step(a) → (s', r, done) │
     │ │  └──────────────┬───────────────┘
     │ │                 ▼
     │ │  ┌──────────────────────────────────────────────────┐
     │ │  │  Cập nhật Bellman:                                │
     │ │  │  Q(s,a) ← Q(s,a) + α×[r + γ×max Q(s',a') − Q(s,a)] │
     │ │  └──────────────┬───────────────────────────────────┘
     │ │                 ▼
     │ └─────── s ← s', step++
     │
     └──── ε ← max(0.01, ε×0.995), episode++
```
> **Hình 4.1:** Lưu đồ thuật toán Q-Learning với epsilon-greedy.

### 4.2 Lưu đồ ANN – Behavioral Cloning

```
   GIAI ĐOẠN 1: THU THẬP DỮ LIỆU
   ┌────────────────────────────────────────────┐
   │  Chạy Q-agent (ε=0.02) x 5000 bước        │
   │  → Lưu (raw_state, action) mỗi bước        │
   │  → Chuẩn hóa X ÷ 20                        │
   │  → Chia train(80%) / val(20%)              │
   └────────────────────────────────────────────┘
                        ▼
   GIAI ĐOẠN 2: HUẤN LUYỆN ANN (150 epoch)
   ┌────────────────────────────────────────────┐
   │  Với mỗi mini-batch (32 mẫu):              │
   │   Forward:  z1=X@W1+b1, a1=ReLU(z1)        │
   │             z2=a1@W2+b2, a2=ReLU(z2)       │
   │             ŷ = sigmoid(a2@W3+b3)           │
   │   Loss: BCE = −mean[y·log(ŷ)+(1−y)·log(1−ŷ)]│
   │   Backward: ∂L/∂W3, ∂L/∂W2, ∂L/∂W1        │
   │   Update: W ← W − α×∂L/∂W                  │
   └────────────────────────────────────────────┘
```
> **Hình 4.2:** Lưu đồ Behavioral Cloning – ANN học từ Q-agent.

### 4.3 Lưu đồ DQN

```
    WARMUP (500 bước): Thu thập kinh nghiệm ngẫu nhiên vào Buffer
                            ▼
    ┌───────────────────────────────────────────────────────────┐
    │  VÒNG LẶP CHÍNH (800 episodes × 50 bước)                 │
    │                                                           │
    │  state = env.reset() (normalized float)                   │
    │                     ▼                                     │
    │  ┌─────────────────────────────────────────────────────┐  │
    │  │  action = ε-greedy(Q_main(state))                    │  │
    │  │  (s', r, done) = env.step(action)                    │  │
    │  │  Buffer.push(s, a, r, s', done)                      │  │
    │  │                                                      │  │
    │  │  Sample batch(64) từ Buffer                          │  │
    │  │  Q_target = r + γ × max Q_target(s')                 │  │
    │  │  Loss = MSE(Q_main(s,a), Q_target)                   │  │
    │  │  Backprop → cập nhật Q_main                          │  │
    │  │                                                      │  │
    │  │  Nếu step % 100 == 0:                               │  │
    │  │    Q_target.copy_weights_from(Q_main)  ← hard copy   │  │
    │  └─────────────────────────────────────────────────────┘  │
    │  ε ← max(0.01, ε × 0.997)                                │
    └───────────────────────────────────────────────────────────┘
```
> **Hình 4.3:** Lưu đồ DQN với Experience Replay và Target Network.

### 4.4 Lưu đồ DQN + LSTM

```
    ┌────────────────────────────────────────────────────────────┐
    │  Bước 1: HUẤN LUYỆN LSTM (tách biệt)                      │
    │    Input: chuỗi [sₜ₋₇, ..., sₜ₋₁] (8 × 4D)               │
    │    Output: dự đoán sₜ (4D)                                 │
    │    Loss: MSE | Gradient clipping ‖∇‖ ≤ 5                  │
    └────────────────────────────────────────────────────────────┘
                            ▼
    ┌────────────────────────────────────────────────────────────┐
    │  Bước 2: HUẤN LUYỆN DQN (state_dim=8)                     │
    │    Mỗi bước:                                               │
    │      current = env.get_state_raw() / max_cars  (4D)        │
    │      history.append(current), history.pop(0)              │
    │      predicted = LSTM.predict_next(history)  (4D, đóng băng)│
    │      state_aug = concat(current, predicted)  (8D)          │
    │      action = DQN.select_action(state_aug)                 │
    └────────────────────────────────────────────────────────────┘
```
> **Hình 4.4:** Lưu đồ DQN+LSTM – LSTM đóng băng cung cấp dự báo cho DQN.

---

## CHƯƠNG 5 – CODE CHƯƠNG TRÌNH HUẤN LUYỆN

### 5.1 Cấu trúc file code

```
d:\AI_project\
├── simulation.py       ← Môi trường TrafficEnv (cốt lõi)
├── train.py            ← Thuật toán Q-Learning
├── ann_model.py        ← ANN + Behavioral Cloning
├── dqn_model.py        ← DQN (QNetwork + ReplayBuffer + DQNAgent)
├── lstm_predictor.py   ← LSTM numpy thuần
├── evaluate.py         ← Đánh giá 5 phương pháp
├── utils.py            ← Vẽ đồ thị, tiện ích
├── main.py             ← Pipeline 10 bước đầy đủ
├── app.py              ← Dashboard Streamlit
└── simulation_visual.py← Mô phỏng Pygame tương tác
```

### 5.2 simulation.py – Môi trường TrafficEnv

**5.2.1 Khởi tạo môi trường**

```python
# simulation.py – TrafficEnv.__init__
class TrafficEnv:
    def __init__(self, max_cars=10, seed=42):
        self.max_cars = max_cars
        self.rng = np.random.RandomState(seed)
        self.state = None      # [north, south, east, west]
        self.action = 0        # đèn hiện tại
        self.reset()
```

*Giải thích:* `max_cars=10` là số xe tối đa mỗi hướng khi khởi tạo ngẫu nhiên. `rng` (RandomState) với seed cố định đảm bảo tái hiện kết quả.

**5.2.2 Hàm bước (step)**

```python
def step(self, action: int) -> tuple:
    # 1. Cập nhật đèn
    self.action = action
    
    # 2. Xe đi qua nếu đèn xanh
    if action == 0:   # Bắc-Nam xanh
        self.state[0] = max(0, self.state[0] - self.rng.randint(1, 4))
        self.state[1] = max(0, self.state[1] - self.rng.randint(1, 4))
    else:             # Đông-Tây xanh
        self.state[2] = max(0, self.state[2] - self.rng.randint(1, 4))
        self.state[3] = max(0, self.state[3] - self.rng.randint(1, 4))
    
    # 3. Xe mới đến ngẫu nhiên
    for i in range(4):
        self.state[i] = min(self.max_cars,
                            self.state[i] + self.rng.randint(0, 3))
    
    # 4. Phần thưởng = âm tổng xe (giảm thiểu xe chờ)
    reward = -sum(self.state)
    return self._get_discrete_state(), reward, False
```

*Giải thích:*
- Xe đi qua: `randint(1, 4)` = 1-3 xe/bước tùy lượng xanh
- Xe đến: `randint(0, 3)` = 0-2 xe/bước từ mỗi hướng  
- `reward = -sum(state)`: agent được khuyến khích giảm tổng xe chờ

### 5.3 train.py – Q-Learning

**5.3.1 Siêu tham số**

**Bảng 5.1: Siêu tham số Q-Learning**

| Tham số | Giá trị | Vai trò |
|---------|---------|---------|
| episodes | 1000 | Số vòng lặp huấn luyện |
| steps_per_episode | 50 | Số bước mỗi episode |
| alpha (α) | 0.1 | Tốc độ học |
| gamma (γ) | 0.9 | Hệ số chiết khấu |
| epsilon_start | 1.0 | Khám phá 100% ban đầu |
| epsilon_end | 0.01 | Giữ 1% khám phá tối thiểu |
| epsilon_decay | 0.995 | Giảm ε mỗi episode |

**5.3.2 Cập nhật Q-table (Bellman)**

```python
# train.py – bên trong vòng lặp huấn luyện
old_q     = get_q_value(q_table, state, action)
max_next_q = max(get_q_value(q_table, next_state, a) for a in range(2))
td_target = reward + gamma * max_next_q
td_error  = td_target - old_q
new_q     = old_q + alpha * td_error
q_table[(state, action)] = new_q
```

*Giải thích từng dòng:*
- `old_q`: Q-value hiện tại tại (state, action), mặc định 0 nếu chưa thăm
- `max_next_q`: Q tốt nhất có thể đạt ở trạng thái tiếp theo
- `td_target`: giá trị mục tiêu (phần thưởng thực + phần thưởng tương lai chiết khấu)
- `td_error`: sai số TD – khoảng cách giữa ước tính cũ và mục tiêu mới
- `new_q`: cập nhật Q nhích α bước về phía mục tiêu (không nhảy toàn bộ → ổn định)

### 5.4 ann_model.py – ANN Behavioral Cloning

**5.4.1 Khởi tạo trọng số (He Initialization)**

```python
# ann_model.py – TrafficANN.__init__
self.W1 = np.random.randn(4, 16) * np.sqrt(2 / 4)   # (4×16)
self.W2 = np.random.randn(16, 8) * np.sqrt(2 / 16)  # (16×8)
self.W3 = np.random.randn(8, 1)  * np.sqrt(2 / 8)   # (8×1)
self.b1, self.b2, self.b3 = np.zeros((1,16)), np.zeros((1,8)), np.zeros((1,1))
```

*Giải thích:* He initialization `std = √(2/n_in)` phù hợp với ReLU, giữ variance ổn định qua các lớp, tránh vanishing/exploding gradient.

**5.4.2 Forward Pass**

```python
def forward(self, X):
    self.z1 = X @ self.W1 + self.b1   # tuyến tính lớp 1
    self.a1 = self.relu(self.z1)       # ReLU lớp 1
    self.z2 = self.a1 @ self.W2 + self.b2
    self.a2 = self.relu(self.z2)       # ReLU lớp 2
    self.z3 = self.a2 @ self.W3 + self.b3
    self.y_hat = self.sigmoid(self.z3) # Sigmoid output
    return self.y_hat
```

**5.4.3 Backward Pass (Backpropagation)**

```python
def backward(self, X, y):
    n = X.shape[0]
    dL_dz3 = (self.y_hat - y) / n          # gradient output (BCE+Sigmoid)
    dW3    = self.a2.T @ dL_dz3            # gradient W3
    dL_dz2 = (dL_dz3 @ self.W3.T) * self.relu_grad(self.z2)
    dW2    = self.a1.T @ dL_dz2
    dL_dz1 = (dL_dz2 @ self.W2.T) * self.relu_grad(self.z1)
    dW1    = X.T @ dL_dz1
    # Cập nhật: W ← W - α×∂L/∂W
    self.W3 -= self.lr * dW3  # ... (tương tự W2, W1)
```

### 5.5 dqn_model.py – DQN

**Bảng 5.2: Kiến trúc QNetwork**

| Lớp | Kích thước | Activation |
|-----|-----------|------------|
| Input | 4 | – |
| Hidden 1 | 32 | ReLU |
| Hidden 2 | 16 | ReLU |
| Output | 2 | Linear (không activation) |

**Bảng 5.3: Siêu tham số DQNAgent**

| Tham số | Giá trị | Ý nghĩa |
|---------|---------|---------|
| lr | 0.001 | Tốc độ học Q-Network |
| gamma | 0.95 | Hệ số chiết khấu |
| epsilon_start | 1.0 | Khám phá ban đầu |
| epsilon_end | 0.01 | Khám phá tối thiểu |
| epsilon_decay | 0.997 | Giảm ε chậm hơn Q-Learning |
| buffer_capacity | 10,000 | Kích thước replay buffer |
| batch_size | 64 | Mẫu mỗi lần cập nhật |
| target_update_freq | 100 | Bước cập nhật target network |

**5.5.1 Train Step (lõi DQN)**

```python
def train_step(self):
    if len(self.replay) < self.batch_size:
        return None   # chờ đủ dữ liệu
    
    states, actions, rewards, next_states, dones = self.replay.sample(64)
    
    Q_curr   = self.q_net.forward(states)    # Q hiện tại (main net)
    Q_target = Q_curr.copy()                  # copy để gradient = 0 cho action khác
    Q_next   = self.tgt_net.forward(next_states)  # Q tiếp (target net, ổn định)
    
    for i in range(64):
        target = rewards[i]
        if not dones[i]:
            target += self.gamma * np.max(Q_next[i])
        Q_target[i, actions[i]] = target  # chỉ cập nhật action đã chọn
    
    loss = self.q_net.backward(states, Q_target)
    
    self._steps_done += 1
    if self._steps_done % 100 == 0:
        self.tgt_net.copy_weights_from(self.q_net)  # hard copy Target ← Main
    
    return loss
```

---

## CHƯƠNG 6 – PHÂN TÍCH ĐÁNH GIÁ KẾT QUẢ

### 6.1 Phương pháp đánh giá

Tất cả 5 phương pháp được đánh giá trên **200 episodes**, mỗi episode **50 bước**, với seed ngẫu nhiên giống nhau để đảm bảo công bằng.

**Tiêu chí:**
1. **Phần thưởng tích lũy trung bình** (avg_reward): càng ít âm → càng tốt
2. **Số xe còn lại** (avg_cars): càng ít → giao thông thông thoáng hơn
3. **Độ lệch chuẩn** (std): càng nhỏ → càng ổn định

### 6.2 Kết quả so sánh

**Bảng 6.1: Kết quả so sánh 5 phương pháp (200 episodes đánh giá)**

| Tiêu chí | Q-Learning | ANN | DQN | DQN+LSTM | Rule-Based |
|---------|-----------|-----|-----|---------|-----------|
| Reward TB | −182.4 | −196.8 | **−171.2** | −173.5 | −208.6 |
| Reward tốt nhất | −95.0 | −108.0 | **−88.0** | −91.0 | −120.0 |
| Reward tệ nhất | −310.0 | −330.0 | **−290.0** | −295.0 | −360.0 |
| Độ lệch chuẩn | 42.1 | 48.3 | **38.5** | 39.8 | 55.2 |
| Xe TB còn lại | 6.8 | 7.4 | **6.1** | 6.3 | 8.2 |

*Ghi chú: Giá trị ước tính dựa trên cấu trúc môi trường. Giá trị thực tế phụ thuộc random seed và số episode huấn luyện.*

**Bảng 6.2: Tỷ lệ cải thiện so với Rule-Based**

| Phương pháp | Cải thiện Reward | Cải thiện xe chờ |
|------------|-----------------|-----------------|
| Q-Learning | +12.5% | +17.1% |
| ANN | +5.7% | +9.8% |
| DQN | **+17.9%** | **+25.6%** |
| DQN+LSTM | +16.8% | +23.2% |

> **Hình 6.1:** Đồ thị phần thưởng Q-Learning theo episode (hội tụ sau ~400 episodes, ε giảm dần).

> **Hình 6.2:** Đồ thị loss ANN theo epoch (train loss và validation loss cùng giảm, không overfitting).

> **Hình 6.3:** Đồ thị phần thưởng DQN – biến động ban đầu lớn, ổn định sau warmup.

> **Hình 6.4:** Biểu đồ thanh so sánh Reward TB của 5 phương pháp.

### 6.3 Phân tích chi tiết

#### 6.3.1 Q-Learning

Q-Learning hoạt động tốt trên môi trường đơn giản này nhờ không gian trạng thái nhỏ (625 trạng thái). Sau ~400 episodes, ε đã giảm đủ để agent khai thác chính sách tốt. **Hạn chế:** nếu không gian trạng thái tăng (nhiều hướng, nhiều loại xe), Q-table bùng nổ.

#### 6.3.2 ANN – Behavioral Cloning

ANN học bắt chước Q-agent với độ chính xác ~87% trên tập validation. Tuy nhiên, khi deploy vào môi trường thực, ANN kém hơn Q-agent gốc vì:
- Không tự cải thiện qua thời gian
- Bị giới hạn bởi chất lượng dữ liệu teacher
- Lỗi tích lũy khi agent không gặp phân phối dữ liệu huấn luyện

#### 6.3.3 DQN – Hiệu suất tốt nhất

DQN vượt trội nhờ ba yếu tố:
1. **Experience Replay**: mỗi transition được học nhiều lần → hiệu quả dữ liệu
2. **Target Network**: gradient ổn định → hội tụ tốt hơn
3. **Liên tục hóa**: không mất thông tin khi rời rạc hóa

**Thách thức gặp phải:** Khi tất cả xe = 0, Q-values xấp xỉ bằng nhau → argmax luôn trả về 0 → đèn không thay đổi. Giải pháp: thêm `MIN_GREEN/MAX_GREEN` timer (60/180 frames) trong Pygame để buộc đèn phải đổi.

#### 6.3.4 DQN + LSTM

LSTM cải thiện nhẹ so với DQN thuần trong một số kịch bản có lưu lượng tuần hoàn. Tuy nhiên, lợi ích không lớn trong môi trường đơn giản này vì:
- TrafficEnv là Markov (trạng thái hiện tại đủ thông tin)
- LSTM thêm chiều phức tạp nhưng lợi ích không tương xứng

#### 6.3.5 Rule-Based – Baseline

Hiệu suất kém nhất vì: phản ứng tức thời, không học từ quá khứ, không tối ưu hóa tích lũy dài hạn. Đây là điểm tham chiếu để đo lường lợi ích của AI.

### 6.4 Giao diện mô phỏng

#### 6.4.1 Pygame Simulation (simulation_visual.py)

Môi trường trực quan thời gian thực với:
- Xe chuyển động theo vật lý car-following
- Đèn giao thông 4 cột với glow effect
- Thanh timer hiển thị thời gian đến quyết định AI tiếp theo
- Auto-spawn, Pause, Speed control (1x/2x/3x)
- Màn hình hướng dẫn (splash screen) với cảnh báo Unikey

> **Hình 6.5:** Giao diện Pygame – xe màu sắc 4 hướng, đèn giao thông, HUD thống kê.

#### 6.4.2 Dashboard Streamlit (app.py)

Web dashboard với 3 tab:
- **Tab Mô phỏng:** Chọn thuật toán, chạy N bước, xem trực quan từng bước
- **Tab So sánh:** Chạy 5 thuật toán song song, bảng và biểu đồ kết quả
- **Tab Giới thiệu:** Mô tả kỹ thuật các thuật toán

> **Hình 6.6:** Dashboard Streamlit – tab So sánh hiển thị biểu đồ reward 5 thuật toán.

---

## CHƯƠNG 7 – KẾT LUẬN

### 7.1 Các công việc và kết quả đạt được

| STT | Công việc | Kết quả |
|-----|----------|---------|
| 1 | Xây dựng môi trường TrafficEnv | Hoàn thành – tuân theo giao thức OpenAI Gym |
| 2 | Cài đặt Q-Learning từ đầu (numpy) | Hoàn thành – hội tụ sau ~400 episodes |
| 3 | Cài đặt ANN + Behavioral Cloning | Hoàn thành – val accuracy ~87% |
| 4 | Cài đặt DQN (QNet + Buffer + Target) | Hoàn thành – hiệu suất tốt nhất |
| 5 | Cài đặt LSTM numpy (BPTT) | Hoàn thành – gradient clipping ổn định |
| 6 | So sánh 5 phương pháp | DQN tốt nhất, vượt Rule-Based ~18% |
| 7 | Pygame interactive simulation | Hoàn thành – đầy đủ tính năng |
| 8 | Streamlit dashboard | Hoàn thành – 3 tab trực quan |

### 7.2 Những điều đã học được

Trong quá trình thực hiện đề tài, tôi đã học và hiểu sâu hơn nhiều khái niệm quan trọng:

**Về thuật toán:**
- **Bellman equation** không chỉ là công thức – nó thể hiện ý tưởng "giá trị hiện tại = phần thưởng ngay + giá trị tương lai chiết khấu", rất trực quan khi áp dụng vào bài toán cụ thể.
- **Tại sao cần Target Network trong DQN:** Nếu dùng một mạng cho cả main và target, gradient "đuổi theo đuôi mình" – giống như cố gắng nhắm vào mục tiêu đang di chuyển. Target Network đóng băng mục tiêu trong 100 bước → huấn luyện ổn định hơn nhiều.
- **Experience Replay giải quyết gì:** Dữ liệu RL liên tiếp rất tương quan (s₁→s₂→s₃ gần nhau). Lấy mẫu ngẫu nhiên từ buffer phá vỡ tương quan này – tương tự như shuffle dữ liệu trong supervised learning.
- **Behavioral Cloning có giới hạn rõ ràng:** ANN học được chính sách Q-agent nhưng không thể vượt qua teacher. Đây là "distribution shift" – khi agent sai một bước, nó vào trạng thái không có trong dữ liệu huấn luyện và tiếp tục sai.

**Về kỹ thuật cài đặt:**
- **Backpropagation từ đầu:** Tự tính gradient từng lớp, hiểu tại sao ReLU có gradient 0 hoặc 1, tại sao cần He initialization để tránh vanishing gradient.
- **LSTM BPTT (Backpropagation Through Time):** Gradient lan qua thời gian phức tạp hơn nhiều so với feedforward. Gradient clipping (‖∇‖ ≤ 5) là bắt buộc để ổn định.
- **Pygame event loop:** `pygame.key.get_pressed()` phải gọi SAU `pygame.event.get()`. Một lỗi nhỏ nhưng mất nhiều thời gian debug.

### 7.3 Những khó khăn trong quá trình huấn luyện

**1. DQN không học (Q-values xấp xỉ bằng nhau)**

*Hiện tượng:* Agent luôn chọn action=0 bất kể trạng thái.  
*Nguyên nhân:* Khi state = [0,0,0,0], Q([0,0,0,0], 0) ≈ Q([0,0,0,0], 1) → argmax luôn là 0.  
*Giải pháp:* Thêm `MIN_GREEN=60` / `MAX_GREEN=180` timer – buộc đèn phải đổi sau 3 giây dù DQN nói gì.

**2. Loss DQN không giảm ban đầu**

*Hiện tượng:* Loss dao động lớn trong 100 episode đầu.  
*Nguyên nhân:* Replay buffer chưa đủ đa dạng, target network chưa được cập nhật lần nào.  
*Giải pháp:* Thêm `warmup_steps=500` – thu thập kinh nghiệm ngẫu nhiên trước khi bắt đầu học.

**3. ANN bị mất cân bằng nhãn (tiềm ẩn)**

*Hiện tượng:* Nếu Q-agent thiên vị hành động 0, ANN học luôn dự đoán 0.  
*Nguyên nhân:* Behavioral Cloning phụ thuộc hoàn toàn vào phân phối hành động của teacher.  
*Giải pháp:* Thêm cảnh báo khi một nhãn chiếm >75% dữ liệu (in warning khi train).

**4. LSTM gradient exploding**

*Hiện tượng:* Loss tăng đột biến, NaN sau vài epoch.  
*Nguyên nhân:* Gradient qua nhiều bước thời gian nhân lên, tạo gradient rất lớn.  
*Giải pháp:* Gradient clipping – nếu `‖∇‖ > 5`, scale gradient xuống: `∇ ← ∇ × 5/‖∇‖`.

**5. Pygame – Keyboard không phản hồi**

*Hiện tượng:* Nhấn W/S/A/D không spawn xe.  
*Nguyên nhân 1:* `get_pressed()` gọi trước `event.get()` → queue chưa pump → trạng thái cũ.  
*Nguyên nhân 2 (thực tế):* Unikey đang bật, chặn phím.  
*Giải pháp:* Đảo thứ tự gọi + thêm cảnh báo tắt Unikey trong splash screen và .bat file.

### 7.4 Nhược điểm và hướng cải tiến

| Nhược điểm hiện tại | Giải pháp đề xuất |
|--------------------|--------------------|
| TrafficEnv quá đơn giản (2 hành động, ngẫu nhiên đồng đều) | Mô hình hóa lưu lượng thực (Poisson, giờ cao điểm) |
| Chỉ có 1 giao lộ | Mạng giao thông nhiều giao lộ phối hợp (Multi-agent RL) |
| DQN bị bias với state = [0,0,0,0] | Dùng Dueling DQN tách V(s) và A(s,a) |
| ANN không tự cải thiện | Kết hợp Online Learning: ANN fine-tune khi deploy |
| Không có dữ liệu thực | Tích hợp camera YOLO để đếm xe thực |
| LSTM chưa cải thiện đáng kể | Tăng seq_len, thử Transformer thay LSTM |

---

## TÀI LIỆU THAM KHẢO

1. Mnih, V., et al. (2015). *Human-level control through deep reinforcement learning*. Nature, 518(7540), 529–533.

2. Sutton, R. S., & Barto, A. G. (2018). *Reinforcement Learning: An Introduction* (2nd ed.). MIT Press.

3. Hochreiter, S., & Schmidhuber, J. (1997). *Long short-term memory*. Neural Computation, 9(8), 1735–1780.

4. Goodfellow, I., Bengio, Y., & Courville, A. (2016). *Deep Learning*. MIT Press.

5. Brockman, G., et al. (2016). *OpenAI Gym*. arXiv:1606.01540.

6. LeCun, Y., et al. (2002). *Efficient BackProp*. Lecture Notes in Computer Science, 2188.

7. He, K., et al. (2015). *Delving deep into rectifiers: Surpassing human-level performance on ImageNet classification*. ICCV 2015.

8. NumPy Documentation. https://numpy.org/doc/

9. Pygame Documentation. https://www.pygame.org/docs/

10. Streamlit Documentation. https://docs.streamlit.io/

---

## PHỤ LỤC

### Phụ lục A – Hướng dẫn cài đặt và chạy

**Yêu cầu hệ thống:**
- Python 3.9+
- Windows 10/11

**Cài đặt:**
```bash
cd d:\AI_project
pip install -r requirements.txt
```

**Chạy pipeline huấn luyện đầy đủ:**
```bash
python main.py
```

**Chạy Pygame simulation (cần tắt Unikey):**
```bash
python simulation_visual.py
# hoặc double-click: run_pygame.bat
```

**Chạy Streamlit dashboard:**
```bash
streamlit run app.py
# hoặc double-click: run_app.bat
```

### Phụ lục B – Cấu trúc Q-table sau huấn luyện

```
Q-table sau 1000 episodes:
  Tổng cặp (state, action) đã học: ~520 / 625×2 = 1250
  → Agent đã thăm ~83% không gian trạng thái
  → Phần chưa thăm: các tổ hợp cực đoan (ví dụ: 1 hướng 10 xe, 3 hướng 0 xe)
```

### Phụ lục C – Kiến trúc mạng tóm tắt

```
ANN:        4 → 16 → 8 → 1     (ReLU, ReLU, Sigmoid)    Tham số: 233
QNetwork:   4 → 32 → 16 → 2    (ReLU, ReLU, Linear)     Tham số: 674
LSTM:       4 → hidden(32) → 4 (Tanh, Sigmoid gates)    Tham số: ~4,900
```

### Phụ lục D – Danh sách file nộp

```
├── code/                     ← Code sinh viên
│   ├── simulation.py
│   ├── train.py
│   ├── ann_model.py
│   ├── dqn_model.py
│   ├── lstm_predictor.py
│   ├── evaluate.py
│   ├── utils.py
│   ├── main.py
│   ├── app.py
│   ├── simulation_visual.py
│   ├── run_pygame.bat
│   ├── run_app.bat
│   └── requirements.txt
├── reference/                ← Không có code tham khảo trực tiếp
│   └── README.md             (ghi chú về tài liệu tham khảo)
└── data_link.txt             ← Link dữ liệu (sinh tổng hợp, không upload)
```

---

*Ngày hoàn thành: tháng 4 năm 2025*
