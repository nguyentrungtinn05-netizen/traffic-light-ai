# Traffic Light AI — Điều khiển đèn giao thông bằng AI

## Chạy ngay

| Muốn làm gì | Mở file này |
|-------------|------------|
| **Xem mô phỏng xe chạy (Pygame)** | Double-click `run_pygame.bat` |
| **Huấn luyện lại toàn bộ** | `python main.py` |

> ⚠️ **Tắt Unikey** trước khi dùng Pygame — phím W/S/A/D sẽ bị chặn nếu để Unikey.

---

## Cấu trúc

```
AI_project/
│
├── run_pygame.bat        ← CHẠY mô phỏng (double-click)
├── main.py               ← HUẤN LUYỆN toàn bộ pipeline
├── simulation_visual.py  ← Code Pygame (gọi từ bat)
├── app.py                ← Code Streamlit dashboard
├── requirements.txt
│
├── src/                  ← Thư viện nội bộ (không cần mở)
│   ├── simulation.py     ← Môi trường TrafficEnv
│   ├── train.py          ← Q-Learning
│   ├── ann_model.py      ← ANN + Behavioral Cloning
│   ├── dqn_model.py      ← DQN
│   ├── lstm_predictor.py ← LSTM
│   ├── evaluate.py       ← So sánh 5 thuật toán
│   └── utils.py          ← Đồ thị, tiện ích
│
├── models/               ← Model đã train (.pkl) — dùng bởi Pygame
├── plots/                ← Đồ thị kết quả (.png)
├── data/                 ← Dữ liệu mô phỏng (.csv)
└── docs/                 ← Báo cáo Word + Markdown
```

---

## Cài đặt

```bash
pip install -r requirements.txt
```

## Điều khiển Pygame

`W/S/A/D` thêm xe · `T` auto-spawn · `Space` pause · `+/-` tốc độ · `R` reset · `ESC` thoát
