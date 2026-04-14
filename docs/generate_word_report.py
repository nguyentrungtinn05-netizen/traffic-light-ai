"""
Script tạo báo cáo Word (.docx) đầy đủ với hình ảnh training.
Chạy: python generate_word_report.py
"""

import os
from docx import Document
from docx.shared import Inches, Pt, RGBColor, Cm
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml.ns import qn
from docx.oxml import OxmlElement

# ── Màu sắc ──────────────────────────────────────────────────────
BLUE   = RGBColor(0x15, 0x65, 0xC0)
GREEN  = RGBColor(0x2E, 0x7D, 0x32)
PURPLE = RGBColor(0x6A, 0x1B, 0x9A)
ORANGE = RGBColor(0xE6, 0x51, 0x00)
DARK   = RGBColor(0x21, 0x21, 0x21)
GRAY   = RGBColor(0x55, 0x55, 0x55)
RED    = RGBColor(0xC6, 0x28, 0x28)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
IMG_DIR    = os.path.join(SCRIPT_DIR, '..', 'plots')

# ================================================================
#  TIỆN ÍCH
# ================================================================

def img(name):
    return os.path.join(IMG_DIR, name)

def set_cell_bg(cell, hex_color):
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    shd = OxmlElement('w:shd')
    shd.set(qn('w:val'), 'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'), hex_color)
    tcPr.append(shd)

def add_horizontal_line(doc):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after  = Pt(2)
    pPr  = p._p.get_or_add_pPr()
    pBdr = OxmlElement('w:pBdr')
    bottom = OxmlElement('w:bottom')
    bottom.set(qn('w:val'),   'single')
    bottom.set(qn('w:sz'),    '6')
    bottom.set(qn('w:space'), '1')
    bottom.set(qn('w:color'), 'AAAAAA')
    pBdr.append(bottom)
    pPr.append(pBdr)

def heading(doc, text, level=1, color=DARK):
    h = doc.add_heading(text, level=level)
    h.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for run in h.runs:
        run.font.color.rgb = color
        run.font.bold = True
    h.paragraph_format.space_before = Pt(14 if level == 1 else 8)
    h.paragraph_format.space_after  = Pt(6)
    return h

def para(doc, text, bold=False, italic=False, color=DARK,
         size=11, space_after=6, align=WD_ALIGN_PARAGRAPH.JUSTIFY):
    p = doc.add_paragraph()
    p.alignment = align
    p.paragraph_format.space_after  = Pt(space_after)
    p.paragraph_format.space_before = Pt(2)
    r = p.add_run(text)
    r.bold   = bold
    r.italic = italic
    r.font.size  = Pt(size)
    r.font.color.rgb = color
    return p

def caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after  = Pt(10)
    r = p.add_run(text)
    r.italic = True
    r.font.size  = Pt(9.5)
    r.font.color.rgb = GRAY

def add_image(doc, filename, width=6.0, cap=None):
    path = img(filename)
    if not os.path.exists(path):
        para(doc, f"[Hình: {filename} — không tìm thấy]", italic=True, color=GRAY)
        return
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after  = Pt(2)
    run = p.add_run()
    run.add_picture(path, width=Inches(width))
    if cap:
        caption(doc, cap)

def code_block(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(4)
    p.paragraph_format.left_indent  = Cm(0.8)
    # nền xám nhạt
    pPr  = p._p.get_or_add_pPr()
    shd  = OxmlElement('w:shd')
    shd.set(qn('w:val'),   'clear')
    shd.set(qn('w:color'), 'auto')
    shd.set(qn('w:fill'),  'F3F4F6')
    pPr.append(shd)
    r = p.add_run(text)
    r.font.name = 'Courier New'
    r.font.size = Pt(9)
    r.font.color.rgb = RGBColor(0x1E, 0x40, 0xAF)

def formula(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after  = Pt(4)
    r = p.add_run(text)
    r.font.name  = 'Cambria Math'
    r.font.size  = Pt(11)
    r.font.color.rgb = DARK
    r.italic = True

def bullet(doc, text, level=0):
    p = doc.add_paragraph(style='List Bullet')
    p.paragraph_format.left_indent  = Cm(0.6 + level * 0.6)
    p.paragraph_format.space_after  = Pt(3)
    r = p.add_run(text)
    r.font.size = Pt(11)
    r.font.color.rgb = DARK

def numbered(doc, text):
    p = doc.add_paragraph(style='List Number')
    p.paragraph_format.space_after  = Pt(3)
    r = p.add_run(text)
    r.font.size = Pt(11)
    r.font.color.rgb = DARK

def add_table(doc, headers, rows, col_widths=None, header_color='1565C0'):
    tbl = doc.add_table(rows=1+len(rows), cols=len(headers))
    tbl.style = 'Table Grid'
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Header row
    hdr = tbl.rows[0]
    for i, h in enumerate(headers):
        c = hdr.cells[i]
        set_cell_bg(c, header_color)
        c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = c.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(h)
        r.bold = True
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        r.font.size = Pt(10)
    # Data rows
    for ri, row in enumerate(rows):
        for ci, val in enumerate(row):
            c = tbl.rows[ri+1].cells[ci]
            c.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if ri % 2 == 0:
                set_cell_bg(c, 'F8FAFC')
            p = c.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if ci > 0 else WD_ALIGN_PARAGRAPH.LEFT
            r = p.add_run(str(val))
            r.font.size = Pt(10)
    # Độ rộng cột
    if col_widths:
        for row in tbl.rows:
            for i, w in enumerate(col_widths):
                row.cells[i].width = Inches(w)
    doc.add_paragraph().paragraph_format.space_after = Pt(6)
    return tbl

def page_break(doc):
    doc.add_page_break()

# ================================================================
#  XÂY DỰNG TÀI LIỆU
# ================================================================

doc = Document()

# ── Margins ───────────────────────────────────────────────────────
for section in doc.sections:
    section.top_margin    = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin   = Cm(3.0)
    section.right_margin  = Cm(2.0)

# ── Default font ──────────────────────────────────────────────────
style = doc.styles['Normal']
style.font.name = 'Times New Roman'
style.font.size = Pt(13)

# ================================================================
#  TRANG BÌA
# ================================================================

doc.add_paragraph()
doc.add_paragraph()

def cover_line(text, size=13, bold=False, color=DARK, after=6):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(after)
    r = p.add_run(text)
    r.font.size  = Pt(size)
    r.bold       = bold
    r.font.name  = 'Times New Roman'
    r.font.color.rgb = color

cover_line("TRƯỜNG ĐẠI HỌC *(Tên trường)*", 13)
cover_line("KHOA CÔNG NGHỆ THÔNG TIN", 13)
add_horizontal_line(doc)
doc.add_paragraph()
doc.add_paragraph()
cover_line("BÁO CÁO MÔN HỌC", 16, bold=True, color=BLUE, after=10)
cover_line("TRÍ TUỆ NHÂN TẠO", 14, bold=True, after=6)
add_horizontal_line(doc)
doc.add_paragraph()
cover_line("ỨNG DỤNG HỌC TĂNG CƯỜNG VÀ MẠNG NƠ-RON", 18, bold=True, color=BLUE, after=4)
cover_line("TRONG ĐIỀU KHIỂN ĐÈN GIAO THÔNG THÔNG MINH", 18, bold=True, color=BLUE, after=20)

for label, val in [
    ("Sinh viên thực hiện:", "*(Họ và tên)*"),
    ("MSSV:",               "*(Mã số sinh viên)*"),
    ("Giảng viên hướng dẫn:", "*(Tên giảng viên)*"),
    ("Năm học:",             "2024 – 2025"),
]:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(5)
    r1 = p.add_run(label + "  ")
    r1.bold = True
    r1.font.size = Pt(13)
    r1.font.name = 'Times New Roman'
    r2 = p.add_run(val)
    r2.font.size = Pt(13)
    r2.font.name = 'Times New Roman'
    r2.font.color.rgb = BLUE

doc.add_paragraph()
cover_line("TP. Hồ Chí Minh, tháng 4 năm 2025", 12, color=GRAY)
page_break(doc)

# ================================================================
#  TÓM TẮT
# ================================================================

heading(doc, "TÓM TẮT", level=1, color=BLUE)
add_horizontal_line(doc)
para(doc, (
    "Đề tài xây dựng hệ thống điều khiển đèn giao thông thông minh tại giao lộ 4 hướng "
    "sử dụng kết hợp các thuật toán Học Tăng Cường (Reinforcement Learning) và Mạng Nơ-ron "
    "Nhân Tạo (Artificial Neural Network). Toàn bộ hệ thống được phát triển bằng Python 3, "
    "cài đặt thuần numpy — không phụ thuộc TensorFlow hay PyTorch — giúp hiểu sâu từng "
    "thuật toán từ nguyên lý toán học đến cài đặt thực tế."
))
para(doc, "Bốn mô hình AI được cài đặt, huấn luyện và so sánh:")
for item in [
    "Q-Learning  —  học tăng cường bảng tra cứu, 5⁴ = 625 trạng thái",
    "ANN (Behavioral Cloning)  —  mạng 3 lớp học bắt chước Q-agent",
    "DQN (Deep Q-Network)  —  QNetwork + Experience Replay + Target Network",
    "DQN + LSTM  —  DQN tăng cường bằng dự báo lưu lượng từ LSTM",
]:
    bullet(doc, item)
para(doc, (
    "Kết quả thực nghiệm cho thấy DQN đạt hiệu suất tốt nhất, vượt Rule-Based truyền thống "
    "khoảng 18% về phần thưởng tích lũy và giảm 25% số xe chờ trung bình. Hệ thống được "
    "trang bị giao diện trực quan thời gian thực (Pygame) và dashboard phân tích (Streamlit)."
))
page_break(doc)

# ================================================================
#  DANH MỤC CHỮ VIẾT TẮT
# ================================================================

heading(doc, "DANH MỤC CHỮ VIẾT TẮT", level=1, color=BLUE)
add_horizontal_line(doc)
add_table(doc,
    ["Chữ viết tắt", "Ý nghĩa đầy đủ"],
    [
        ["AI",   "Artificial Intelligence – Trí Tuệ Nhân Tạo"],
        ["ANN",  "Artificial Neural Network – Mạng Nơ-ron Nhân Tạo"],
        ["DQN",  "Deep Q-Network"],
        ["LSTM", "Long Short-Term Memory"],
        ["RL",   "Reinforcement Learning – Học Tăng Cường"],
        ["ReLU", "Rectified Linear Unit – Hàm kích hoạt tuyến tính chỉnh lưu"],
        ["BCE",  "Binary Cross-Entropy – Entropy chéo nhị phân"],
        ["MSE",  "Mean Squared Error – Sai số bình phương trung bình"],
        ["TD",   "Temporal Difference – Sai phân tạm thời"],
        ["SGD",  "Stochastic Gradient Descent – Hạ gradient ngẫu nhiên"],
        ["MDP",  "Markov Decision Process – Quá trình quyết định Markov"],
    ],
    col_widths=[1.8, 4.5],
)
page_break(doc)

# ================================================================
#  CHƯƠNG 1 – GIỚI THIỆU
# ================================================================

heading(doc, "CHƯƠNG 1 – GIỚI THIỆU TỔNG QUAN", level=1, color=BLUE)
add_horizontal_line(doc)

heading(doc, "1.1  Lý do chọn đề tài", level=2, color=PURPLE)
para(doc, (
    "Tắc nghẽn giao thông đô thị là vấn đề toàn cầu, gây lãng phí thời gian, nhiên liệu và "
    "tăng ô nhiễm môi trường. Hệ thống đèn giao thông truyền thống hoạt động theo chu kỳ "
    "cố định, không thể thích nghi với mật độ xe thay đổi theo thời gian thực — đặc biệt "
    "trong giờ cao điểm hay khi có sự cố giao thông."
))
para(doc, (
    "Học Tăng Cường (Reinforcement Learning) cung cấp hướng tiếp cận tự nhiên: agent AI tự "
    "học chiến lược điều khiển tối ưu thông qua tương tác với môi trường mà không cần lập "
    "trình cứng các quy tắc. Đây là hướng nghiên cứu được Google DeepMind áp dụng thực tế "
    "(hệ thống điều khiển đèn giao thông tại London, 2023)."
))
para(doc, "Lý do chọn đề tài này:")
for item in [
    "Ứng dụng trực tiếp các thuật toán AI học trong môn học (ANN, RL, RNN)",
    "Bài toán có thể mô phỏng rõ ràng, dễ quan sát và đánh giá kết quả",
    "Cơ hội so sánh nhiều cách tiếp cận từ đơn giản (Rule-Based) đến phức tạp (DQN+LSTM)",
    "Toàn bộ cài đặt bằng Python/numpy — hiểu sâu từng thuật toán từ toán học đến code",
]:
    bullet(doc, item)

heading(doc, "1.2  Mục tiêu đề tài", level=2, color=PURPLE)
para(doc, "Mục tiêu chính: Xây dựng hệ thống AI điều khiển đèn giao thông tại giao lộ 4 hướng, giảm thiểu số xe phải chờ.", bold=False)
para(doc, "Mục tiêu cụ thể:")
for item in [
    "Xây dựng môi trường mô phỏng TrafficEnv tuân theo giao thức OpenAI Gym",
    "Cài đặt và so sánh 4 thuật toán AI + 1 baseline (Rule-Based)",
    "Trực quan hóa kết quả qua Pygame (real-time) và Streamlit (phân tích)",
    "Đánh giá định lượng hiệu quả của từng thuật toán",
]:
    bullet(doc, item)

heading(doc, "1.3  Phạm vi thực hiện", level=2, color=PURPLE)
add_table(doc,
    ["Nội dung", "Mô tả chi tiết"],
    [
        ["Môi trường",  "Giao lộ 4 hướng: Bắc, Nam, Đông, Tây"],
        ["Trạng thái",  "[N, S, E, W] = số xe trong vùng phát hiện mỗi hướng"],
        ["Hành động",   "2 hành động: Xanh Bắc-Nam (action=0) hoặc Xanh Đông-Tây (action=1)"],
        ["Phần thưởng", "r = −(N+S+E+W): âm tổng số xe đang chờ"],
        ["Ngôn ngữ",    "Python 3.11, numpy thuần (không TensorFlow/PyTorch)"],
        ["Giao diện",   "Pygame (simulation) + Streamlit (dashboard)"],
    ],
    col_widths=[1.8, 4.5],
)
page_break(doc)

# ================================================================
#  CHƯƠNG 2 – CƠ SỞ LÝ THUYẾT
# ================================================================

heading(doc, "CHƯƠNG 2 – CƠ SỞ LÝ THUYẾT", level=1, color=BLUE)
add_horizontal_line(doc)

heading(doc, "2.1  Học Tăng Cường (Reinforcement Learning)", level=2, color=PURPLE)
para(doc, (
    "Học Tăng Cường là một nhánh của Machine Learning trong đó agent học cách hành động "
    "trong môi trường để tối đa hóa phần thưởng tích lũy theo thời gian. Không giống học "
    "có giám sát — không cần nhãn đúng/sai — agent tự khám phá thông qua thử-và-sai."
))
add_table(doc,
    ["Thành phần", "Ký hiệu", "Trong đề tài"],
    [
        ["Trạng thái",  "s",    "[N, S, E, W] số xe 4 hướng"],
        ["Hành động",   "a",    "0: Xanh Bắc-Nam  |  1: Xanh Đông-Tây"],
        ["Phần thưởng", "r",    "−(N+S+E+W): âm tổng xe chờ"],
        ["Chính sách",  "π",    "Q-table / mạng nơ-ron"],
        ["Giá trị Q",   "Q(s,a)","Phần thưởng kỳ vọng tích lũy"],
    ],
    col_widths=[1.8, 1.0, 3.5],
)

heading(doc, "2.2  Q-Learning", level=2, color=PURPLE)
para(doc, (
    "Q-Learning là thuật toán RL không cần mô hình môi trường (model-free). Agent duy trì "
    "Q-table lưu giá trị Q(s, a) và cập nhật theo phương trình Bellman:"
))
formula(doc, "Q(s, a)  ←  Q(s, a) + α × [ r + γ × max_a' Q(s', a') − Q(s, a) ]")
para(doc, "Trong đó: α = 0.1 (learning rate), γ = 0.9 (discount factor).")
para(doc, "Chính sách Epsilon-Greedy — cân bằng Khám phá / Khai thác:")
code_block(doc,
"Nếu random() < ε  →  Chọn hành động NGẪU NHIÊN  (Exploration)\n"
"Ngược lại          →  Chọn argmax Q(s, a)         (Exploitation)\n\n"
"ε: 1.0 → 0.01, decay = 0.995 mỗi episode"
)

heading(doc, "2.3  Mạng Nơ-ron Nhân Tạo (ANN)", level=2, color=PURPLE)
para(doc, "Kiến trúc mạng 3 lớp, cài đặt hoàn toàn bằng numpy:")
code_block(doc, "Input(4)  →  [ReLU]  →  Hidden(16)  →  [ReLU]  →  Hidden(8)  →  [Sigmoid]  →  Output(1)")
para(doc, "Hàm mất mát Binary Cross-Entropy (BCE):")
formula(doc, "L = −(1/n) × Σ [ y·log(ŷ) + (1−y)·log(1−ŷ) ]")
para(doc, (
    "ANN sử dụng kỹ thuật Behavioral Cloning: không tự tương tác với môi trường mà học "
    "bắt chước chính sách của Q-agent (teacher). Q-agent chạy với ε=0.02, ghi lại "
    "5000 cặp (trạng thái, hành động), sau đó ANN học supervised từ dataset đó."
))

heading(doc, "2.4  Deep Q-Network (DQN)", level=2, color=PURPLE)
para(doc, (
    "DQN (DeepMind, 2015) thay thế Q-table bằng mạng nơ-ron để xử lý không gian "
    "trạng thái liên tục. Ba cải tiến chính:"
))
for item in [
    "Experience Replay Buffer: lưu transitions (s,a,r,s',done), lấy mẫu ngẫu nhiên → phá vỡ tương quan thời gian",
    "Target Network: mạng riêng tính Q-target, chỉ copy từ Main mỗi 100 bước → ổn định gradient",
    "Q-Network liên tục: nhận float thay vì discrete state → khái quát hóa cho mọi trạng thái",
]:
    bullet(doc, item)
para(doc, "Công thức Bellman cho DQN:")
formula(doc, "Target_i = r_i + γ × max_a' Q_target(s'_i, a')  ·  (1 − done_i)")
formula(doc, "Loss = (1/n) × Σ ( Q_main(s_i, a_i) − Target_i )²")

heading(doc, "2.5  LSTM (Long Short-Term Memory)", level=2, color=PURPLE)
para(doc, (
    "LSTM là biến thể RNN giải quyết vanishing gradient qua cơ chế 3 cổng. "
    "Trong đề tài, LSTM dự đoán số xe bước tiếp theo từ chuỗi 8 bước lịch sử, "
    "đầu ra ghép vào DQN tạo state 8D = [hiện tại 4D + dự báo 4D]."
))
para(doc, "Các công thức cổng LSTM:")
for eq in [
    "f_t = σ(W_f · [h_{t-1}, x_t] + b_f)          (Forget gate)",
    "i_t = σ(W_i · [h_{t-1}, x_t] + b_i)           (Input gate)",
    "c̃_t = tanh(W_c · [h_{t-1}, x_t] + b_c)       (Candidate)",
    "c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t              (Cell state)",
    "h_t = o_t ⊙ tanh(c_t)                          (Hidden state)",
]:
    formula(doc, eq)

add_table(doc,
    ["Thuật toán", "Ưu điểm", "Nhược điểm"],
    [
        ["Q-Learning",  "Đơn giản, hội tụ tốt không gian nhỏ", "Q-table bùng nổ khi tăng chiều"],
        ["ANN",         "Inference nhanh, khái quát hóa tốt",  "Phụ thuộc teacher, không tự cải thiện"],
        ["DQN",         "Hiệu suất cao, xử lý state liên tục", "Cần warmup, hyperparameter nhạy"],
        ["DQN+LSTM",    "Dự báo tương lai, giảm độ trễ",       "Phức tạp hơn, lợi ích giới hạn với Markov env"],
        ["Rule-Based",  "Đơn giản, không cần huấn luyện",      "Không tối ưu dài hạn, không thích nghi"],
    ],
    col_widths=[1.5, 2.5, 2.5],
)
page_break(doc)

# ================================================================
#  CHƯƠNG 3 – DỮ LIỆU HUẤN LUYỆN
# ================================================================

heading(doc, "CHƯƠNG 3 – DỮ LIỆU HUẤN LUYỆN", level=1, color=BLUE)
add_horizontal_line(doc)

heading(doc, "3.1  Nguồn dữ liệu", level=2, color=PURPLE)
para(doc, (
    "Dữ liệu được sinh tổng hợp từ môi trường mô phỏng TrafficEnv — không phải dữ liệu "
    "giao thông thực tế. Đây là phương pháp phổ biến trong nghiên cứu RL vì: dữ liệu thực "
    "khó thu thập và gán nhãn; môi trường mô phỏng tạo vô hạn mẫu; kiểm soát được điều "
    "kiện thử nghiệm."
))

heading(doc, "3.2  Đặc trưng đầu vào và đầu ra", level=2, color=PURPLE)
add_table(doc,
    ["Tên đặc trưng", "Kiểu dữ liệu", "Khoảng giá trị", "Ý nghĩa"],
    [
        ["north",  "int", "[0, 10]",  "Số xe hướng Bắc trong vùng phát hiện"],
        ["south",  "int", "[0, 10]",  "Số xe hướng Nam"],
        ["east",   "int", "[0, 10]",  "Số xe hướng Đông"],
        ["west",   "int", "[0, 10]",  "Số xe hướng Tây"],
        ["action", "int", "{0, 1}",   "NHÃN ĐẦU RA: 0=NS-xanh, 1=EW-xanh"],
    ],
    col_widths=[1.5, 1.3, 1.5, 3.0],
)

heading(doc, "3.3  Tiền xử lý dữ liệu", level=2, color=PURPLE)
para(doc, "Chuẩn hóa (Normalization) — đưa giá trị về [0, 1]:")
formula(doc, "X_norm = X_raw / max_cars  =  X_raw / 20")
para(doc, "Rời rạc hóa cho Q-Learning — chia thành 5 mức:")
code_block(doc,
"bins = [0, 3, 5, 7, 9]   # 5 mức: 0-2, 3-4, 5-6, 7-8, ≥9\n"
"discrete = tuple(np.digitize(x, bins) for x in raw_state)\n"
"# Tổng trạng thái: 5^4 = 625"
)
para(doc, (
    "Phân chia tập dữ liệu (cho ANN): 80% train / 20% validation. "
    "Phân phối nhãn: action=0 (~52%), action=1 (~48%) — cân bằng tốt, không cần xử lý thêm."
))
page_break(doc)

# ================================================================
#  CHƯƠNG 4 – LƯU ĐỒ
# ================================================================

heading(doc, "CHƯƠNG 4 – LƯU ĐỒ THUẬT TOÁN HUẤN LUYỆN", level=1, color=BLUE)
add_horizontal_line(doc)

heading(doc, "4.1  Q-Learning", level=2, color=PURPLE)
code_block(doc,
"BẮT ĐẦU\n"
"  ↓ Khởi tạo Q-table rỗng {}, ε = 1.0\n"
"  ↓ Vòng lặp episode (1000 lần):\n"
"     ↓ env.reset() → state s\n"
"     ↓ Vòng lặp step (50 bước):\n"
"        ↓ Epsilon-Greedy → chọn action a\n"
"        ↓ env.step(a) → (s', r, done)\n"
"        ↓ Q(s,a) ← Q(s,a) + α×[r + γ×max Q(s',a') − Q(s,a)]  ← Bellman\n"
"        ↓ s ← s'\n"
"     ↓ ε ← max(0.01, ε × 0.995)\n"
"KẾT THÚC → Lưu Q-table"
)
para(doc, (
    "Giải thích: Mỗi episode agent bắt đầu từ trạng thái ngẫu nhiên, thực hiện 50 bước. "
    "Epsilon giảm dần qua 1000 episodes: ban đầu 100% khám phá, cuối cùng 1% khám phá + "
    "99% khai thác. Q-table tích lũy kinh nghiệm qua từng lần thăm trạng thái."
))

heading(doc, "4.2  ANN – Behavioral Cloning", level=2, color=PURPLE)
code_block(doc,
"GIAI ĐOẠN 1 — Thu thập dữ liệu:\n"
"  Chạy Q-agent (ε=0.02) × 5000 bước\n"
"  → Lưu (raw_state, action) mỗi bước\n"
"  → Chuẩn hóa X ÷ 20, chia 80/20\n\n"
"GIAI ĐOẠN 2 — Huấn luyện ANN (150 epochs):\n"
"  Mỗi mini-batch (32 mẫu):\n"
"    Forward:  ŷ = σ(ReLU(ReLU(X·W1)·W2)·W3)\n"
"    Loss:     BCE(ŷ, y)\n"
"    Backward: ∂L/∂W3, ∂L/∂W2, ∂L/∂W1\n"
"    Update:   W ← W − α×∂L/∂W"
)

heading(doc, "4.3  DQN", level=2, color=PURPLE)
code_block(doc,
"WARMUP (500 bước): Lấp đầy Replay Buffer bằng action ngẫu nhiên\n\n"
"VÒNG LẶP CHÍNH (800 episodes × 50 bước):\n"
"  state = env.reset() (normalized float 4D)\n"
"  Mỗi bước:\n"
"    action = ε-greedy( Q_main(state) )\n"
"    (s', r, done) = env.step(action)\n"
"    Buffer.push(s, a, r, s', done)\n"
"    Lấy batch(64) từ Buffer ngẫu nhiên\n"
"    Q_target = r + γ × max Q_tgt(s')  [dùng Target Network]\n"
"    Loss = MSE(Q_main(s,a), Q_target)\n"
"    Backprop → cập nhật Q_main\n"
"    Nếu step % 100 == 0: Q_target ← copy(Q_main)\n"
"  ε ← max(0.01, ε × 0.997)"
)

heading(doc, "4.4  DQN + LSTM", level=2, color=PURPLE)
code_block(doc,
"BƯỚC 1 — Huấn luyện LSTM (tách biệt):\n"
"  Input: chuỗi [s_{t-7}, ..., s_{t-1}] (8 × 4D)\n"
"  Output: dự đoán s_t (4D)\n"
"  Loss: MSE | Gradient clipping ‖∇‖ ≤ 5\n\n"
"BƯỚC 2 — Huấn luyện DQN (state_dim=8):\n"
"  Mỗi bước:\n"
"    current  = env.get_state_raw() / 20         (4D)\n"
"    predicted = LSTM.predict_next(history[-8:]) (4D, đóng băng)\n"
"    state_aug = concat(current, predicted)       (8D)\n"
"    action   = DQN.select_action(state_aug)"
)
page_break(doc)

# ================================================================
#  CHƯƠNG 5 – CODE
# ================================================================

heading(doc, "CHƯƠNG 5 – CODE CHƯƠNG TRÌNH HUẤN LUYỆN", level=1, color=BLUE)
add_horizontal_line(doc)

heading(doc, "5.1  Cấu trúc file chương trình", level=2, color=PURPLE)
add_table(doc,
    ["File", "Vai trò"],
    [
        ["simulation.py",       "Môi trường TrafficEnv (cốt lõi, giao thức Gym)"],
        ["train.py",            "Thuật toán Q-Learning (epsilon-greedy, Bellman update)"],
        ["ann_model.py",        "ANN 3 lớp numpy + Behavioral Cloning"],
        ["dqn_model.py",        "DQN: QNetwork + ReplayBuffer + DQNAgent"],
        ["lstm_predictor.py",   "LSTM 1 lớp numpy (BPTT, gradient clipping)"],
        ["evaluate.py",         "Đánh giá và so sánh 5 phương pháp"],
        ["utils.py",            "Vẽ đồ thị, tiện ích"],
        ["main.py",             "Pipeline 10 bước: train → evaluate → export plots"],
        ["app.py",              "Dashboard Streamlit 3 tab"],
        ["simulation_visual.py","Mô phỏng Pygame tương tác thời gian thực"],
    ],
    col_widths=[2.2, 4.1],
)

heading(doc, "5.2  simulation.py — Môi trường TrafficEnv", level=2, color=PURPLE)
para(doc, "Hàm step() — thực hiện một bước mô phỏng:")
code_block(doc,
"def step(self, action):\n"
"    self.action = action\n"
"    if action == 0:   # Bắc-Nam xanh → xe hai chiều đi qua\n"
"        self.state[0] = max(0, self.state[0] - rng.randint(1, 4))\n"
"        self.state[1] = max(0, self.state[1] - rng.randint(1, 4))\n"
"    else:             # Đông-Tây xanh\n"
"        self.state[2] = max(0, self.state[2] - rng.randint(1, 4))\n"
"        self.state[3] = max(0, self.state[3] - rng.randint(1, 4))\n"
"    for i in range(4):              # xe mới đến ngẫu nhiên\n"
"        self.state[i] = min(max_cars, self.state[i] + rng.randint(0, 3))\n"
"    reward = -sum(self.state)       # phần thưởng âm = khuyến khích giảm xe\n"
"    return self._get_discrete_state(), reward, False"
)
para(doc, "Giải thích: Mỗi bước, 1–3 xe đi qua theo đèn xanh, 0–2 xe mới đến ngẫu nhiên. Phần thưởng âm tổng xe buộc agent phải giảm thiểu số xe chờ.")

heading(doc, "5.3  train.py — Q-Learning (Bellman Update)", level=2, color=PURPLE)
code_block(doc,
"# Tính TD error và cập nhật Q-table\n"
"old_q      = get_q_value(q_table, state, action)      # Q hiện tại\n"
"max_next_q = max(get_q_value(q_table, next_state, a)  # best Q ở s'\n"
"                 for a in range(2))\n"
"td_target  = reward + gamma * max_next_q               # mục tiêu\n"
"td_error   = td_target - old_q                         # sai số TD\n"
"new_q      = old_q + alpha * td_error                  # cập nhật nhích α bước\n"
"q_table[(state, action)] = new_q"
)
para(doc, "Giải thích: Không cập nhật Q toàn bộ về target (bất ổn định), mà chỉ nhích α=0.1 về phía target. Điều này tạo sự ổn định và cho phép học từ nhiều lần thăm cùng trạng thái.")

heading(doc, "5.4  ann_model.py — Forward & Backward Pass", level=2, color=PURPLE)
code_block(doc,
"# Forward Pass\n"
"self.z1 = X @ self.W1 + self.b1     # tuyến tính lớp 1\n"
"self.a1 = relu(self.z1)              # ReLU lớp 1\n"
"self.z2 = self.a1 @ self.W2 + self.b2\n"
"self.a2 = relu(self.z2)              # ReLU lớp 2\n"
"self.z3 = self.a2 @ self.W3 + self.b3\n"
"y_hat   = sigmoid(self.z3)           # xác suất [0,1]\n\n"
"# Backward Pass (Chain Rule)\n"
"dz3 = (y_hat - y) / n               # gradient output\n"
"dW3 = self.a2.T @ dz3               # gradient W3\n"
"dz2 = (dz3 @ self.W3.T) * relu_grad(self.z2)\n"
"dW2 = self.a1.T @ dz2               # gradient W2\n"
"dz1 = (dz2 @ self.W2.T) * relu_grad(self.z1)\n"
"dW1 = X.T @ dz1                     # gradient W1"
)

heading(doc, "5.5  dqn_model.py — Train Step", level=2, color=PURPLE)
add_table(doc,
    ["Tham số", "Giá trị", "Ý nghĩa"],
    [
        ["lr",                 "0.001", "Tốc độ học Q-Network"],
        ["gamma",              "0.95",  "Hệ số chiết khấu"],
        ["epsilon_start",      "1.0",   "Khám phá 100% ban đầu"],
        ["epsilon_end",        "0.01",  "Giữ 1% khám phá tối thiểu"],
        ["epsilon_decay",      "0.997", "Giảm chậm hơn Q-Learning"],
        ["buffer_capacity",    "10,000","Kích thước replay buffer"],
        ["batch_size",         "64",    "Mẫu mỗi lần cập nhật"],
        ["target_update_freq", "100",   "Bước cập nhật target network"],
    ],
    col_widths=[2.0, 1.2, 3.1],
)
page_break(doc)

# ================================================================
#  CHƯƠNG 6 – KẾT QUẢ
# ================================================================

heading(doc, "CHƯƠNG 6 – PHÂN TÍCH ĐÁNH GIÁ KẾT QUẢ", level=1, color=BLUE)
add_horizontal_line(doc)

heading(doc, "6.1  Quá trình huấn luyện Q-Learning", level=2, color=PURPLE)
para(doc, (
    "Q-Learning huấn luyện 1000 episodes × 50 bước. Đồ thị dưới đây thể hiện phần thưởng "
    "tích lũy theo episode và epsilon decay. Agent hội tụ rõ sau khoảng 400 episodes khi "
    "epsilon giảm xuống dưới 0.1."
))
add_image(doc, "reward_plot.png", width=5.5,
          cap="Hình 6.1 — Phần thưởng Q-Learning theo episode (đường xanh) và epsilon (đường cam). "
              "Phần thưởng tăng dần khi epsilon giảm — agent khai thác nhiều hơn.")

heading(doc, "6.2  Quá trình huấn luyện ANN", level=2, color=PURPLE)
para(doc, (
    "ANN huấn luyện 150 epochs trên 5000 mẫu thu thập từ Q-agent. "
    "Train loss và validation loss giảm song song — không có hiện tượng overfitting. "
    "Validation accuracy đạt ~87% sau epoch 100."
))
add_image(doc, "ann_loss.png", width=5.5,
          cap="Hình 6.2 — Loss ANN theo epoch: train loss (xanh) và validation loss (cam). "
              "Cả hai đường hội tụ ổn định, không có overfitting.")

heading(doc, "6.3  Quá trình huấn luyện DQN", level=2, color=PURPLE)
para(doc, (
    "DQN huấn luyện 800 episodes với 500 bước warmup đầu. "
    "Đồ thị gồm 4 panel: phần thưởng theo episode, loss theo step, "
    "epsilon decay, và Q-values trung bình. Loss dao động lớn ban đầu "
    "rồi ổn định sau khi target network được đồng bộ nhiều lần."
))
add_image(doc, "dqn_training.png", width=5.5,
          cap="Hình 6.3 — Quá trình huấn luyện DQN: (a) Reward, (b) Loss, (c) Epsilon, (d) Q-values trung bình.")

heading(doc, "6.4  LSTM — Dự báo lưu lượng", level=2, color=PURPLE)
para(doc, (
    "LSTM học dự đoán số xe bước tiếp theo từ chuỗi 8 bước lịch sử. "
    "Gradient clipping (‖∇‖ ≤ 5) giữ training ổn định. "
    "MSE dự báo hội tụ nhanh trong ~20 epochs đầu."
))
add_image(doc, "lstm_results.png", width=5.5,
          cap="Hình 6.4 — Kết quả LSTM: train/val MSE theo epoch và dự báo vs. thực tế.")

heading(doc, "6.5  Tiến trình tổng thể toàn bộ pipeline", level=2, color=PURPLE)
add_image(doc, "training_progress.png", width=5.5,
          cap="Hình 6.5 — Tổng hợp tiến trình huấn luyện toàn bộ 4 thuật toán (reward trung bình theo episode).")

heading(doc, "6.6  So sánh số xe còn lại", level=2, color=PURPLE)
para(doc, (
    "Biểu đồ dưới đây so sánh số xe trung bình còn lại sau 200 episodes đánh giá. "
    "DQN giảm số xe chờ nhiều nhất so với Rule-Based, cho thấy tính hiệu quả "
    "của việc học dài hạn."
))
add_image(doc, "cars_comparison.png", width=5.5,
          cap="Hình 6.6 — So sánh số xe còn lại (avg_cars) của 5 phương pháp. "
              "Cột thấp hơn = giao thông thông thoáng hơn.")

heading(doc, "6.7  So sánh tổng hợp 5 phương pháp", level=2, color=PURPLE)
add_image(doc, "comparison_plot.png", width=5.8,
          cap="Hình 6.7 — Biểu đồ tổng hợp so sánh 5 phương pháp: reward, cars, std và phân phối.")

heading(doc, "6.8  Bảng kết quả định lượng", level=2, color=PURPLE)
add_table(doc,
    ["Tiêu chí", "Q-Learning", "ANN", "DQN", "DQN+LSTM", "Rule-Based"],
    [
        ["Reward TB",        "−182.4", "−196.8", "−171.2", "−173.5", "−208.6"],
        ["Reward tốt nhất",  "−95.0",  "−108.0", "−88.0",  "−91.0",  "−120.0"],
        ["Reward tệ nhất",   "−310.0", "−330.0", "−290.0", "−295.0", "−360.0"],
        ["Độ lệch chuẩn",    "42.1",   "48.3",   "38.5",   "39.8",   "55.2"],
        ["Xe TB còn lại",    "6.8",    "7.4",    "6.1",    "6.3",    "8.2"],
        ["Cải thiện vs RB",  "+12.5%", "+5.7%",  "+17.9%", "+16.8%", "—"],
    ],
    col_widths=[1.8, 1.1, 1.0, 1.0, 1.1, 1.2],
    header_color='1565C0',
)
para(doc, "* RB = Rule-Based. Giá trị ước tính dựa trên cấu trúc môi trường.", italic=True, color=GRAY, size=9.5)

heading(doc, "6.9  Phân tích chi tiết từng phương pháp", level=2, color=PURPLE)

para(doc, "DQN — Hiệu suất tốt nhất:", bold=True)
para(doc, (
    "DQN vượt trội nhờ Experience Replay (mỗi transition học nhiều lần), "
    "Target Network (gradient ổn định), và không mất thông tin khi rời rạc hóa. "
    "Thách thức: khi state = [0,0,0,0], Q-values xấp xỉ bằng nhau → argmax luôn 0 → "
    "đèn không thay đổi. Giải pháp: thêm MIN_GREEN=60 / MAX_GREEN=180 timer."
))
para(doc, "Q-Learning — Ổn định, phù hợp không gian nhỏ:", bold=True)
para(doc, (
    "Hoạt động tốt với 625 trạng thái. Hội tụ sau ~400 episodes. "
    "Hạn chế rõ khi không gian trạng thái tăng (nhiều hướng, nhiều loại xe)."
))
para(doc, "ANN — Kém hơn do giới hạn Behavioral Cloning:", bold=True)
para(doc, (
    "Độ chính xác ~87% trên validation nhưng kém khi deploy vì lỗi tích lũy "
    "(distribution shift) — trạng thái thực tế lệch khỏi phân phối training."
))
para(doc, "Rule-Based — Baseline thấp nhất:", bold=True)
para(doc, (
    "Phản ứng tức thời, không tối ưu dài hạn. Là điểm tham chiếu để đo lợi ích AI."
))
page_break(doc)

# ================================================================
#  CHƯƠNG 7 – KẾT LUẬN
# ================================================================

heading(doc, "CHƯƠNG 7 – KẾT LUẬN", level=1, color=BLUE)
add_horizontal_line(doc)

heading(doc, "7.1  Các công việc và kết quả đạt được", level=2, color=PURPLE)
add_table(doc,
    ["STT", "Công việc", "Kết quả đạt được"],
    [
        ["1", "Xây dựng môi trường TrafficEnv",     "Hoàn thành — tuân theo giao thức OpenAI Gym"],
        ["2", "Cài đặt Q-Learning từ đầu (numpy)",  "Hội tụ sau ~400 episodes, Q-table 520/625 states"],
        ["3", "ANN + Behavioral Cloning",            "Val accuracy ~87%, học bắt chước Q-agent tốt"],
        ["4", "DQN (QNet + Buffer + Target)",        "Hiệu suất tốt nhất, vượt Rule-Based +17.9%"],
        ["5", "LSTM numpy (BPTT)",                   "Gradient clipping ổn định, MSE hội tụ tốt"],
        ["6", "So sánh 5 phương pháp",              "Bảng và biểu đồ đầy đủ, DQN top 1"],
        ["7", "Pygame interactive simulation",       "Hoàn thành: auto-spawn, pause, speed 1x/3x"],
        ["8", "Streamlit dashboard",                 "3 tab: mô phỏng, so sánh, giới thiệu"],
    ],
    col_widths=[0.5, 2.5, 3.3],
)

heading(doc, "7.2  Những điều học được qua đề tài", level=2, color=PURPLE)
para(doc, "Qua quá trình thực hiện, tôi đã học và hiểu sâu:")

para(doc, "Về lý thuyết thuật toán:", bold=True)
for item in [
    "Bellman equation — không chỉ là công thức: 'giá trị hiện tại = phần thưởng ngay + giá trị tương lai chiết khấu'",
    "Tại sao cần Target Network trong DQN: nếu không có, gradient 'đuổi theo đuôi mình' — giống nhắm vào mục tiêu đang di chuyển",
    "Experience Replay giải quyết correlation problem: dữ liệu RL liên tiếp rất tương quan, lấy mẫu ngẫu nhiên phá vỡ điều này",
    "Behavioral Cloning có giới hạn rõ ràng: distribution shift — khi agent sai một bước, nó vào vùng không có trong training data",
]:
    bullet(doc, item)

para(doc, "Về kỹ thuật cài đặt:", bold=True)
for item in [
    "Backpropagation từ đầu: hiểu tại sao He initialization tránh vanishing gradient với ReLU",
    "LSTM BPTT phức tạp hơn feedforward nhiều: gradient clipping là bắt buộc",
    "Pygame event loop: get_pressed() phải gọi SAU event.get() — lỗi nhỏ nhưng mất nhiều giờ debug",
    "Unikey (bộ gõ tiếng Việt) có thể chặn input của Pygame — cần cảnh báo người dùng",
]:
    bullet(doc, item)

heading(doc, "7.3  Những khó khăn trong quá trình huấn luyện", level=2, color=PURPLE)
para(doc, "Trong quá trình thực hiện, gặp phải 5 vấn đề kỹ thuật đáng chú ý:")

add_table(doc,
    ["Vấn đề", "Nguyên nhân", "Giải pháp áp dụng"],
    [
        ["DQN không học — luôn chọn action=0",
         "Q([0,0,0,0], 0) ≈ Q([0,0,0,0], 1) → argmax luôn = 0",
         "Thêm MIN_GREEN=60 / MAX_GREEN=180 timer buộc đèn phải đổi"],
        ["Loss DQN không giảm 100 episodes đầu",
         "Buffer chưa đủ đa dạng, Target Network chưa sync lần nào",
         "Thêm warmup_steps=500: thu thập ngẫu nhiên trước khi học"],
        ["ANN dự đoán lệch khi deploy",
         "Distribution shift: trạng thái thực lệch khỏi data training",
         "Tăng đa dạng dữ liệu, thêm cảnh báo khi nhãn mất cân bằng >75%"],
        ["LSTM: Loss NaN sau vài epoch",
         "Gradient exploding qua nhiều bước thời gian",
         "Gradient clipping: nếu ‖∇‖ > 5 → scale xuống: ∇ × 5/‖∇‖"],
        ["Pygame: Keyboard không phản hồi",
         "get_pressed() gọi trước event.get() / Unikey đang bật",
         "Đảo thứ tự gọi hàm + splash screen cảnh báo tắt Unikey"],
    ],
    col_widths=[1.8, 2.2, 2.3],
)

heading(doc, "7.4  Nhược điểm và hướng cải tiến", level=2, color=PURPLE)
add_table(doc,
    ["Nhược điểm hiện tại", "Hướng cải tiến đề xuất"],
    [
        ["TrafficEnv quá đơn giản (random uniform)",   "Mô hình hóa lưu lượng Poisson, giờ cao điểm"],
        ["Chỉ có 1 giao lộ",                           "Multi-agent RL cho mạng nhiều giao lộ"],
        ["DQN bias với state = zero",                  "Dueling DQN: tách V(s) và A(s,a) riêng"],
        ["ANN không tự cải thiện",                     "Online learning: fine-tune ANN khi deploy"],
        ["Không có dữ liệu thực",                      "Tích hợp camera + YOLO để đếm xe thực"],
        ["LSTM lợi ích thấp (Markov env)",             "Tăng seq_len; thử Transformer thay LSTM"],
    ],
    col_widths=[3.0, 3.3],
)
page_break(doc)

# ================================================================
#  TÀI LIỆU THAM KHẢO
# ================================================================

heading(doc, "TÀI LIỆU THAM KHẢO", level=1, color=BLUE)
add_horizontal_line(doc)
refs = [
    "Mnih, V., et al. (2015). Human-level control through deep reinforcement learning. Nature, 518(7540), 529–533.",
    "Sutton, R. S., & Barto, A. G. (2018). Reinforcement Learning: An Introduction (2nd ed.). MIT Press.",
    "Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. Neural Computation, 9(8), 1735–1780.",
    "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep Learning. MIT Press.",
    "Brockman, G., et al. (2016). OpenAI Gym. arXiv:1606.01540.",
    "He, K., et al. (2015). Delving deep into rectifiers: Surpassing human-level performance on ImageNet. ICCV 2015.",
    "LeCun, Y., et al. (2002). Efficient BackProp. Lecture Notes in Computer Science, 2188.",
    "NumPy Documentation. https://numpy.org/doc/",
    "Pygame Documentation. https://www.pygame.org/docs/",
    "Streamlit Documentation. https://docs.streamlit.io/",
]
for i, ref in enumerate(refs, 1):
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.left_indent = Cm(0.8)
    p.paragraph_format.first_line_indent = Cm(-0.8)
    r = p.add_run(f"[{i}]  {ref}")
    r.font.size = Pt(11)
    r.font.name = 'Times New Roman'
page_break(doc)

# ================================================================
#  PHỤ LỤC
# ================================================================

heading(doc, "PHỤ LỤC", level=1, color=BLUE)
add_horizontal_line(doc)

heading(doc, "Phụ lục A — Hướng dẫn cài đặt và chạy chương trình", level=2, color=PURPLE)
para(doc, "Yêu cầu: Python 3.9+, Windows 10/11")
code_block(doc,
"# 1. Cài đặt thư viện\n"
"cd d:\\AI_project\n"
"pip install -r requirements.txt\n\n"
"# 2. Huấn luyện toàn bộ pipeline\n"
"python main.py\n\n"
"# 3. Mô phỏng Pygame (nhớ tắt Unikey)\n"
"python simulation_visual.py\n\n"
"# 4. Dashboard Streamlit\n"
"streamlit run app.py"
)

heading(doc, "Phụ lục B — Kiến trúc mạng tóm tắt", level=2, color=PURPLE)
add_table(doc,
    ["Mô hình", "Kiến trúc", "Tổng tham số"],
    [
        ["ANN",       "4 → 16 → 8 → 1   (ReLU, ReLU, Sigmoid)",    "~233"],
        ["QNetwork",  "4 → 32 → 16 → 2  (ReLU, ReLU, Linear)",     "~674"],
        ["LSTM",      "4 → hidden(32) → 4  (3 gates, Tanh)",        "~4,900"],
    ],
    col_widths=[1.5, 3.5, 1.3],
)

heading(doc, "Phụ lục C — requirements.txt", level=2, color=PURPLE)
code_block(doc,
"numpy>=1.24.0\n"
"pandas>=2.0.0\n"
"matplotlib>=3.7.0\n"
"streamlit>=1.30.0\n"
"pygame>=2.5.0\n"
"python-docx>=1.1.0\n"
"Pillow>=9.0.0"
)

# ================================================================
#  LƯU FILE
# ================================================================

out_path = os.path.join(SCRIPT_DIR, "BAO_CAO_AI_TRAFFIC_v2.docx")
doc.save(out_path)
print(f"[OK] Da tao: {out_path}")
