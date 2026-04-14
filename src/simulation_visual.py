"""
=============================================================
FILE: simulation_visual.py  (standalone — no src/ dependency)
MÔ TẢ: Pygame interactive traffic simulation — DQN AI control

TÍNH NĂNG:
  - DQN / Rule-Based switcher realtime (phím 1/2)
  - Hiển thị Q-values khi DQN đang chạy
  - Biểu đồ throughput live (sparkline)
  - Xe cứu thương ưu tiên (phím E)
  - Giờ cao điểm tự động (rush hour cycle)
  - Bảng so sánh DQN vs Rule-Based (phím C)
  - Hiệu ứng âm thanh sinh động

CÁCH CHẠY:
  python simulation_visual.py  |  hoặc double-click run_pygame.bat

ĐIỀU KHIỂN:
  W/S/A/D=Spawn  T=Auto  E=Emergency  1/2=DQN/Rule
  Space=Pause  +/-=Speed  C=Compare  R=Reset  ESC=Quit
=============================================================
"""

import sys
import os
import math
import pickle
import random
from collections import deque

import numpy as np
import pygame

# ================================================================
#  DQN STUBS — để pickle.load hoạt động không cần src/
# ================================================================

class QNetwork:
    """Stub — hỗ trợ cả Standard và Dueling architecture."""
    @staticmethod
    def _relu(x): return np.maximum(0.0, x)

    def forward(self, X):
        if hasattr(self, "Wv"):
            # Dueling: Shared → Value + Advantage → Q
            hs = self._relu(X @ self.W[0] + self.b[0])
            hv = self._relu(hs @ self.Wv[0] + self.bv[0])
            V  = hv @ self.Wv[1] + self.bv[1]
            ha = self._relu(hs @ self.Wa[0] + self.ba[0])
            A  = ha @ self.Wa[1] + self.ba[1]
            return V + A - A.mean(axis=1, keepdims=True)
        # Standard: sequential layers
        h = X
        for i in range(len(self.W)):
            z = h @ self.W[i] + self.b[i]
            h = self._relu(z) if i < len(self.W) - 1 else z
        return h

    def predict(self, state):
        return self.forward(state.reshape(1, -1)).flatten()

    def copy_weights_from(self, _): pass


class ReplayBuffer:
    """Stub — inference only."""
    def __len__(self): return 0


class DQNAgent:
    """Stub — inference only."""
    def select_action(self, state):
        q = self.q_net.predict(np.array(state, dtype=float))
        return int(np.argmax(q))


# ================================================================
#  TẢI DQN MODEL
# ================================================================

# Inject stubs vào sys.modules TRƯỚC khi pickle.load
# → pickle sẽ dùng stub thay vì import dqn_model thật
import types as _types
_fake = _types.ModuleType("dqn_model")
_fake.QNetwork     = QNetwork
_fake.ReplayBuffer = ReplayBuffer
_fake.DQNAgent     = DQNAgent
sys.modules["dqn_model"] = _fake


def _load_dqn():
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, "models", "dqn_agent.pkl")
    try:
        with open(path, "rb") as f:
            agent = pickle.load(f)
        agent.epsilon = 0.0
        print(f"[DQN] Loaded: {path}")
        return agent
    except FileNotFoundError:
        print("[DQN] Not found — Rule-Based fallback")
        return None
    except Exception as e:
        print(f"[DQN] Load error: {e} — Rule-Based fallback")
        return None

DQN = _load_dqn()


# ================================================================
#  HẰNG SỐ
# ================================================================

WIDTH, HEIGHT  = 960, 720
FPS            = 60
ROAD_W         = 90
MAX_CARS_NORM  = 20
AI_INTERVAL    = 90
SPAWN_COOLDOWN = 20

# Rush hour
RUSH_NORMAL = 600   # frames bình thường
RUSH_PEAK   = 300   # frames giờ cao điểm

# Throughput sparkline
CHART_SAMPLE  = 45
CHART_HISTORY = 80

CX, CY = 480, 360
IL = CX - ROAD_W // 2
IR = CX + ROAD_W // 2
IT = CY - ROAD_W // 2
IB = CY + ROAD_W // 2

LANE  = {"north": CX-20, "south": CX+20, "east": CY-20, "west": CY+20}
SPAWN = {
    "north": (LANE["north"], -30),
    "south": (LANE["south"], HEIGHT+30),
    "east":  (WIDTH+30, LANE["east"]),
    "west":  (-30, LANE["west"]),
}
STOP = {"north": IT-4, "south": IB+4, "east": IR+4, "west": IL-4}

_CM = 65
ZONES = {
    "north": pygame.Rect(IL, _CM,    ROAD_W, IT-_CM),
    "south": pygame.Rect(IL, IB,     ROAD_W, HEIGHT-IB-_CM),
    "east":  pygame.Rect(IR, IT,     WIDTH-IR-_CM, ROAD_W),
    "west":  pygame.Rect(_CM, IT,    IL-_CM, ROAD_W),
}

C = {
    "bg":        (10,  12,  22),
    "road":      (30,  32,  50),
    "inter":     (40,  42,  62),
    "lane":      (70,  72,  95),
    "stopline":  (180, 45,  45),
    "green":     (0,   225, 110),
    "red":       (255, 25,  65),
    "yellow":    (255, 210, 0),
    "text":      (210, 215, 240),
    "dim":       (105, 110, 145),
    "panel":     (16,  18,  30),
    "border":    (55,  58,  90),
    "north":     (72,  202, 255),
    "south":     (100, 240, 170),
    "east":      (255, 180, 70),
    "west":      (210, 135, 255),
    "emergency": (255, 60,  60),
    "rush":      (255, 140, 0),
}
DIR_C = {d: C[d] for d in ("north", "south", "east", "west")}

# ================================================================
#  TURN ROUTING TABLE
#  Defines the path each car takes through the intersection.
#
#  Entry: (source_direction, target) → (pivot, exit_dx, exit_dy)
#
#  LEFT  TURN: wide arc — passes through intersection CENTER (CX,CY)
#  RIGHT TURN: tight arc — hugs the entry corner of intersection
#  STRAIGHT  : no pivot, continue same direction
#
#  Pivots are waypoints the car steers toward before switching to
#  the (exit_dx, exit_dy) velocity after the pivot is reached.
# ================================================================

# Right-turn corner pivots (tight — near entry corner)
_RT_NW = (IL + 10, IT + 12)   # (445, 327) — NW corner  N→W  E→N
_RT_NE = (IR - 10, IT + 12)   # (515, 327) — NE corner  S→E  W→N
_RT_SE = (IR - 10, IB - 12)   # (515, 393) — SE corner  S→W wrong; actually S→E
_RT_SW = (IL + 10, IB - 12)   # (445, 393) — SW corner  W→S

# Left-turn pivot: all left turns pass through intersection center
_LT = (CX, CY)                # (480, 360) — center

TURN_DATA = {
    # North cars travel SOUTH  (dy=+1, lane x≈CX-22=458)
    ("north", "straight"): (None,   0, +1),
    ("north", "left"):     (_LT,   +1,  0),   # turns east  (wide, crosses center)
    ("north", "right"):    (_RT_NW,-1,  0),   # turns west  (tight, NW corner)

    # South cars travel NORTH  (dy=-1, lane x≈CX+22=502)
    ("south", "straight"): (None,   0, -1),
    ("south", "left"):     (_LT,   -1,  0),   # turns west  (wide, crosses center)
    ("south", "right"):    (_RT_SE,+1,  0),   # turns east  (tight, SE corner)

    # East  cars travel WEST   (dx=-1, lane y≈CY-22=338)
    ("east",  "straight"): (None,  -1,  0),
    ("east",  "left"):     (_LT,   0,  +1),   # turns south (wide, crosses center)
    ("east",  "right"):    (_RT_NE, 0, -1),   # turns north (tight, NE corner)

    # West  cars travel EAST   (dx=+1, lane y≈CY+22=382)
    ("west",  "straight"): (None,  +1,  0),
    ("west",  "left"):     (_LT,   0,  -1),   # turns north (wide, crosses center)
    ("west",  "right"):    (_RT_SW, 0, +1),   # turns south (tight, SW corner)
}


# ================================================================
#  CLASS: SoundManager
# ================================================================

class SoundManager:
    def __init__(self):
        self.enabled = False
        self.sounds: dict = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(44100, -16, 2, 512)
            self.sounds["light"]  = self._tone([880, 660], [55, 55], [0.17, 0.11])
            self.sounds["spawn"]  = self._tone([320], [30], [0.06])
            self.sounds["rush"]   = self._tone([523, 659, 784, 1047], [90]*4, [0.18]*4)
            self.sounds["emerg"]  = self._siren(920, 660, 320, 0.26)
            self.enabled = True
        except Exception as ex:
            print(f"[Sound] Disabled: {ex}")

    def _tone(self, freqs, durations_ms, vols, sr=44100):
        chunks = []
        for f, ms, v in zip(freqs, durations_ms, vols):
            n = int(sr * ms / 1000)
            t = np.linspace(0, ms/1000, n, endpoint=False)
            wave = np.sin(2*np.pi*f*t) * v * 32767
            env  = np.linspace(1.0, 0.0, n) ** 1.5
            chunks.append((wave * env).astype(np.int16))
        arr    = np.concatenate(chunks)
        stereo = np.column_stack([arr, arr])
        return pygame.sndarray.make_sound(stereo)

    def _siren(self, f_hi, f_lo, ms_each, vol, sr=44100):
        n = int(sr * ms_each / 1000)
        chunks = []
        for f in (f_hi, f_lo):
            t    = np.linspace(0, ms_each/1000, n, endpoint=False)
            wave = np.sin(2*np.pi*f*t) * vol * 32767
            env  = np.ones(n)
            ramp = n // 8
            env[:ramp]  = np.linspace(0, 1, ramp)
            env[-ramp:] = np.linspace(1, 0, ramp)
            chunks.append((wave * env).astype(np.int16))
        arr    = np.concatenate(chunks)
        stereo = np.column_stack([arr, arr])
        return pygame.sndarray.make_sound(stereo)

    def play(self, name: str, loops: int = 0) -> None:
        if self.enabled and name in self.sounds:
            self.sounds[name].play(loops=loops)

    def stop(self, name: str) -> None:
        if self.enabled and name in self.sounds:
            self.sounds[name].stop()


# ================================================================
#  CLASS: Car  — 3-zone state machine
#
#  ZONE 1 (APPROACH)     : obeys traffic light, maintains safe gap
#  ZONE 2 (INTERSECTION) : committed — ignores light, follows path
#  ZONE 3 (EXIT)         : past intersection — drives to screen edge
#
#  Zone transitions:
#    1 → 2 : car CENTER crosses the stop line  (dist_to_stop < 0)
#    2 → 3 : automatic (has_crossed stays True; path just continues)
# ================================================================

class Car:
    W     = 10    # car width  px  (perpendicular to motion)
    L     = 20    # car length px  (along direction of motion)
    SPEED = 2.6   # px / frame (base speed)
    GAP   = 30    # minimum center-to-center gap in approach queue
    _uid  = 0

    def __init__(self, direction: str, emergency: bool = False):
        Car._uid     += 1
        self.uid      = Car._uid
        self.direction = direction
        self.x        = float(SPAWN[direction][0])
        self.y        = float(SPAWN[direction][1])
        self.is_emergency = emergency
        self.color    = C["emergency"] if emergency else DIR_C[direction]
        self.remove   = False
        self._flash   = 0

        boost      = 1.5 if emergency else 1.0
        self.speed = (self.SPEED + random.uniform(-0.3, 0.3)) * boost

        # ── Initial movement vector ──────────────────────────────
        _v0 = {"north": (0, +1), "south": (0, -1),
                "east":  (-1, 0), "west":  (+1, 0)}
        self._move_dx, self._move_dy = _v0[direction]

        # ── Zone / path state ────────────────────────────────────
        # has_crossed = False  → ZONE 1: obey light + safe gap
        # has_crossed = True   → ZONE 2/3: free movement on path
        self.has_crossed = False

        # Turn target chosen once at spawn
        self.target = random.choices(
            ["straight", "left", "right"],
            weights=[0.60, 0.25, 0.15]
        )[0]

        # Pivot waypoint inside intersection (None when not turning
        # or after pivot is reached)
        self._pivot = None

        # Visual orientation — updated when a turn completes so the
        # car rect and windshield face the new direction of travel
        self._vis_dir = direction

    # ── Signed distance to stop line ────────────────────────────
    # Positive  = still approaching
    # Zero      = car center exactly at stop line
    # Negative  = car center has crossed the stop line
    def dist_to_stop(self) -> float:
        if self.direction == "north": return STOP["north"] - self.y
        if self.direction == "south": return self.y - STOP["south"]
        if self.direction == "east":  return self.x - STOP["east"]
        if self.direction == "west":  return STOP["west"] - self.x
        return 0.0

    def off_screen(self) -> bool:
        return (self.x < -65 or self.x > WIDTH + 65 or
                self.y < -65 or self.y > HEIGHT + 65)

    # ── Turn setup (called once when car crosses stop line) ──────
    def _setup_turn(self) -> None:
        """Look up pivot and exit velocity from TURN_DATA."""
        pivot, new_dx, new_dy = TURN_DATA.get(
            (self.direction, self.target),
            (None, self._move_dx, self._move_dy)
        )
        self._pivot   = pivot
        self._move_dx = new_dx
        self._move_dy = new_dy
        # If straight, vis_dir stays unchanged; updated on pivot clear.

    # ── Main update (state machine) ──────────────────────────────
    def update(self, light: "TrafficLight", all_cars: list) -> None:
        # Emergency vehicles: drive straight through, ignore everything
        if self.is_emergency:
            self.x += self._move_dx * self.speed
            self.y += self._move_dy * self.speed
            if self.off_screen():
                self.remove = True
            return

        # ── Zone 1 → 2 transition ────────────────────────────────
        # Once car center passes the stop line, it commits to the
        # intersection and will NEVER stop for the light again.
        if not self.has_crossed and self.dist_to_stop() < 0:
            self.has_crossed = True
            self._setup_turn()

        # ── ZONE 2 / 3: inside or past intersection ───────────────
        if self.has_crossed:
            self._move_through_intersection()
            if self.off_screen():
                self.remove = True
            return

        # ── ZONE 1: approaching — obey light + safe gap ───────────
        has_green = light.is_green_for(self.direction)
        d         = self.dist_to_stop()   # positive = still approaching

        # Hard stop at stop line when red or yellow.
        # Threshold = car's own speed so we never overshoot.
        if not has_green and d <= self.speed:
            return

        # Safe-gap: stop if the car directly ahead is too close.
        # Only approach-zone cars are measured (has_crossed ones
        # are in the intersection and must not block the queue).
        gap = self._gap_ahead(all_cars)
        if gap < self.GAP:
            return

        # Determine effective speed this frame ─────────────────────
        spd = self.speed

        # Smooth deceleration when braking for a red light
        if not has_green and d < 50:
            spd = self.speed * max(d / 50.0, 0.15)

        # Smooth deceleration when catching up to queued car
        if gap < self.GAP * 1.8:
            queue_frac = (gap - self.GAP) / (self.GAP * 0.8)
            spd = min(spd, self.speed * max(queue_frac, 0.15))

        self.x += self._move_dx * spd
        self.y += self._move_dy * spd
        if self.off_screen():
            self.remove = True

    # ── Movement through intersection ────────────────────────────
    def _move_through_intersection(self) -> None:
        """
        Steer car through its turn path.
        Phase A: car moves toward _pivot waypoint (turning arc).
        Phase B: _pivot is None → car drives freely in new direction.
        """
        if self._pivot is not None:
            px, py = self._pivot
            dist   = math.hypot(px - self.x, py - self.y)
            if dist <= self.speed + 0.5:
                # Snap to pivot; from here car follows exit velocity
                self.x = float(px)
                self.y = float(py)
                self._pivot = None
                self._sync_vis_dir()
            else:
                # Steer toward pivot at constant speed
                ratio   = self.speed / dist
                self.x += (px - self.x) * ratio
                self.y += (py - self.y) * ratio
        else:
            self.x += self._move_dx * self.speed
            self.y += self._move_dy * self.speed

    def _sync_vis_dir(self) -> None:
        """Update visual orientation to match current movement vector."""
        if   self._move_dy > 0: self._vis_dir = "north"
        elif self._move_dy < 0: self._vis_dir = "south"
        elif self._move_dx < 0: self._vis_dir = "east"
        else:                   self._vis_dir = "west"

    # ── Safe-gap calculation ─────────────────────────────────────
    def _gap_ahead(self, all_cars: list) -> float:
        """
        Center-to-center distance to the nearest car ahead in the
        SAME approach lane.  Cars that have already crossed the stop
        line are excluded — they must not stall the approach queue.
        """
        best = math.inf
        for o in all_cars:
            if o.uid == self.uid:            continue
            if o.direction != self.direction: continue
            if o.has_crossed:                continue  # ← KEY: ignore in-intersection cars
            if   self.direction == "north" and o.y > self.y:
                best = min(best, o.y - self.y)
            elif self.direction == "south" and o.y < self.y:
                best = min(best, self.y - o.y)
            elif self.direction == "east"  and o.x < self.x:
                best = min(best, self.x - o.x)
            elif self.direction == "west"  and o.x > self.x:
                best = min(best, o.x - self.x)
        return best

    # ── Draw ─────────────────────────────────────────────────────
    def draw(self, surf: pygame.Surface) -> None:
        ix, iy   = int(self.x), int(self.y)
        vd       = self._vis_dir            # orientation may change after turn
        vertical = vd in ("north", "south")
        w, h     = (self.W, self.L) if vertical else (self.L, self.W)
        rx, ry   = ix - w // 2, iy - h // 2

        if self.is_emergency:
            self._flash = (self._flash + 1) % 20
            flash_on  = self._flash < 10
            body_col  = (255, 255, 255) if flash_on else C["emergency"]
            cross_col = C["emergency"]  if flash_on else (255, 255, 255)
            gs = pygame.Surface((w + 10, h + 10), pygame.SRCALPHA)
            pygame.draw.rect(gs, (255, 60, 60, 55), (0, 0, w+10, h+10), border_radius=5)
            surf.blit(gs, (rx - 5, ry - 5))
            pygame.draw.rect(surf, body_col,      (rx, ry, w, h), border_radius=3)
            pygame.draw.rect(surf, (255, 50, 50), (rx, ry, w, h), 2, border_radius=3)
            mx, my = rx + w // 2, ry + h // 2
            pygame.draw.line(surf, cross_col, (mx-4, my), (mx+4, my), 2)
            pygame.draw.line(surf, cross_col, (mx, my-4), (mx, my+4), 2)
        else:
            rc, gc, bc = self.color
            # Glow halo
            gs = pygame.Surface((w + 8, h + 8), pygame.SRCALPHA)
            pygame.draw.rect(gs, (rc, gc, bc, 40), (0, 0, w+8, h+8), border_radius=5)
            surf.blit(gs, (rx - 4, ry - 4))
            # Car body
            pygame.draw.rect(surf, self.color,      (rx, ry, w, h), border_radius=3)
            pygame.draw.rect(surf, (200, 210, 240), (rx, ry, w, h), 1, border_radius=3)
            # Windshield strip at the FRONT face of the car
            #   north (going down)  → front = bottom edge
            #   south (going up)    → front = top edge
            #   east  (going left)  → front = left edge
            #   west  (going right) → front = right edge
            lc = (min(rc+70,255), min(gc+70,255), min(bc+70,255))
            if   vd == "north": ws = (rx+1, ry+h-7, w-2, 5)
            elif vd == "south": ws = (rx+1, ry+2,   w-2, 5)
            elif vd == "east":  ws = (rx+2, ry+1,   5, h-2)
            else:               ws = (rx+w-7, ry+1, 5, h-2)
            pygame.draw.rect(surf, lc, ws, border_radius=1)


# ================================================================
#  CLASS: TrafficLight
# ================================================================

class TrafficLight:
    MIN_GREEN  = 60
    MAX_GREEN  = 180
    YELLOW_DUR = 50   # ~0.8s tại 60fps

    # Pha đèn
    NS_GREEN  = 0
    NS_YELLOW = 1
    EW_GREEN  = 2
    EW_YELLOW = 3

    def __init__(self):
        self.phase        = self.NS_GREEN
        self.timer        = 0
        self.hold_timer   = 0
        self.yellow_timer = 0
        self.step_n       = 0

    # ── Trạng thái tiện ích ──────────────────────────────────────
    @property
    def ns_green(self)  -> bool: return self.phase == self.NS_GREEN
    @property
    def ew_green(self)  -> bool: return self.phase == self.EW_GREEN
    @property
    def ns_yellow(self) -> bool: return self.phase == self.NS_YELLOW
    @property
    def ew_yellow(self) -> bool: return self.phase == self.EW_YELLOW
    @property
    def in_yellow(self) -> bool: return self.phase in (self.NS_YELLOW, self.EW_YELLOW)

    def is_green_for(self, direction: str) -> bool:
        if direction in ("north","south"): return self.ns_green
        return self.ew_green

    def is_yellow_for(self, direction: str) -> bool:
        if direction in ("north","south"): return self.ns_yellow
        return self.ew_yellow

    # ── Chuyển sang pha vàng ─────────────────────────────────────
    def _start_yellow(self, short: bool = False) -> None:
        dur = self.YELLOW_DUR // 2 if short else self.YELLOW_DUR
        if self.phase == self.NS_GREEN:
            self.phase = self.NS_YELLOW
        elif self.phase == self.EW_GREEN:
            self.phase = self.EW_YELLOW
        self.yellow_timer = dur
        self.hold_timer   = 0

    # ── Update ───────────────────────────────────────────────────
    def update(self, state: list, algo_mode: str, dqn_agent,
               emergency_dir=None) -> bool:
        """Returns True nếu pha vừa đổi."""
        prev = self.phase

        # ── Đang trong pha vàng: đếm ngược rồi chuyển ──────────
        if self.in_yellow:
            self.yellow_timer -= 1
            if self.yellow_timer <= 0:
                self.phase      = self.EW_GREEN if self.phase == self.NS_YELLOW \
                                  else self.NS_GREEN
                self.hold_timer = 0
            return self.phase != prev

        # ── Pha xanh bình thường ─────────────────────────────────
        self.timer      += 1
        self.hold_timer += 1

        # Ưu tiên xe cứu thương (chuyển vàng nhanh)
        if emergency_dir is not None:
            needed = self.NS_GREEN if emergency_dir in ("north","south") \
                     else self.EW_GREEN
            if self.phase != needed:
                self._start_yellow(short=True)
            return self.phase != prev

        if self.timer < AI_INTERVAL:
            return False

        if self.hold_timer >= self.MAX_GREEN:
            self._start_yellow()
            self.timer  = 0
            self.step_n += 1
            return self.phase != prev

        if self.hold_timer < self.MIN_GREEN:
            self.timer = 0
            return False

        self.timer  = 0
        self.step_n += 1

        if algo_mode == "dqn" and dqn_agent is not None:
            # Xây state cho DQN — hỗ trợ cả 4D (model cũ) và 5D (model mới)
            # 5D: [n/max, s/max, e/max, w/max, current_phase]
            #   current_phase: 0.0 = NS đang xanh, 1.0 = EW đang xanh
            s_base = np.array(state, dtype=float) / MAX_CARS_NORM
            expected_dim = dqn_agent.q_net.W[0].shape[0]
            if expected_dim >= 5:
                current_phase = 0.0 if self.ns_green else 1.0
                s = np.append(s_base, current_phase)
            else:
                s = s_base   # backward compat với model cũ 4D
            new_action = int(dqn_agent.select_action(s))
        else:
            new_action = 0 if (state[0]+state[1]) >= (state[2]+state[3]) else 1

        # new_action 0 = NS green, 1 = EW green
        want_ns = (new_action == 0)
        if want_ns != self.ns_green:
            self._start_yellow()

        return self.phase != prev

    # ── Vẽ 4 cột đèn (3 bóng: đỏ / vàng / xanh) ────────────────
    def draw_lights(self, surf: pygame.Surface) -> None:
        DIM_R = (75, 12, 12)
        DIM_Y = (75, 60,  0)
        DIM_G = (10, 60, 30)

        poles = [
            (IL-38, IT-85, "ns"), (IR+18, IB+15, "ns"),
            (IR+18, IT-85, "ew"), (IL-38, IB+15, "ew"),
        ]
        PW, PH, R = 22, 66, 8

        for px, py, kind in poles:
            is_ns = (kind == "ns")
            green  = (is_ns and self.ns_green)  or (not is_ns and self.ew_green)
            yellow = (is_ns and self.ns_yellow) or (not is_ns and self.ew_yellow)
            red    = not green and not yellow

            rc = C["red"]    if red    else DIM_R
            yc = C["yellow"] if yellow else DIM_Y
            gc = C["green"]  if green  else DIM_G

            # Vỏ cột
            pygame.draw.rect(surf, (20,20,35), (px, py, PW, PH), border_radius=5)
            pygame.draw.rect(surf, (55,55,80), (px, py, PW, PH), 1, border_radius=5)

            cx = px + PW//2
            pygame.draw.circle(surf, rc, (cx, py+12), R)   # đỏ
            pygame.draw.circle(surf, yc, (cx, py+33), R)   # vàng
            pygame.draw.circle(surf, gc, (cx, py+54), R)   # xanh

            # Hào quang bóng đang sáng
            if red:    ac, ay = rc, py+12
            elif yellow: ac, ay = yc, py+33
            else:        ac, ay = gc, py+54
            glow = pygame.Surface((R*5, R*5), pygame.SRCALPHA)
            pygame.draw.circle(glow, (*ac, 70), (R*2, R*2), R*2)
            surf.blit(glow, (cx-R*2, ay-R*2))

    # ── Thanh đếm ngược ──────────────────────────────────────────
    def draw_timer_bar(self, surf: pygame.Surface, x, y, w) -> None:
        if self.in_yellow:
            pct = self.yellow_timer / self.YELLOW_DUR
            col = C["yellow"]
        else:
            pct = min(self.timer / AI_INTERVAL, 1.0)
            col = C["green"] if pct < 0.6 else C["yellow"] if pct < 0.85 else C["red"]
        pygame.draw.rect(surf, (35,37,58), (x, y, w, 12), border_radius=5)
        if pct > 0:
            pygame.draw.rect(surf, col, (x, y, int(w*pct), 12), border_radius=5)
        pygame.draw.rect(surf, (70,73,100), (x, y, w, 12), 1, border_radius=5)


# ================================================================
#  CLASS: Simulation
# ================================================================

class Simulation:
    AUTO_SPAWN_INTERVAL = 45
    SPEED_LEVELS        = [1, 2, 3]

    def __init__(self):
        pygame.init()
        pygame.display.set_caption(
            "Traffic Light AI  |  1/2=Algo  W/S/A/D=Spawn  T=Auto  "
            "E=Emergency  Space=Pause  +/-=Speed  C=Compare  R=Reset  ESC=Quit"
        )
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock  = pygame.time.Clock()
        self._load_fonts()
        self.snd    = SoundManager()

        self.algo_mode    = "dqn" if DQN else "rule"
        self.show_splash  = True
        self.show_compare = False
        self.algo_stats   = {
            "dqn":  {"throughput": 0, "frames": 0},
            "rule": {"throughput": 0, "frames": 0},
        }
        self.tp_history: deque = deque(maxlen=CHART_HISTORY)
        self._tp_last         = 0
        self._tp_sample_frame = 0

        self._reset_state()
        print("Traffic Light AI — ready.")
        print("Controls: 1/2=Algo  W/S/A/D=Spawn  T=Auto  E=Emergency  "
              "Space=Pause  +/-=Speed  C=Compare  R=Reset  ESC=Quit")

    def _reset_state(self):
        self.cars             = []
        self.light            = TrafficLight()
        self.frame            = 0
        self.reward           = 0.0
        self.throughput       = 0
        self.auto_spawn       = False
        self.auto_spawn_frame = 0
        self.paused           = False
        self.speed_idx        = 0
        self.last_spawn: dict = {}
        self.rush_hour        = False
        self.rush_timer       = 0
        self.cam_surf = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)

    # ── Fonts ────────────────────────────────────────────────────

    def _load_fonts(self) -> None:
        f = None
        for name in ("Consolas","Courier New","Lucida Console","DejaVu Sans Mono","monospace"):
            try:
                pygame.font.SysFont(name, 13)
                f = name; break
            except Exception:
                continue
        self.f_sm    = pygame.font.SysFont(f, 13)
        self.f_md    = pygame.font.SysFont(f, 15, bold=True)
        self.f_lg    = pygame.font.SysFont(f, 19, bold=True)
        self.f_title = pygame.font.SysFont(f, 16, bold=True)

    # ── Spawn ────────────────────────────────────────────────────

    def try_spawn(self, direction: str, emergency: bool = False) -> bool:
        sx, sy = SPAWN[direction]
        for car in self.cars:
            if car.direction != direction: continue
            if abs(car.x-sx) < Car.GAP*1.5 and abs(car.y-sy) < Car.GAP*1.5:
                return False
        self.cars.append(Car(direction, emergency=emergency))
        if not emergency:
            self.snd.play("spawn")
        return True

    # ── State ────────────────────────────────────────────────────

    def zone_counts(self) -> list:
        """
        Count cars in each APPROACH zone only.
        Cars that have crossed the stop line (has_crossed=True) are
        inside the intersection or exiting — they must NOT be counted
        here because the AI/rule-based controller only cares about
        the queue waiting at the stop line.
        """
        cnt = {d: 0 for d in ("north","south","east","west")}
        for car in self.cars:
            if car.is_emergency: continue
            if car.has_crossed:  continue   # ignore in-intersection/exit cars
            for d, zone in ZONES.items():
                if zone.collidepoint(car.x, car.y):
                    cnt[d] += 1; break
        return [cnt["north"], cnt["south"], cnt["east"], cnt["west"]]

    def _emergency_waiting_dir(self):
        """
        Returns the direction of an emergency car that is approaching
        (ZONE 1) and blocked by a red/yellow light.
        Cars already inside the intersection (has_crossed) are ignored.
        """
        for car in self.cars:
            if not car.is_emergency:  continue
            if car.has_crossed:       continue   # already through — no action needed
            if car.dist_to_stop() < 120:
                if not self.light.is_green_for(car.direction):
                    return car.direction
        return None

    # ── Update ───────────────────────────────────────────────────

    def update(self) -> None:
        if self.paused: return

        self.frame += 1
        state = self.zone_counts()
        self.reward -= sum(state)

        # Rush hour cycle
        self.rush_timer += 1
        cycle = RUSH_PEAK if self.rush_hour else RUSH_NORMAL
        if self.rush_timer >= cycle:
            self.rush_timer = 0
            self.rush_hour  = not self.rush_hour
            if self.rush_hour:
                self.snd.play("rush")

        # Light update
        emerg_dir = self._emergency_waiting_dir()
        changed   = self.light.update(state, self.algo_mode, DQN, emerg_dir)
        if changed:
            self.snd.play("light")

        # Cars
        for car in self.cars:
            car.update(self.light, self.cars)

        before = len(self.cars)
        self.cars = [c for c in self.cars if not c.remove]
        delta = before - len(self.cars)
        self.throughput += delta
        self.algo_stats[self.algo_mode]["throughput"] += delta
        self.algo_stats[self.algo_mode]["frames"]     += 1

        # Auto-spawn — faster during rush hour
        if self.auto_spawn:
            self.auto_spawn_frame += 1
            interval = self.AUTO_SPAWN_INTERVAL // 2 if self.rush_hour \
                       else self.AUTO_SPAWN_INTERVAL
            if self.auto_spawn_frame >= interval:
                self.auto_spawn_frame = 0
                prob = 0.78 if self.rush_hour else 0.55
                for d in ("north","south","east","west"):
                    if random.random() < prob:
                        self.try_spawn(d)

        # Sparkline sample
        self._tp_sample_frame += 1
        if self._tp_sample_frame >= CHART_SAMPLE:
            self._tp_sample_frame = 0
            self.tp_history.append(self.throughput - self._tp_last)
            self._tp_last = self.throughput

    # ── Input ────────────────────────────────────────────────────

    def handle_input(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type != pygame.KEYDOWN:
                continue

            if event.key in (pygame.K_ESCAPE, pygame.K_q):
                return False
            if self.show_splash:
                self.show_splash = False
                continue

            if event.key == pygame.K_r:
                self._reset_state()
                self.tp_history.clear()
                self._tp_last = 0
                self._tp_sample_frame = 0

            if event.key == pygame.K_t:
                self.auto_spawn       = not self.auto_spawn
                self.auto_spawn_frame = 0

            if event.key == pygame.K_SPACE:
                self.paused = not self.paused

            if event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                self.speed_idx = min(self.speed_idx+1, len(self.SPEED_LEVELS)-1)
            if event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                self.speed_idx = max(self.speed_idx-1, 0)

            _map = {pygame.K_w:"north", pygame.K_s:"south",
                    pygame.K_a:"west",  pygame.K_d:"east"}
            if event.key in _map:
                d = _map[event.key]
                if self.try_spawn(d):
                    self.last_spawn[d] = self.frame

            if event.key == pygame.K_1:
                if DQN: self.algo_mode = "dqn"
                else:   print("[!] DQN model not loaded")
            if event.key == pygame.K_2:
                self.algo_mode = "rule"

            if event.key == pygame.K_e:
                d = random.choice(["north","south","east","west"])
                if self.try_spawn(d, emergency=True):
                    self.snd.play("emerg")

            if event.key == pygame.K_c:
                self.show_compare = not self.show_compare

        if not self.paused and not self.show_splash:
            keys = pygame.key.get_pressed()
            for key, direction in [(pygame.K_w,"north"),(pygame.K_s,"south"),
                                   (pygame.K_a,"west"), (pygame.K_d,"east")]:
                if keys[key]:
                    last = self.last_spawn.get(direction, -999)
                    if self.frame - last >= SPAWN_COOLDOWN:
                        if self.try_spawn(direction):
                            self.last_spawn[direction] = self.frame
        return True

    # ── Draw ─────────────────────────────────────────────────────

    def draw(self) -> None:
        self.screen.fill(C["bg"])
        self._draw_roads()
        self._draw_cam_zones()
        for car in self.cars:
            car.draw(self.screen)
        self.light.draw_lights(self.screen)
        self._draw_hud()
        if self.rush_hour:
            self._draw_rush_banner()
        if self.show_compare:
            self._draw_compare_panel()
        if self.show_splash:
            self._draw_splash()
        elif self.paused:
            self._draw_overlay("⏸  TẠM DỪNG  —  Nhấn SPACE để tiếp tục", C["yellow"])
        pygame.display.flip()

    # ── Roads ────────────────────────────────────────────────────

    def _draw_roads(self) -> None:
        pygame.draw.rect(self.screen, C["road"],  (0,  IT, WIDTH, ROAD_W))
        pygame.draw.rect(self.screen, C["road"],  (IL, 0,  ROAD_W, HEIGHT))
        pygame.draw.rect(self.screen, C["inter"], (IL, IT, ROAD_W, ROAD_W))

        lc, D, G = C["lane"], 18, 13
        for x in range(0, IL, D+G):
            pygame.draw.line(self.screen, lc, (x, CY), (min(x+D,IL), CY), 2)
        for x in range(IR, WIDTH, D+G):
            pygame.draw.line(self.screen, lc, (x, CY), (min(x+D,WIDTH), CY), 2)
        for y in range(0, IT, D+G):
            pygame.draw.line(self.screen, lc, (CX, y), (CX, min(y+D,IT)), 2)
        for y in range(IB, HEIGHT, D+G):
            pygame.draw.line(self.screen, lc, (CX, y), (CX, min(y+D,HEIGHT)), 2)

        sc = C["stopline"]
        pygame.draw.line(self.screen, sc, (IL, STOP["north"]), (CX, STOP["north"]), 2)
        pygame.draw.line(self.screen, sc, (CX, STOP["south"]), (IR, STOP["south"]), 2)
        pygame.draw.line(self.screen, sc, (STOP["east"], IT),  (STOP["east"], CY),  2)
        pygame.draw.line(self.screen, sc, (STOP["west"], CY),  (STOP["west"], IB),  2)

        self._arrow(LANE["north"], _CM+18,        "down",  C["north"])
        self._arrow(LANE["south"], HEIGHT-_CM-18,  "up",    C["south"])
        self._arrow(WIDTH-_CM-18,  LANE["east"],   "left",  C["east"])
        self._arrow(_CM+18,        LANE["west"],   "right", C["west"])

    def _arrow(self, x, y, d, color) -> None:
        s = 9
        if   d == "down":  pts = [(x,y+s),(x-s,y-s),(x+s,y-s)]
        elif d == "up":    pts = [(x,y-s),(x-s,y+s),(x+s,y+s)]
        elif d == "left":  pts = [(x-s,y),(x+s,y-s),(x+s,y+s)]
        else:              pts = [(x+s,y),(x-s,y-s),(x-s,y+s)]
        pygame.draw.polygon(self.screen, color, pts)

    def _draw_cam_zones(self) -> None:
        self.cam_surf.fill((0,0,0,0))
        for zone in ZONES.values():
            pygame.draw.rect(self.cam_surf, (0,225,110,22),  zone)
            pygame.draw.rect(self.cam_surf, (0,225,110,100), zone, 1)
        self.screen.blit(self.cam_surf, (0,0))

    # ── HUD ──────────────────────────────────────────────────────

    def _draw_hud(self) -> None:
        state = self.zone_counts()
        n, s, e, w = state

        # ── Panel trái: algo selector + xe theo hướng ─────────
        pw, ph = 215, 265
        self._panel(8, 8, pw, ph)
        self._txt(self.f_title, "Traffic Light AI", 18, 14, C["text"])

        # Algo buttons
        for i, (label, mode) in enumerate([("1 DQN","dqn"),("2 Rule-Based","rule")]):
            col    = C["green"] if self.algo_mode == mode else C["dim"]
            bx     = 18 + i * 102
            if self.algo_mode == mode:
                pygame.draw.rect(self.screen, (25,65,45), (bx-2,29,96,20), border_radius=3)
            self._txt(self.f_sm, label, bx+2, 31, col)

        y0 = 64
        for label, count, color in [
            ("▼ BẮC ", n, C["north"]), ("▲ NAM ", s, C["south"]),
            ("◄ ĐÔNG", e, C["east"]),  ("► TÂY ", w, C["west"]),
        ]:
            self._txt(self.f_sm, f"{label}: {count:2d} xe", 18, y0, color)
            bw  = pw - 28
            pct = min(count / 8.0, 1.0)
            pygame.draw.rect(self.screen, (35,38,60), (18, y0+14, bw, 5), border_radius=2)
            if pct > 0:
                pygame.draw.rect(self.screen, (*color, 200),
                                 (18, y0+14, int(bw*pct), 5), border_radius=2)
            y0 += 36

        if self.light.ns_green:    lbl, lcol = "NS XANH ↕", C["green"]
        elif self.light.ew_green:  lbl, lcol = "EW XANH ↔", C["green"]
        elif self.light.ns_yellow: lbl, lcol = "NS VÀNG ↕", C["yellow"]
        else:                      lbl, lcol = "EW VÀNG ↔", C["yellow"]
        self._txt(self.f_md, f"● {lbl}", 18, y0+4, lcol)
        self.light.draw_timer_bar(self.screen, 18, y0+25, pw-28)
        hint = "Đang chờ đèn vàng..." if self.light.in_yellow \
               else "Thời gian đến quyết định tiếp theo"
        self._txt(self.f_sm, hint, 18, y0+36, C["dim"])

        # Q-value panel below left panel
        if self.algo_mode == "dqn" and DQN is not None:
            self._draw_qvalue_panel(8, ph+16, pw)

        # ── Panel phải: stats + sparkline ─────────────────────
        pw2 = 205; ph2 = 210
        px2 = WIDTH - pw2 - 8
        self._panel(px2, 8, pw2, ph2)

        spd = self.SPEED_LEVELS[self.speed_idx]
        for i, (txt, col) in enumerate([
            (f"Tổng xe:    {len(self.cars):3d}",  C["text"]),
            (f"Trong zone:  {sum(state):3d}",      C["dim"]),
            (f"Throughput: {self.throughput:4d}",  C["green"]),
            (f"Frame:    {self.frame:6d}",          C["dim"]),
            (f"Reward: {self.reward/1000:+7.1f}k",
             C["red"] if self.reward < -5000 else C["text"]),
        ]):
            self._txt(self.f_sm, txt, px2+10, 14+i*20, col)

        y_s  = 14 + 5*20 + 2
        self._txt(self.f_sm,
                  f"Auto:{'ON ' if self.auto_spawn else 'OFF'}  Speed:{spd}x",
                  px2+10, y_s, C["green"] if self.auto_spawn else C["dim"])
        self._txt(self.f_sm,
                  "RUSH HOUR" if self.rush_hour else "Normal traffic",
                  px2+10, y_s+16,
                  C["rush"] if self.rush_hour else C["dim"])

        if self.tp_history:
            self._draw_sparkline(px2+8, y_s+34, pw2-16, 56)

        # Nhãn số xe gần giao lộ
        self._txt(self.f_md, str(n), IL+4,   IT-44, C["north"])
        self._txt(self.f_md, str(s), IR-22,  IB+30, C["south"])
        self._txt(self.f_md, str(e), IR+18,  IT+4,  C["east"])
        self._txt(self.f_md, str(w), IL-34,  IB-22, C["west"])

        # Hint bar
        hint_w = 780
        hx = (WIDTH - hint_w) // 2
        self._panel(hx, HEIGHT-38, hint_w, 30, alpha=185)
        self._txt(self.f_sm,
                  "[W/S/A/D] Spawn  [T] Auto  [E] Emergency  [1/2] DQN/Rule"
                  "  [Space] Pause  [+/-] Speed  [C] Compare  [R] Reset  [ESC] Quit",
                  hx+8, HEIGHT-28, C["dim"])

    # ── Q-Value bars ─────────────────────────────────────────────

    def _draw_qvalue_panel(self, x, y, w) -> None:
        ph = 82
        self._panel(x, y, w, ph)
        self._txt(self.f_sm, "Q-Values (DQN inference)", x+10, y+8, C["dim"])

        state  = self.zone_counts()
        s_base = np.array(state, dtype=float) / MAX_CARS_NORM
        # Hỗ trợ cả model 4D (cũ) và 5D (mới)
        expected_dim = DQN.q_net.W[0].shape[0]
        if expected_dim >= 5:
            current_phase = 0.0 if self.light.ns_green else 1.0
            s = np.append(s_base, current_phase)
        else:
            s = s_base
        try:
            q = DQN.q_net.predict(s)
        except Exception:
            return

        q_range = max(max(q) - min(q), 1e-6)
        bar_w   = w - 85

        for i, (label, qv, col) in enumerate(zip(
            ["NS ↕", "EW ↔"], q, [C["north"], C["east"]]
        )):
            by  = y + 28 + i * 26
            pct = (qv - min(q)) / q_range
            pygame.draw.rect(self.screen, (35,38,60), (x+58, by, bar_w, 16), border_radius=4)
            if pct > 0:
                active = (i==0 and (self.light.ns_green or self.light.ns_yellow)) or \
                         (i==1 and (self.light.ew_green or self.light.ew_yellow))
                fill_c = C["green"] if active else col
                pygame.draw.rect(self.screen, fill_c,
                                 (x+58, by, int(bar_w*pct), 16), border_radius=4)
            pygame.draw.rect(self.screen, C["border"], (x+58, by, bar_w, 16), 1, border_radius=4)
            self._txt(self.f_sm, label,        x+10,        by+2, col)
            self._txt(self.f_sm, f"{qv:+.2f}", x+58+bar_w+4, by+2, C["dim"])

    # ── Throughput sparkline ──────────────────────────────────────

    def _draw_sparkline(self, x, y, w, h) -> None:
        self._txt(self.f_sm, "Throughput / interval", x, y, C["dim"])
        y += 14; h -= 14
        data  = list(self.tp_history)
        max_v = max(max(data), 1)
        bw    = max(w // len(data) - 1, 1)
        for i, v in enumerate(data):
            bh = max(int(v / max_v * (h-4)), 1) if v > 0 else 0
            bx = x + i*(bw+1)
            pygame.draw.rect(self.screen, (28,30,50), (bx, y, bw, h-2), border_radius=1)
            if bh > 0:
                col = C["rush"] if self.rush_hour else C["green"]
                pygame.draw.rect(self.screen, col,
                                 (bx, y+h-2-bh, bw, bh), border_radius=1)
        self._txt(self.f_sm, f"max:{max_v}", x+w-48, y, C["dim"])

    # ── Rush hour banner ─────────────────────────────────────────

    def _draw_rush_banner(self) -> None:
        bw, bh = 290, 28
        bx = (WIDTH - bw) // 2
        by = 5
        flash = (pygame.time.get_ticks() // 400) % 2 == 0
        col   = C["rush"] if flash else (200, 100, 0)
        surf  = pygame.Surface((bw, bh), pygame.SRCALPHA)
        surf.fill((255, 100, 0, 50))
        self.screen.blit(surf, (bx, by))
        pygame.draw.rect(self.screen, col, (bx, by, bw, bh), 2, border_radius=5)
        self._txt(self.f_md, "⚡ GIỜ CAO ĐIỂM — RUSH HOUR ⚡",
                  bx+18, by+6, col)

    # ── Compare panel ────────────────────────────────────────────

    def _draw_compare_panel(self) -> None:
        pw, ph = 265, 155
        px = (WIDTH - pw) // 2
        py = HEIGHT//2 - ph//2
        self._panel(px, py, pw, ph, alpha=242)
        self._txt(self.f_title, "SO SÁNH HIỆU NĂNG", px+16, py+12, C["text"])
        pygame.draw.line(self.screen, C["border"], (px+10, py+30), (px+pw-10, py+30), 1)

        for col_x, hdr in zip([px+12, px+112, px+190],
                               ["Thuật toán", "Throughput", "TP/frame"]):
            self._txt(self.f_sm, hdr, col_x, py+36, C["dim"])

        for row, (mode, label, color) in enumerate([
            ("dqn",  "DQN",        C["green"]),
            ("rule", "Rule-Based", C["east"]),
        ]):
            st   = self.algo_stats[mode]
            tp   = st["throughput"]
            fr   = st["frames"]
            rate = tp / fr if fr > 0 else 0.0
            ry   = py + 56 + row*36
            if self.algo_mode == mode:
                pygame.draw.rect(self.screen, (28,50,35),
                                 (px+8, ry-2, pw-16, 26), border_radius=3)
            marker = "▶ " if self.algo_mode == mode else "  "
            self._txt(self.f_md, marker+label, px+12, ry+4, color)
            self._txt(self.f_sm, str(tp),        px+112, ry+6, C["text"])
            self._txt(self.f_sm, f"{rate:.3f}",  px+190, ry+6, C["text"])

        self._txt(self.f_sm, "[C] để đóng", px+pw//2-32, py+ph-20, C["dim"])

    # ── Splash ───────────────────────────────────────────────────

    def _draw_splash(self) -> None:
        ow, oh = 645, 480
        ox = (WIDTH  - ow) // 2
        oy = (HEIGHT - oh) // 2

        dim = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        dim.fill((0, 0, 0, 175))
        self.screen.blit(dim, (0, 0))
        self._panel(ox, oy, ow, oh, alpha=245)

        self._txt(self.f_lg, "TRAFFIC LIGHT AI — HƯỚNG DẪN SỬ DỤNG",
                  ox+28, oy+20, C["text"])
        pygame.draw.line(self.screen, C["border"],
                         (ox+20, oy+44), (ox+ow-20, oy+44), 1)

        # Unikey warning
        wy = oy+54
        ws = pygame.Surface((ow-40, 44), pygame.SRCALPHA)
        ws.fill((255,60,60,40))
        self.screen.blit(ws, (ox+20, wy))
        pygame.draw.rect(self.screen, (255,80,80), (ox+20, wy, ow-40, 44), 1, border_radius=4)
        self._txt(self.f_md, "⚠  LƯU Ý: Tắt Unikey / bộ gõ tiếng Việt trước khi dùng!",
                  ox+30, wy+7, (255,120,120))
        self._txt(self.f_sm, "Unikey bật sẽ chặn phím W/S/A/D → xe không spawn được.",
                  ox+30, wy+26, (210,100,100))

        controls = [
            ("W / S / A / D", "Thêm xe từ hướng Bắc / Nam / Tây / Đông"),
            ("1 / 2",         "Chuyển thuật toán DQN / Rule-Based realtime"),
            ("E",             "Spawn xe cứu thương (ưu tiên vượt đèn đỏ)"),
            ("T",             "Bật/tắt Auto-spawn (tự động sinh xe)"),
            ("Space",         "Tạm dừng / Tiếp tục mô phỏng"),
            ("+ / -",         "Tăng / giảm tốc độ mô phỏng (1x → 3x)"),
            ("C",             "Bảng so sánh hiệu năng DQN vs Rule-Based"),
            ("R",             "Reset — xóa toàn bộ xe, đặt lại thống kê"),
            ("ESC / Q",       "Thoát chương trình"),
        ]
        y0 = wy + 62
        self._txt(self.f_md, "ĐIỀU KHIỂN", ox+28, y0, C["dim"])
        y0 += 20
        for key, desc in controls:
            pygame.draw.rect(self.screen, (40,44,70), (ox+28, y0, 130, 18), border_radius=3)
            self._txt(self.f_sm, key,  ox+34,  y0+3, C["yellow"])
            self._txt(self.f_sm, desc, ox+168, y0+3, C["text"])
            y0 += 24

        pygame.draw.line(self.screen, C["border"],
                         (ox+20, y0+4), (ox+ow-20, y0+4), 1)
        y0 += 14
        self._txt(self.f_md, "MÀU XE", ox+28, y0, C["dim"])
        y0 += 20
        _ox = ox
        for label, col in [("Bắc",C["north"]),("Nam",C["south"]),
                            ("Đông",C["east"]),("Tây",C["west"]),
                            ("Cứu thương",C["emergency"])]:
            pygame.draw.circle(self.screen, col, (_ox+38, y0+6), 6)
            self._txt(self.f_sm, label, _ox+50, y0, col)
            _ox += 112

        btn_y = oy + oh - 36
        pygame.draw.rect(self.screen, (40,120,80),
                         (ox+ow//2-130, btn_y, 260, 28), border_radius=5)
        self._txt(self.f_md, "Nhấn bất kỳ phím nào để bắt đầu",
                  ox+ow//2-118, btn_y+6, (180,255,200))

    def _draw_overlay(self, msg: str, color) -> None:
        dim = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        dim.fill((0,0,0,110))
        self.screen.blit(dim, (0,0))
        tw = self.f_lg.size(msg)[0]
        tx = (WIDTH-tw) // 2
        ty = (HEIGHT-30) // 2
        self._panel(tx-20, ty-12, tw+40, 50, alpha=230)
        self._txt(self.f_lg, msg, tx, ty, color)

    # ── Utilities ────────────────────────────────────────────────

    def _panel(self, x, y, w, h, alpha=210) -> None:
        ps = pygame.Surface((w, h), pygame.SRCALPHA)
        r, g, b = C["panel"]
        ps.fill((r, g, b, alpha))
        self.screen.blit(ps, (x, y))
        pygame.draw.rect(self.screen, C["border"], (x, y, w, h), 1, border_radius=4)

    def _txt(self, font, text: str, x, y, color) -> None:
        self.screen.blit(font.render(text, True, color), (x, y))

    # ── Main loop ────────────────────────────────────────────────

    def run(self) -> None:
        running = True
        while running:
            running = self.handle_input()
            for _ in range(self.SPEED_LEVELS[self.speed_idx]):
                self.update()
            self.draw()
            self.clock.tick(FPS)
        pygame.quit()
        sys.exit()


# ================================================================
#  ENTRY POINT
# ================================================================

if __name__ == "__main__":
    Simulation().run()
