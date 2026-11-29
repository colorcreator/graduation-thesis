"""情報利得計算のコア部分 (ROS非依存, numpy のみ).

ステップ5でパーティクルごとの確率地図に対して同じ関数を呼べるよう,
入力は ROS メッセージではなく numpy 配列にしている.
"""
from collections import deque

import numpy as np

EPS = 1e-9
FREE_MAX = 25      # OccupancyGrid の値がこれ以下なら空きセルとみなす (GMapping は 0 を出す)


# ---------------------------------------------------------------- Step 1: エントロピー
def cell_entropy(p: np.ndarray) -> np.ndarray:
    """各セルの二値エントロピー [bit]. H(m_i) = -p log2 p - (1-p) log2 (1-p)"""
    p = np.clip(p, EPS, 1.0 - EPS)
    return -(p * np.log2(p) + (1.0 - p) * np.log2(1.0 - p))


def map_entropy(prob: np.ndarray) -> float:
    """地図全体のエントロピー H(m) = sum_i H(m_i) [bit]."""
    return float(cell_entropy(prob).sum())


def weighted_map_entropy(probs: list, weights: np.ndarray) -> float:
    """sum_i w_i H(m^[i]): パーティクル地図の重み付き平均 (ステップ5用)."""
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    return float(sum(wi * map_entropy(p) for wi, p in zip(w, probs)))


def occupancy_to_prob(data: np.ndarray) -> np.ndarray:
    """OccupancyGrid の値 (-1, 0..100) を占有確率へ. 未知は 0.5."""
    p = data.astype(np.float64) / 100.0
    p[data < 0] = 0.5
    return p


# ---------------------------------------------------------------- Step 2: フロンティア
def detect_frontier_cells(grid: np.ndarray) -> np.ndarray:
    """フロンティアセル = 上下左右のどれかに未知セルが接している空きセル.

    grid: (height, width) の OccupancyGrid 値. 戻り値は同じ形の bool 配列.
    """
    free = (grid >= 0) & (grid <= FREE_MAX)
    unknown = grid < 0
    pad = np.pad(unknown, 1, constant_values=False)
    h, w = grid.shape
    near_unknown = (pad[0:h, 1:w + 1] | pad[2:h + 2, 1:w + 1] |   # 上, 下
                    pad[1:h + 1, 0:w] | pad[1:h + 1, 2:w + 2])    # 左, 右
    return free & near_unknown


def cluster_frontiers(mask: np.ndarray, min_size: int = 5) -> list:
    """8近傍でつながったフロンティアセルをまとめる (BFS).

    戻り値: クラスタのリスト. 各要素は (N, 2) の [row, col] 配列. min_size 未満は捨てる.
    """
    remaining = set(zip(*np.nonzero(mask)))
    clusters = []
    while remaining:
        seed = remaining.pop()
        queue, members = deque([seed]), [seed]
        while queue:
            r, c = queue.popleft()
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    nb = (r + dr, c + dc)
                    if nb in remaining:
                        remaining.remove(nb)
                        queue.append(nb)
                        members.append(nb)
        if len(members) >= min_size:
            clusters.append(np.array(members))
    return clusters


def frontier_target(cluster: np.ndarray) -> tuple:
    """クラスタの代表点 = 重心に最も近いフロンティアセル.

    重心そのものは壁や未知セルの上に来ることがあるので, 必ずクラスタ内のセルを選ぶ.
    """
    centroid = cluster.mean(axis=0)
    idx = np.argmin(((cluster - centroid) ** 2).sum(axis=1))
    return int(cluster[idx, 0]), int(cluster[idx, 1])


def cell_to_world(row: int, col: int, origin_x: float, origin_y: float,
                  resolution: float) -> tuple:
    """セル (row, col) の中心の地図座標 [m]. 地図の原点に回転がない前提."""
    return (origin_x + (col + 0.5) * resolution,
            origin_y + (row + 0.5) * resolution)


# ---------------------------------------------------------------- Step 3: 仮想観測
def logit(p):
    p = np.clip(p, EPS, 1.0 - EPS)
    return np.log(p / (1.0 - p))


def sigmoid(l):
    return 1.0 / (1.0 + np.exp(-l))


def world_to_cell(x: float, y: float, origin_x: float, origin_y: float,
                  resolution: float) -> tuple:
    """地図座標 [m] を, セル単位の連続座標 (row, col) に変換 (整数化はしない)."""
    return (y - origin_y) / resolution, (x - origin_x) / resolution


def cast_virtual_scan(prob: np.ndarray, row0: float, col0: float,
                      num_beams: int, max_range_cells: float,
                      occ_threshold: float = 0.65, step: float = 0.5) -> tuple:
    """候補地点 (row0, col0) から全周の仮想スキャンを飛ばす.

    - 各ビームは占有確率が occ_threshold を超えるセルで止まる (そのセルは「ヒット」)
    - 未知セル (p=0.5) は通り抜ける (未知領域は空いていると仮定する楽観的な近似)
    - 地図の外に出たビームはそこで打ち切る

    戻り値: (空きとして観測されるセルの平坦インデックス, ヒットするセルの平坦インデックス)
    """
    h, w = prob.shape
    angles = np.linspace(0.0, 2.0 * np.pi, num_beams, endpoint=False)
    t = np.arange(0.0, max_range_cells, step)                    # ビーム上のサンプル距離 [セル]
    rows = np.floor(row0 + np.sin(angles)[:, None] * t[None, :]).astype(np.int64)
    cols = np.floor(col0 + np.cos(angles)[:, None] * t[None, :]).astype(np.int64)

    inside = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    occupied = np.zeros_like(inside)
    occupied[inside] = prob[rows[inside], cols[inside]] > occ_threshold
    blocked = occupied | ~inside

    has_block = blocked.any(axis=1)
    first = np.where(has_block, blocked.argmax(axis=1), len(t))  # 各ビームが止まる位置
    k = np.arange(len(t))[None, :]
    visible = k < first[:, None]
    hit = (k == first[:, None]) & occupied

    flat = rows * w + cols
    hit_idx = np.unique(flat[hit])
    free_idx = np.setdiff1d(np.unique(flat[visible]), hit_idx)
    return free_idx, hit_idx


def expected_info_gain(prob: np.ndarray, free_idx: np.ndarray, hit_idx: np.ndarray,
                       p_free_obs: float = 0.1, p_occ_obs: float = 0.9) -> float:
    """仮想観測で地図を更新したときのエントロピー減少量 IG = H(m) - H(m | z) [bit].

    観測されたセルだけを対数オッズで更新し (逆センサモデル), その差分を合計する.
    観測されないセルのエントロピーは変わらないので計算しない.
    """
    flat = prob.ravel()

    def reduction(idx, p_obs):
        p0 = flat[idx]
        p1 = sigmoid(logit(p0) + logit(p_obs))
        return float((cell_entropy(p0) - cell_entropy(p1)).sum())

    return reduction(free_idx, p_free_obs) + reduction(hit_idx, p_occ_obs)
