from datetime import datetime, timedelta, timezone
import json
import math
import os
import threading
import time
from flask import Flask, jsonify
from flask_cors import CORS
import requests

app = Flask(__name__)
CORS(app)

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/plain, */*",
    "Referer": "https://820005.com/",
}

VN_TZ = timezone(timedelta(hours=7))
POLL_INTERVAL = 3
REAL_DB_FILE = "wingo_1000_real_history.json"
STRATEGY_LOG_FILE = "strategy_prediction_logs.json"
MAX_REAL_RECORDS = 1000
MAX_STRATEGY_LOGS = 500
MIN_LEARN_RECORDS = 30  # Bắt buộc học đủ tối thiểu 30 phiên thật mới bắt đầu phân tích

STRATEGY_NAMES = [
    "FOLLOW_LAST",
    "REVERSE_LAST",
    "ALTERNATING_PATTERN",
    "RUN_BREAK",
    "RUN_FOLLOW",
    "BIAS_MEAN_REVERSION",
    "BIAS_MOMENTUM",
    "MARKOV_TRANSITION",
    "ANTI_RAW",
    "RANDOM_BALANCED_FALLBACK",
    "LOGIC_1_PARITY_SUM",
    "LOGIC_2_EVEN_ODD_BIAS",
    "LOGIC_3_STDDEV_BAND",
    "LOGIC_4_PATTERN_MATCH",
    "LOGIC_5_WEIGHTED_SUM",
    "LOGIC_7_QUAD_STREAK",
    "LOGIC_8_LONG_MEAN_DIFF",
    "LOGIC_11_QUAD_PATTERN",
    "LOGIC_17_ZSCORE_SPIKE",
    "LOGIC_21_MULTI_WINDOW_VOTE",
    "ROAD_EXTRA_PATTERNS",
]


# ==========================================
# 1. NGUỒN DỮ LIỆU API JSON, TIỆN ÍCH & PHÂN LOẠI LỚN / NHỎ
# ==========================================
def get_ts_ms() -> int:
    return int(time.time() * 1000)


def now_str() -> str:
    return datetime.now(VN_TZ).strftime("%Y-%m-%d %H:%M:%S")


def format_time(val) -> str:
    if val is None or val == "":
        return ""
    try:
        if isinstance(val, str) and ("-" in val or ":" in val):
            return val
        num = int(val)
        sec = num / 1000.0 if num > 1e11 else float(num)
        return datetime.fromtimestamp(sec, tz=VN_TZ).strftime("%Y-%m-%d %H:%M:%S")
    except (ValueError, TypeError):
        return str(val)


def code_to_label(code: str) -> str:
    return "LỚN" if code == "L" else "NHỎ"


def opposite_code(code: str) -> str:
    return "N" if code == "L" else "L"


def mo_ta_lon_nho_chi_tiet(size_code: str) -> str:
    if size_code == "L":
        return "LỚN (số 5, 6, 7, 8, 9 - mã L)"
    if size_code == "N":
        return "NHỎ (số 0, 1, 2, 3, 4 - mã N)"
    return "Chưa xác định"


def classify_number(num_str: str) -> dict:
    try:
        n = int(str(num_str).strip())
    except (ValueError, TypeError):
        return {
            "num": -1,
            "size": "?",
            "size_detail": "Chưa xác định",
            "size_code": "?",
            "parity": "?",
            "color": "?",
        }

    size = "LỚN" if n >= 5 else "NHỎ"
    size_code = "L" if n >= 5 else "N"
    size_detail = mo_ta_lon_nho_chi_tiet(size_code)
    parity = "CHẴN" if n % 2 == 0 else "LẺ"

    if n in (1, 3, 7, 9):
        color = "Xanh"
    elif n in (2, 4, 6, 8):
        color = "Đỏ"
    elif n == 0:
        color = "Đỏ-Tím"
    elif n == 5:
        color = "Xanh-Tím"
    else:
        color = "?"

    return {
        "num": n,
        "size": size,
        "size_detail": size_detail,
        "size_code": size_code,
        "parity": parity,
        "color": color,
    }


def _std_dev(vals: list[float]) -> float:
    if len(vals) < 2:
        return 0.0
    mean = sum(vals) / len(vals)
    var = sum((x - mean) ** 2 for x in vals) / len(vals)
    return math.sqrt(var)


def _encode_blocks(seq: list[str]) -> list[list]:
    blocks = []
    for ch in seq:
        if ch not in ("L", "N"):
            continue
        if not blocks or blocks[-1][0] != ch:
            blocks.append([ch, 1])
        else:
            blocks[-1][1] += 1
    return blocks


def fetch_json(url: str, timeout: int = 10):
    try:
        resp = requests.get(url, headers=HEADERS, timeout=timeout)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


def extract_history_list(payload) -> list[dict]:
    if isinstance(payload, list):
        return [x for x in payload if isinstance(x, dict)]
    if not isinstance(payload, dict):
        return []

    data_obj = payload.get("data")
    candidates = [
        data_obj.get("list") if isinstance(data_obj, dict) else None,
        payload.get("list"),
        payload.get("items"),
        data_obj if isinstance(data_obj, list) else None,
    ]
    for c in candidates:
        if isinstance(c, list):
            return [x for x in c if isinstance(x, dict)]
    return []


def parse_item(item: dict) -> dict:
    ma_phien = (
        item.get("issueNumber")
        or item.get("issue")
        or item.get("period")
        or item.get("roundId")
        or ""
    )
    ket_qua = (
        item.get("number")
        or item.get("result")
        or item.get("openCode")
        or item.get("winNumber")
        or item.get("code")
        or ""
    )
    raw_time = (
        item.get("time")
        or item.get("endTime")
        or item.get("openTime")
        or item.get("startTime")
        or item.get("createTime")
        or ""
    )
    formatted_t = format_time(raw_time) or now_str()
    info = classify_number(ket_qua)

    return {
        "ma_phien": str(ma_phien),
        "ket_qua": str(ket_qua),
        "so": info["num"],
        "lon_nho": info["size"],
        "lon_nho_chi_tiet": info["size_detail"],
        "ma_cau": info["size_code"],
        "chan_le": info["parity"],
        "mau": info["color"],
        "time": formatted_t,
    }


def fetch_current_and_latest() -> tuple[dict, list[dict]]:
    ts = get_ts_ms()
    state_url = f"https://draw.ar-lottery01.com/WinGo/WinGo_30S.json?ts={ts}"
    history_url = (
        "https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json"
        f"?ts={ts}"
    )

    state_raw = fetch_json(state_url)
    history_raw = fetch_json(history_url)

    current_info = {}
    if isinstance(state_raw, dict):
        cur = state_raw.get("current")
        current_info = {
            "current_issue": str(cur.get("issueNumber", "")) if isinstance(cur, dict) else "",
            "current_start": format_time(cur.get("startTime")) if isinstance(cur, dict) else "",
            "current_end": format_time(cur.get("endTime")) if isinstance(cur, dict) else "",
        }

    history_items = [parse_item(row) for row in extract_history_list(history_raw)]
    return current_info, history_items


def fetch_bootstrap_1000_real() -> list[dict]:
    collected_map: dict[str, dict] = {}
    ts = get_ts_ms()

    for page in range(1, 26):
        urls_to_try = [
            f"https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json?pageNo={page}&pageSize=50&ts={ts}",
            f"https://draw.ar-lottery01.com/WinGo/WinGo_30S/GetHistoryIssuePage.json?page={page}&ts={ts}",
        ]
        page_items = []
        for u in urls_to_try:
            raw = fetch_json(u, timeout=8)
            items = [parse_item(r) for r in extract_history_list(raw)]
            if items:
                page_items = items
                break

        if not page_items:
            break

        before_count = len(collected_map)
        for it in page_items:
            mp = it["ma_phien"]
            if mp and it["ma_cau"] in ("L", "N"):
                collected_map[mp] = it

        if len(collected_map) == before_count or len(collected_map) >= MAX_REAL_RECORDS:
            break
        time.sleep(0.15)

    sorted_items = sorted(collected_map.values(), key=lambda x: x["ma_phien"])
    return sorted_items[-MAX_REAL_RECORDS:]


# ==========================================
# 2. KHO 1.000 DỮ LIỆU THẬT & HỌC LIÊN TỤC
# ==========================================
class RealDataStore1000:
    def __init__(self, filepath: str = REAL_DB_FILE):
        self.filepath = filepath
        self.records: list[dict] = []
        self.seen_issues: set[str] = set()
        self.pattern_index: dict[str, dict] = {}
        self.total_learned_steps = 0
        self.load_and_sync_api()

    def is_ready_to_predict(self) -> bool:
        return len(self.records) >= MIN_LEARN_RECORDS

    def load_and_sync_api(self):
        if os.path.exists(self.filepath):
            try:
                with open(self.filepath, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, list):
                    for r in saved:
                        mp = r.get("ma_phien", "")
                        if mp and mp not in self.seen_issues and r.get("ma_cau") in ("L", "N"):
                            self.seen_issues.add(mp)
                            self.records.append(r)
            except Exception:
                pass

        api_items = fetch_bootstrap_1000_real()
        for r in api_items:
            mp = r["ma_phien"]
            if mp and mp not in self.seen_issues:
                self.seen_issues.add(mp)
                self.records.append(r)

        self.records.sort(key=lambda x: x["ma_phien"])
        if len(self.records) > MAX_REAL_RECORDS:
            self.records = self.records[-MAX_REAL_RECORDS:]
            self.seen_issues = {r["ma_phien"] for r in self.records}

        self.rebuild_real_patterns()
        self.save()

    def learn_incremental(self):
        seq = [r["ma_cau"] for r in self.records if r["ma_cau"] in ("L", "N")]
        n = len(seq)
        if n < 4:
            return
        nxt = seq[-1]
        for length in range(3, min(11, n)):
            pat = "".join(seq[-1 - length : -1])
            if pat not in self.pattern_index:
                self.pattern_index[pat] = {"L": 0, "N": 0}
            self.pattern_index[pat][nxt] += 1
        self.total_learned_steps += 1

    def add_new_real_records(self, items: list[dict]) -> list[dict]:
        new_added = []
        for r in reversed(items):
            mp = r["ma_phien"]
            if not mp or mp in self.seen_issues or r.get("ma_cau") not in ("L", "N"):
                continue
            self.seen_issues.add(mp)
            self.records.append(r)
            new_added.append(r)
            self.learn_incremental()

        if new_added:
            if len(self.records) > MAX_REAL_RECORDS:
                self.records = self.records[-MAX_REAL_RECORDS:]
                self.seen_issues = {r["ma_phien"] for r in self.records}
                self.rebuild_real_patterns()
            self.save()

        return new_added

    def rebuild_real_patterns(self):
        self.pattern_index.clear()
        seq = [r["ma_cau"] for r in self.records if r["ma_cau"] in ("L", "N")]
        n = len(seq)
        for i in range(3, n):
            nxt = seq[i]
            for length in range(3, min(11, i + 1)):
                pat = "".join(seq[i - length : i])
                if pat not in self.pattern_index:
                    self.pattern_index[pat] = {"L": 0, "N": 0}
                self.pattern_index[pat][nxt] += 1

    def query_real_pattern(self, seq: list[str]) -> dict:
        if len(seq) < 3:
            return {"du_doan": "L", "prob_L": 0.5, "matched_len": 0, "pattern": "", "L": 0, "N": 0}

        for length in range(min(10, len(seq)), 2, -1):
            pat = "".join(seq[-length:])
            stat = self.pattern_index.get(pat)
            if stat and (stat["L"] + stat["N"]) >= 2:
                total = stat["L"] + stat["N"]
                prob_L = (stat["L"] + 1.0) / (total + 2.0)
                pred = "L" if prob_L >= 0.5 else "N"
                return {
                    "du_doan": pred,
                    "prob_L": round(prob_L, 3),
                    "matched_len": length,
                    "pattern": pat,
                    "L": stat["L"],
                    "N": stat["N"],
                }

        return {"du_doan": "L", "prob_L": 0.5, "matched_len": 0, "pattern": "", "L": 0, "N": 0}

    def save(self):
        try:
            with open(self.filepath, "w", encoding="utf-8") as f:
                json.dump(self.records, f, ensure_ascii=False, indent=2)
        except Exception:
            pass


# ==========================================
# 3. PHÂN BIỆT CẦU CHỐNG LOẠN CẦU & THỐNG KÊ 1-8 PHIÊN
# ==========================================
def calc_shannon_entropy(sub_seq: list[str]) -> float:
    n = len(sub_seq)
    if n == 0:
        return 1.0
    p_L = sub_seq.count("L") / n
    p_N = 1.0 - p_L
    if p_L == 0 or p_N == 0:
        return 0.0
    return -(p_L * math.log2(p_L) + p_N * math.log2(p_N))


class AntiChaosPatternAnalyzer:
    def __init__(self):
        self.locked_family = "CHUA_CO"
        self.lock_age = 0

    def analyze(self, records: list[dict]) -> dict:
        seq = [r["ma_cau"] for r in records if r["ma_cau"] in ("L", "N")]
        if not seq:
            return {
                "nhom_cau": "CHƯA CÓ",
                "ten_cau": "Chưa có dữ liệu",
                "dang_cau": "Chưa xác định",
                "nhip_cau": "-",
                "trang_thai_cau": "Khởi tạo",
                "entropy": 1.0,
                "du_doan": "L",
                "conf": 0.5,
                "chuoi_15": "",
                "mo_ta": "",
            }

        window = seq[-16:]
        entropy_12 = calc_shannon_entropy(seq[-12:])
        runs = _encode_blocks(window)

        recent_runs = runs[-6:]
        nhip_cau = "-".join(f"{r[0]}{r[1]}" for r in recent_runs)
        nhip_so = [r[1] for r in recent_runs]
        streak_char = window[-1]
        streak_len = runs[-1][1]

        detected_family = "CAU_NHIEU"
        ten_cau = "Cầu Nhiễu / Biến Động Tự Do"
        dang_cau = "Cầu Loạn"
        du_doan = opposite_code(streak_char)
        conf = 0.52
        mo_ta = "Không khớp mẫu cầu chuẩn, ưu tiên hồi quy"

        if streak_len >= 3:
            detected_family = "CAU_BET"
            if streak_len <= 5:
                ten_cau = f"Cầu Bệt {code_to_label(streak_char)} (Tay {streak_len})"
                dang_cau = "Cầu Bệt Thuận"
                du_doan = streak_char
                conf = 0.72
                mo_ta = f"Đang bệt {streak_len} tay {code_to_label(streak_char)} -> Theo bệt"
            else:
                ten_cau = f"Cầu Bệt Dài {code_to_label(streak_char)} (Tay {streak_len})"
                dang_cau = "Cầu Bệt Dài"
                du_doan = opposite_code(streak_char)
                conf = 0.66
                mo_ta = f"Bệt đã {streak_len} tay -> Canh bẻ sang {code_to_label(du_doan)}"

        elif len(nhip_so) >= 4 and all(x == 1 for x in nhip_so[-4:]):
            detected_family = "CAU_1_1"
            alt_cnt = sum(1 for r in reversed(runs) if r[1] == 1)
            du_doan = opposite_code(streak_char)
            ten_cau = f"Cầu 1-1 ({alt_cnt} nhịp đảo)"
            dang_cau = "Cầu 1-1"
            conf = 0.74
            mo_ta = f"Đảo LỚN-NHỎ đều -> Bắt đảo {code_to_label(du_doan)}"

        elif len(nhip_so) >= 3 and nhip_so[-2] == 2 and nhip_so[-3] == 2:
            detected_family = "CAU_2_2"
            if nhip_so[-1] == 1:
                ten_cau = "Cầu 2-2 (Lên tay 2)"
                dang_cau = "Cầu 2-2 Thuận"
                du_doan = streak_char
                conf = 0.73
                mo_ta = f"Đủ khung 2-2 -> Bắt tiếp {code_to_label(streak_char)}"
            elif nhip_so[-1] == 2:
                du_doan = opposite_code(streak_char)
                ten_cau = "Cầu 2-2 (Tròn cặp -> Đảo)"
                dang_cau = "Cầu 2-2 Đảo"
                conf = 0.70
                mo_ta = f"Hết cặp 2 -> Đảo sang {code_to_label(du_doan)}"

        elif len(nhip_so) >= 2 and nhip_so[-2] in (3, 4):
            t_len = nhip_so[-2]
            detected_family = f"CAU_{t_len}_{t_len}"
            if nhip_so[-1] < t_len:
                ten_cau = f"Cầu {t_len}-{t_len} (Tay {nhip_so[-1]}/{t_len})"
                dang_cau = f"Cầu {t_len}-{t_len} Thuận"
                du_doan = streak_char
                conf = 0.69
                mo_ta = f"Theo khối {t_len} -> Bắt {code_to_label(streak_char)}"
            elif nhip_so[-1] == t_len:
                du_doan = opposite_code(streak_char)
                ten_cau = f"Cầu {t_len}-{t_len} (Đủ khối -> Đảo)"
                dang_cau = f"Cầu {t_len}-{t_len} Đảo"
                conf = 0.67
                mo_ta = f"Đủ {t_len} tay -> Đảo sang {code_to_label(du_doan)}"

        elif len(nhip_so) >= 3 and tuple(nhip_so[-3:]) in {
            (2, 1, 2), (1, 2, 1), (3, 1, 3), (1, 3, 1), (4, 1, 4), (1, 4, 1)
        }:
            last3 = tuple(nhip_so[-3:])
            detected_family = "CAU_LECH_NHIP"
            du_doan = opposite_code(streak_char)
            ten_cau = f"Cầu Lệch Nhịp {'-'.join(map(str, last3))}"
            dang_cau = f"Cầu Nhịp {'-'.join(map(str, last3))}"
            conf = 0.69
            mo_ta = f"Khớp nhịp {last3} -> Đảo sang {code_to_label(du_doan)}"

        elif len(window) >= 4 and window[-1] == window[-4] and window[-2] == window[-3] and window[-1] != window[-2]:
            detected_family = "CAU_DOI_XUNG"
            du_doan = opposite_code(streak_char)
            ten_cau = "Cầu Đối Xứng (A-B-B-A)"
            dang_cau = "Cầu Đối Xứng"
            conf = 0.66
            mo_ta = f"Mẫu gương {''.join(window[-4:])} -> Bắt {code_to_label(du_doan)}"

        if detected_family == "CAU_NHIEU":
            if entropy_12 >= 0.96:
                trang_thai = "VÙNG NHIỄU CAO (Chống loạn: Giảm trọng số cầu, ưu tiên hồi quy)"
                conf = 0.51
            else:
                trang_thai = "CHUYỂN TIẾP CẦU (Đang dò nhịp mới)"
        else:
            if detected_family == self.locked_family:
                self.lock_age += 1
                trang_thai = f"ĐANG KHÓA CẦU ({detected_family} - ổn định {self.lock_age} phiên)"
                conf = min(0.76, conf + 0.02)
            else:
                self.locked_family = detected_family
                self.lock_age = 1
                trang_thai = f"XÁC NHẬN CẦU MỚI ({detected_family})"

        return {
            "nhom_cau": detected_family,
            "ten_cau": ten_cau,
            "dang_cau": dang_cau,
            "nhip_cau": nhip_cau,
            "trang_thai_cau": trang_thai,
            "entropy": round(entropy_12, 3),
            "du_doan": du_doan,
            "conf": round(conf, 3),
            "chuoi_15": "".join(seq[-15:]),
            "mo_ta": mo_ta,
        }


def analyze_windows_1_to_8(records: list[dict]) -> list[dict]:
    seq = [r["ma_cau"] for r in records if r["ma_cau"] in ("L", "N")]
    results = []
    if not seq:
        return results

    for k in range(1, 9):
        sub = seq[-k:]
        actual_k = len(sub)
        c_L = sub.count("L")
        c_N = sub.count("N")
        pct_L = round(c_L / actual_k * 100, 1)

        w_L = sum(1.2 ** idx for idx, ch in enumerate(sub) if ch == "L")
        w_N = sum(1.2 ** idx for idx, ch in enumerate(sub) if ch == "N")
        w_prob_L = round(w_L / (w_L + w_N), 3)

        runs = _encode_blocks(sub)
        nhip_str = "-".join(str(r[1]) for r in runs)

        if actual_k == 1:
            trend = f"Vừa ra {code_to_label(sub[-1])}"
            pred_k = sub[-1]
        elif c_L == actual_k:
            trend = f"Bệt LỚN ({actual_k} tay)"
            pred_k = "L" if actual_k <= 5 else "N"
        elif c_N == actual_k:
            trend = f"Bệt NHỎ ({actual_k} tay)"
            pred_k = "N" if actual_k <= 5 else "L"
        elif all(r[1] == 1 for r in runs) and actual_k >= 3:
            trend = "Đảo 1-1 liên tục"
            pred_k = opposite_code(sub[-1])
        elif pct_L >= 75:
            trend = f"Lệch LỚN ({pct_L}%) -> Canh NHỎ"
            pred_k = "N"
        elif pct_L <= 25:
            trend = f"Lệch NHỎ ({100 - pct_L:.1f}%) -> Canh LỚN"
            pred_k = "L"
        else:
            trend = "Giằng co cân bằng"
            pred_k = "L" if w_prob_L >= 0.5 else "N"

        results.append({
            "so_phien": k,
            "chuoi": "".join(sub),
            "L": c_L,
            "N": c_N,
            "pct_L": pct_L,
            "w_prob_L": w_prob_L,
            "nhip": nhip_str,
            "xu_huong": trend,
            "du_doan": pred_k,
        })
    return results


# ==========================================
# 4. HỆ THỐNG ĐA CHIẾN THUẬT NÂNG CAO, CHAMPION, RECOVERY & REVERSE
# ==========================================
class AdvancedMultiStrategyEngine:
    def __init__(self, store: RealDataStore1000, log_file: str = STRATEGY_LOG_FILE):
        self.store = store
        self.log_file = log_file
        self.cau_analyzer = AntiChaosPatternAnalyzer()
        self.logs: list[dict] = []
        self.locked_champion: str | None = None
        self.last_raw_prediction: str | None = None
        self.pending_round: dict | None = None
        self.load_logs()

    def load_logs(self):
        if os.path.exists(self.log_file):
            try:
                with open(self.log_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if isinstance(data, dict):
                    self.logs = data.get("logs", [])[-MAX_STRATEGY_LOGS:]
                    champ = data.get("locked_champion")
                    if champ and champ != "RANDOM_BALANCED_FALLBACK":
                        self.locked_champion = champ
                    self.last_raw_prediction = data.get("last_raw_prediction")
                elif isinstance(data, list):
                    self.logs = data[-MAX_STRATEGY_LOGS:]
            except Exception:
                pass

    def save_logs(self):
        try:
            with open(self.log_file, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "locked_champion": self.locked_champion,
                        "last_raw_prediction": self.last_raw_prediction,
                        "logs": self.logs[-MAX_STRATEGY_LOGS:],
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )
        except Exception:
            pass

    def _current_run_len(self, seq: list[str]) -> int:
        if not seq:
            return 0
        last = seq[-1]
        cnt = 0
        for ch in reversed(seq):
            if ch == last:
                cnt += 1
            else:
                break
        return cnt

    def _markov_prediction(self, seq: list[str], lookback: int = 80) -> tuple[str, float, str]:
        if len(seq) < 2:
            fallback = "L" if len(seq) % 2 == 0 else "N"
            return fallback, 0.5, "Thiếu lịch sử -> Balanced fallback"

        sub = seq[-lookback:] if lookback > 0 else seq
        tt = tx = xt = xx = 1
        for i in range(len(sub) - 1):
            a, b = sub[i], sub[i + 1]
            if a == "L" and b == "L":
                tt += 1
            elif a == "L" and b == "N":
                tx += 1
            elif a == "N" and b == "L":
                xt += 1
            elif a == "N" and b == "N":
                xx += 1

        last_res = seq[-1]
        if last_res == "L":
            p_l = tt / (tt + tx)
            p_n = tx / (tt + tx)
        else:
            p_l = xt / (xt + xx)
            p_n = xx / (xt + xx)

        pred = "L" if p_l >= p_n else "N"
        conf = max(p_l, p_n)
        return pred, conf, f"Markov({code_to_label(last_res)}) P_L={p_l:.2f} P_N={p_n:.2f}"

    def _build_adapted_history_desc(self, records: list[dict]) -> list[dict]:
        valid = [r for r in records if r.get("ma_cau") in ("L", "N")][-120:]
        desc = []
        for idx, item in enumerate(reversed(valid)):
            so_val = item.get("so", -1)
            if isinstance(so_val, int) and 0 <= so_val <= 9:
                num_val = so_val
            else:
                num_val = 7 if item["ma_cau"] == "L" else 3
            tong_val = max(3, min(18, round(3 + (num_val / 9.0) * 15)))
            digits = "".join(ch for ch in str(item.get("ma_phien", "")) if ch.isdigit())
            phien_num = int(digits[-6:]) if digits else (1000 - idx)
            desc.append({
                "phien": phien_num,
                "ket_qua_code": item["ma_cau"],
                "ket_qua": code_to_label(item["ma_cau"]),
                "tong": tong_val,
                "so": num_val,
            })
        return desc

    def _detect_extra_road_patterns(self, seq_asc: list[str], blocks_asc: list[list]) -> dict:
        if not seq_asc or not blocks_asc:
            return {"code": "L", "name": "Chờ cầu", "locked": False}

        last_side = seq_asc[-1]
        opp_side = opposite_code(last_side)
        cur_len = blocks_asc[-1][1]
        prev1_len = blocks_asc[-2][1] if len(blocks_asc) >= 2 else 0
        lens = [b[1] for b in blocks_asc]

        if len(lens) >= 2 and lens[-2:] == [1, 2]:
            return {"code": opp_side, "name": "Cầu 1-2-1", "locked": True}
        if len(lens) >= 2 and lens[-2:] == [3, 2]:
            return {"code": opp_side, "name": "Cầu 3-2-1", "locked": True}
        if len(lens) >= 3 and (lens[-3:] == [1, 2, 1] or lens[-3:] == [1, 2, 2]):
            return {"code": last_side, "name": "Cầu 1-2-3", "locked": True}
        if prev1_len == 2 and cur_len == 2:
            return {"code": opp_side, "name": "Cắt Đôi 2-2", "locked": False}

        last7 = seq_asc[-7:]
        l7 = last7.count("L")
        if len(last7) == 7 and (l7 == 5 or l7 == 2):
            chosen = "L" if l7 == 5 else "N"
            return {"code": chosen, "name": f"Nghiêng 7 ({l7}L-{7 - l7}N)", "locked": False}

        last5 = seq_asc[-5:]
        l5 = last5.count("L")
        if len(last5) == 5 and (l5 == 4 or l5 == 1):
            chosen = "L" if l5 == 4 else "N"
            return {"code": chosen, "name": f"Nghiêng 5 ({l5}L-{5 - l5}N)", "locked": False}

        return {"code": opp_side, "name": "Nhịp Đảo", "locked": False}

    def _run_extra_logics(self, seq_asc: list[str], records: list[dict]) -> dict[str, dict]:
        hist_desc = self._build_adapted_history_desc(records)
        res: dict[str, dict] = {}
        fallback = "L" if len(seq_asc) % 2 == 0 else "N"

        if len(hist_desc) >= 10:
            last_s = hist_desc[0]
            p1 = "N" if ((last_s["phien"] % 10) + last_s["tong"]) % 2 == 0 else "L"
            res["LOGIC_1_PARITY_SUM"] = {
                "name": "LOGIC_1_PARITY_SUM",
                "prediction": p1,
                "local_confidence": 54,
                "reason": f"Chỉ báo phiên+tổng -> {code_to_label(p1)}",
            }
        else:
            res["LOGIC_1_PARITY_SUM"] = {
                "name": "LOGIC_1_PARITY_SUM",
                "prediction": fallback,
                "local_confidence": 50,
                "reason": "Chưa đủ 10 phiên -> Fallback",
            }

        if len(hist_desc) >= 15:
            next_pid = hist_desc[0]["phien"] + 1
            thuan = 0.0
            nghich = 0.0
            win_n = min(len(hist_desc), 60)
            for i in range(win_n):
                s = hist_desc[i]
                is_even = (s["phien"] % 2 == 0)
                w = 1.0 - (i / win_n) * 0.6
                if (is_even and s["ket_qua_code"] == "N") or ((not is_even) and s["ket_qua_code"] == "L"):
                    thuan += w
                if (is_even and s["ket_qua_code"] == "L") or ((not is_even) and s["ket_qua_code"] == "N"):
                    nghich += w
            next_even = (next_pid % 2 == 0)
            if thuan > nghich * 1.15:
                p2 = "N" if next_even else "L"
                res["LOGIC_2_EVEN_ODD_BIAS"] = {"name": "LOGIC_2_EVEN_ODD_BIAS", "prediction": p2, "local_confidence": 58, "reason": f"Thuận nhịp phiên -> {code_to_label(p2)}"}
            elif nghich > thuan * 1.15:
                p2 = "L" if next_even else "N"
                res["LOGIC_2_EVEN_ODD_BIAS"] = {"name": "LOGIC_2_EVEN_ODD_BIAS", "prediction": p2, "local_confidence": 58, "reason": f"Nghịch nhịp phiên -> {code_to_label(p2)}"}
            else:
                res["LOGIC_2_EVEN_ODD_BIAS"] = {"name": "LOGIC_2_EVEN_ODD_BIAS", "prediction": opposite_code(seq_asc[-1]), "local_confidence": 51, "reason": "Nhịp chẵn/lẻ cân bằng -> Đảo"}
        else:
            res["LOGIC_2_EVEN_ODD_BIAS"] = {"name": "LOGIC_2_EVEN_ODD_BIAS", "prediction": fallback, "local_confidence": 50, "reason": "Chưa đủ 15 phiên"}

        if len(hist_desc) >= 15:
            win_n = min(len(hist_desc), 50)
            totals = [float(x["tong"]) for x in hist_desc[:win_n]]
            avg = sum(totals) / win_n
            sd = _std_dev(totals)
            if avg < 10.5 - 0.8 * sd:
                res["LOGIC_3_STDDEV_BAND"] = {"name": "LOGIC_3_STDDEV_BAND", "prediction": "N", "local_confidence": 57, "reason": f"TB ({avg:.1f}) thấp -> NHỎ"}
            elif avg > 10.5 + 0.8 * sd:
                res["LOGIC_3_STDDEV_BAND"] = {"name": "LOGIC_3_STDDEV_BAND", "prediction": "L", "local_confidence": 57, "reason": f"TB ({avg:.1f}) cao -> LỚN"}
            else:
                res["LOGIC_3_STDDEV_BAND"] = {"name": "LOGIC_3_STDDEV_BAND", "prediction": opposite_code(seq_asc[-1]), "local_confidence": 51, "reason": "Trong dải độ lệch chuẩn"}
        else:
            res["LOGIC_3_STDDEV_BAND"] = {"name": "LOGIC_3_STDDEV_BAND", "prediction": fallback, "local_confidence": 50, "reason": "Chưa đủ 15 phiên"}

        p4_pred = None
        p4_reason = "Không khớp mẫu 4-6 tay"
        if len(hist_desc) >= 20:
            codes = [x["ket_qua_code"] for x in hist_desc]
            for length in (6, 5, 4):
                if len(codes) < length + 2:
                    continue
                recent_pat = "".join(reversed(codes[:length]))
                l_fol = 0
                n_fol = 0
                limit_i = min(len(codes) - 1, 200)
                for i in range(length, limit_i):
                    pat_match = "".join(reversed(codes[i : i + length]))
                    if pat_match == recent_pat:
                        nxt_c = codes[i - 1]
                        if nxt_c == "L":
                            l_fol += 1
                        else:
                            n_fol += 1
                tot_m = l_fol + n_fol
                if tot_m >= 2:
                    if l_fol / tot_m >= 0.70:
                        p4_pred = "L"
                        p4_reason = f"Mẫu {recent_pat} ({l_fol}/{tot_m}) -> LỚN"
                        break
                    if n_fol / tot_m >= 0.70:
                        p4_pred = "N"
                        p4_reason = f"Mẫu {recent_pat} ({n_fol}/{tot_m}) -> NHỎ"
                        break
        res["LOGIC_4_PATTERN_MATCH"] = {
            "name": "LOGIC_4_PATTERN_MATCH",
            "prediction": p4_pred or opposite_code(seq_asc[-1]),
            "local_confidence": 63 if p4_pred else 51,
            "reason": p4_reason,
        }

        if len(hist_desc) >= 25:
            win_n = min(len(hist_desc), 400)
            sum_weights: dict[int, float] = {}
            for i in range(win_n):
                t = hist_desc[i]["tong"]
                w = 1.0 - (i / win_n) * 0.8
                sum_weights[t] = sum_weights.get(t, 0.0) + w
            best_t = max(sum_weights.keys(), key=lambda k: sum_weights[k])
            p5 = "N" if best_t <= 10 else "L"
            res["LOGIC_5_WEIGHTED_SUM"] = {
                "name": "LOGIC_5_WEIGHTED_SUM",
                "prediction": p5,
                "local_confidence": 55,
                "reason": f"Mức quy đổi nổi trội ({best_t}) -> {code_to_label(p5)}",
            }
        else:
            res["LOGIC_5_WEIGHTED_SUM"] = {"name": "LOGIC_5_WEIGHTED_SUM", "prediction": fallback, "local_confidence": 50, "reason": "Chưa đủ 25 phiên"}

        if len(seq_asc) >= 4 and len(set(seq_asc[-4:])) == 1:
            p7 = seq_asc[-1]
            res["LOGIC_7_QUAD_STREAK"] = {"name": "LOGIC_7_QUAD_STREAK", "prediction": p7, "local_confidence": 62, "reason": f"Bệt 4 tay -> Theo {code_to_label(p7)}"}
        else:
            res["LOGIC_7_QUAD_STREAK"] = {"name": "LOGIC_7_QUAD_STREAK", "prediction": fallback, "local_confidence": 50, "reason": "Chưa đủ bệt 4 tay"}

        if len(hist_desc) >= 20:
            long_slice = hist_desc[1:31]
            long_avg = sum(x["tong"] for x in long_slice) / len(long_slice)
            last_t = hist_desc[0]["tong"]
            if last_t > long_avg + 2.5:
                res["LOGIC_8_LONG_MEAN_DIFF"] = {"name": "LOGIC_8_LONG_MEAN_DIFF", "prediction": "N", "local_confidence": 59, "reason": "Nhịp cao vượt TB dài hạn -> NHỎ"}
            elif last_t < long_avg - 2.5:
                res["LOGIC_8_LONG_MEAN_DIFF"] = {"name": "LOGIC_8_LONG_MEAN_DIFF", "prediction": "L", "local_confidence": 59, "reason": "Nhịp thấp dưới TB dài hạn -> LỚN"}
            else:
                res["LOGIC_8_LONG_MEAN_DIFF"] = {"name": "LOGIC_8_LONG_MEAN_DIFF", "prediction": opposite_code(seq_asc[-1]), "local_confidence": 51, "reason": "Bám sát TB dài hạn"}
        else:
            res["LOGIC_8_LONG_MEAN_DIFF"] = {"name": "LOGIC_8_LONG_MEAN_DIFF", "prediction": fallback, "local_confidence": 50, "reason": "Chưa đủ 20 phiên"}

        p11_pred = None
        p11_reason = "Không khớp mẫu 4 tay"
        if len(seq_asc) >= 4:
            tail4 = "".join(seq_asc[-4:])
            mapping_11 = {"LNLN": "L", "NLNL": "N", "LLNN": "L", "NNLL": "N"}
            if tail4 in mapping_11:
                p11_pred = mapping_11[tail4]
                p11_reason = f"Mẫu {tail4} -> {code_to_label(p11_pred)}"
        res["LOGIC_11_QUAD_PATTERN"] = {
            "name": "LOGIC_11_QUAD_PATTERN",
            "prediction": p11_pred or opposite_code(seq_asc[-1]),
            "local_confidence": 60 if p11_pred else 51,
            "reason": p11_reason,
        }

        if len(hist_desc) >= 25:
            totals_100 = [float(x["tong"]) for x in hist_desc[:100]]
            mean_100 = sum(totals_100) / len(totals_100)
            sd_100 = _std_dev(totals_100)
            z_val = abs(hist_desc[0]["tong"] - mean_100) / sd_100 if sd_100 > 0 else 0.0
            if z_val >= 1.5:
                p17 = "N" if hist_desc[0]["tong"] > mean_100 else "L"
                res["LOGIC_17_ZSCORE_SPIKE"] = {"name": "LOGIC_17_ZSCORE_SPIKE", "prediction": p17, "local_confidence": 61, "reason": f"Z-score {z_val:.2f} -> Hồi quy {code_to_label(p17)}"}
            else:
                res["LOGIC_17_ZSCORE_SPIKE"] = {"name": "LOGIC_17_ZSCORE_SPIKE", "prediction": opposite_code(seq_asc[-1]), "local_confidence": 51, "reason": f"Z-score {z_val:.2f} bình thường"}
        else:
            res["LOGIC_17_ZSCORE_SPIKE"] = {"name": "LOGIC_17_ZSCORE_SPIKE", "prediction": fallback, "local_confidence": 50, "reason": "Chưa đủ 25 phiên"}

        if len(seq_asc) >= 10:
            v_l = 0
            v_n = 0
            for win_sz in (5, 10, 20):
                if len(seq_asc) < win_sz:
                    continue
                sub = seq_asc[-win_sz:]
                cnt_l = sub.count("L")
                cnt_n = win_sz - cnt_l
                if cnt_l > cnt_n * 1.2:
                    v_l += 1
                if cnt_n > cnt_l * 1.2:
                    v_n += 1
            if v_l > v_n:
                p21 = "L"
            elif v_n > v_l:
                p21 = "N"
            else:
                p21 = fallback
            res["LOGIC_21_MULTI_WINDOW_VOTE"] = {
                "name": "LOGIC_21_MULTI_WINDOW_VOTE",
                "prediction": p21,
                "local_confidence": 58,
                "reason": f"Phiếu đa khung ({v_l}L/{v_n}N) -> {code_to_label(p21)}",
            }
        else:
            res["LOGIC_21_MULTI_WINDOW_VOTE"] = {"name": "LOGIC_21_MULTI_WINDOW_VOTE", "prediction": fallback, "local_confidence": 50, "reason": "Chưa đủ 10 phiên"}

        extra_road = self._detect_extra_road_patterns(seq_asc, _encode_blocks(seq_asc))
        res["ROAD_EXTRA_PATTERNS"] = {
            "name": "ROAD_EXTRA_PATTERNS",
            "prediction": extra_road["code"],
            "local_confidence": 64 if extra_road["locked"] else 56,
            "reason": f"{extra_road['name']} -> {code_to_label(extra_road['code'])}",
        }

        return res

    def run_all_strategies(self, seq: list[str], records: list[dict] | None = None) -> dict[str, dict]:
        outputs: dict[str, dict] = {}
        last_res = seq[-1] if seq else ("L" if len(seq) % 2 == 0 else "N")
        markov_pred, markov_conf, markov_reason = self._markov_prediction(seq, lookback=80)
        rev_last_pred = opposite_code(last_res)
        run_len = self._current_run_len(seq)

        outputs["FOLLOW_LAST"] = {
            "name": "FOLLOW_LAST",
            "prediction": last_res,
            "local_confidence": 52,
            "reason": f"Theo kết quả gần nhất ({code_to_label(last_res)})",
        }

        outputs["REVERSE_LAST"] = {
            "name": "REVERSE_LAST",
            "prediction": rev_last_pred,
            "local_confidence": 52,
            "reason": f"Đảo kết quả gần nhất ({code_to_label(rev_last_pred)})",
        }

        recent_6 = seq[-6:]
        alt_hits = 0
        if len(recent_6) >= 2:
            for i in range(1, len(recent_6)):
                if recent_6[i] != recent_6[i - 1]:
                    alt_hits += 1
            alt_rate = alt_hits / (len(recent_6) - 1)
        else:
            alt_rate = 0.0

        if len(seq) >= 4 and alt_rate >= 0.6:
            outputs["ALTERNATING_PATTERN"] = {
                "name": "ALTERNATING_PATTERN",
                "prediction": rev_last_pred,
                "local_confidence": int(min(68, round(50 + alt_rate * 20))),
                "reason": f"Nhịp đảo L/N ({alt_rate*100:.0f}%) -> Bắt {code_to_label(rev_last_pred)}",
            }
        else:
            fb_pred = markov_pred if len(seq) >= 10 else rev_last_pred
            outputs["ALTERNATING_PATTERN"] = {
                "name": "ALTERNATING_PATTERN",
                "prediction": fb_pred,
                "local_confidence": 51,
                "reason": f"Không rõ nhịp đảo ({alt_rate*100:.0f}%) -> {markov_reason}",
            }

        if run_len >= 3:
            rb_pred = opposite_code(last_res)
            outputs["RUN_BREAK"] = {
                "name": "RUN_BREAK",
                "prediction": rb_pred,
                "local_confidence": int(min(68, round(54 + (run_len - 3) * 4))),
                "reason": f"Bệt {run_len} tay -> Bẻ cầu sang {code_to_label(rb_pred)}",
            }
        else:
            fb_pred = markov_pred if len(seq) >= 10 else rev_last_pred
            outputs["RUN_BREAK"] = {
                "name": "RUN_BREAK",
                "prediction": fb_pred,
                "local_confidence": 51,
                "reason": f"Bệt {run_len} < 3 -> {markov_reason}",
            }

        if 2 <= run_len <= 3:
            outputs["RUN_FOLLOW"] = {
                "name": "RUN_FOLLOW",
                "prediction": last_res,
                "local_confidence": 56,
                "reason": f"Bệt {run_len} tay (2-3) -> Theo cầu {code_to_label(last_res)}",
            }
        elif run_len >= 5:
            rf_pred = opposite_code(last_res)
            outputs["RUN_FOLLOW"] = {
                "name": "RUN_FOLLOW",
                "prediction": rf_pred,
                "local_confidence": 58,
                "reason": f"Bệt dài {run_len} >= 5 -> Đảo sang {code_to_label(rf_pred)}",
            }
        else:
            outputs["RUN_FOLLOW"] = {
                "name": "RUN_FOLLOW",
                "prediction": markov_pred,
                "local_confidence": 51,
                "reason": f"Bệt {run_len} < 2 -> {markov_reason}",
            }

        w20 = seq[-20:]
        p_l_20 = (w20.count("L") / len(w20)) if w20 else 0.5
        if p_l_20 >= 0.60:
            outputs["BIAS_MEAN_REVERSION"] = {
                "name": "BIAS_MEAN_REVERSION",
                "prediction": "N",
                "local_confidence": int(min(66, round(52 + (p_l_20 - 0.60) * 60))),
                "reason": f"Tỷ lệ LỚN 20 tay = {p_l_20*100:.0f}% >= 60% -> Hồi quy NHỎ",
            }
        elif p_l_20 <= 0.40:
            outputs["BIAS_MEAN_REVERSION"] = {
                "name": "BIAS_MEAN_REVERSION",
                "prediction": "L",
                "local_confidence": int(min(66, round(52 + (0.40 - p_l_20) * 60))),
                "reason": f"Tỷ lệ LỚN 20 tay = {p_l_20*100:.0f}% <= 40% -> Hồi quy LỚN",
            }
        else:
            outputs["BIAS_MEAN_REVERSION"] = {
                "name": "BIAS_MEAN_REVERSION",
                "prediction": rev_last_pred,
                "local_confidence": 51,
                "reason": f"Tỷ lệ LỚN 20 tay = {p_l_20*100:.0f}% cân bằng -> Reverse Last",
            }

        w12 = seq[-12:]
        p_l_12 = (w12.count("L") / len(w12)) if w12 else 0.5
        if p_l_12 >= 0.58:
            outputs["BIAS_MOMENTUM"] = {
                "name": "BIAS_MOMENTUM",
                "prediction": "L",
                "local_confidence": int(min(65, round(52 + (p_l_12 - 0.58) * 55))),
                "reason": f"Đà LỚN 12 tay = {p_l_12*100:.0f}% >= 58% -> Theo LỚN",
            }
        elif p_l_12 <= 0.42:
            outputs["BIAS_MOMENTUM"] = {
                "name": "BIAS_MOMENTUM",
                "prediction": "N",
                "local_confidence": int(min(65, round(52 + (0.42 - p_l_12) * 55))),
                "reason": f"Đà LỚN 12 tay = {p_l_12*100:.0f}% <= 42% -> Theo NHỎ",
            }
        else:
            outputs["BIAS_MOMENTUM"] = {
                "name": "BIAS_MOMENTUM",
                "prediction": last_res,
                "local_confidence": 51,
                "reason": f"Đà 12 tay = {p_l_12*100:.0f}% trung tính -> Follow Last",
            }

        outputs["MARKOV_TRANSITION"] = {
            "name": "MARKOV_TRANSITION",
            "prediction": markov_pred,
            "local_confidence": int(max(50, min(70, round(markov_conf * 100)))),
            "reason": markov_reason,
        }

        recent_20_logs = [
            x for x in self.logs[-20:]
            if x.get("raw_prediction") in ("L", "N") and x.get("actual") in ("L", "N")
        ]
        wrong_20 = sum(1 for x in recent_20_logs if x["raw_prediction"] != x["actual"])
        wrong_rate_20 = (wrong_20 / len(recent_20_logs)) if recent_20_logs else 0.0

        if self.last_raw_prediction in ("L", "N") and len(recent_20_logs) >= 5 and wrong_rate_20 >= 0.55:
            anti_pred = opposite_code(self.last_raw_prediction)
            outputs["ANTI_RAW"] = {
                "name": "ANTI_RAW",
                "prediction": anti_pred,
                "local_confidence": int(min(67, round(53 + (wrong_rate_20 - 0.55) * 40))),
                "reason": f"Raw sai {wrong_rate_20*100:.0f}% (20 tay) -> Đánh ngược {code_to_label(anti_pred)}",
            }
        else:
            outputs["ANTI_RAW"] = {
                "name": "ANTI_RAW",
                "prediction": rev_last_pred,
                "local_confidence": 50,
                "reason": "Raw chưa thua nhiều -> Fallback Reverse Last",
            }

        bal_pred = "L" if len(seq) % 2 == 0 else "N"
        outputs["RANDOM_BALANCED_FALLBACK"] = {
            "name": "RANDOM_BALANCED_FALLBACK",
            "prediction": bal_pred,
            "local_confidence": 50,
            "reason": f"Balanced fallback theo độ dài chuỗi ({len(seq)}) -> {code_to_label(bal_pred)}",
        }

        extra_outputs = self._run_extra_logics(seq, records if records is not None else self.store.records)
        outputs.update(extra_outputs)

        for name in STRATEGY_NAMES:
            if name not in outputs or outputs[name]["prediction"] not in ("L", "N"):
                outputs[name] = {
                    "name": name,
                    "prediction": bal_pred,
                    "local_confidence": 50,
                    "reason": f"Fallback -> {code_to_label(bal_pred)}",
                }

        return outputs

    def getStrategyStats(self, logs: list[dict], strategy_name: str, window: int) -> dict:
        subset = logs[-window:] if window > 0 else logs
        valid = [
            row
            for row in subset
            if row.get("actual") in ("L", "N")
            and isinstance(row.get("strategy_predictions"), dict)
            and row["strategy_predictions"].get(strategy_name) in ("L", "N")
        ]
        total = len(valid)
        win = sum(1 for row in valid if row["strategy_predictions"][strategy_name] == row["actual"])
        loss = total - win
        win_rate = (win / total) if total > 0 else 0.0
        return {
            "strategy": strategy_name,
            "total": total,
            "win": win,
            "loss": loss,
            "win_rate": round(win_rate, 4),
        }

    def _strategy_loss_streak(self, logs: list[dict], strategy_name: str) -> int:
        streak = 0
        for row in reversed(logs):
            pred = (row.get("strategy_predictions") or {}).get(strategy_name)
            act = row.get("actual")
            if pred in ("L", "N") and act in ("L", "N"):
                if pred != act:
                    streak += 1
                else:
                    break
        return streak

    def _score_strategy(self, logs: list[dict], strategy_name: str) -> dict:
        s20 = self.getStrategyStats(logs, strategy_name, 20)
        s50 = self.getStrategyStats(logs, strategy_name, 50)
        s100 = self.getStrategyStats(logs, strategy_name, 100)
        loss_streak = self._strategy_loss_streak(logs, strategy_name)

        wr20 = s20["win_rate"] if s20["total"] > 0 else 0.50
        wr50 = s50["win_rate"] if s50["total"] > 0 else wr20
        wr100 = s100["win_rate"] if s100["total"] > 0 else wr50

        score = 0.50 * wr20 + 0.35 * wr50 + 0.15 * wr100

        if strategy_name == "RANDOM_BALANCED_FALLBACK":
            score -= 0.15
        if s20["total"] < 10:
            score -= 0.05
        if s50["total"] < 25:
            score -= 0.05
        if loss_streak >= 3:
            score -= 0.07
        if s20["total"] > 0 and wr20 < 0.45:
            score -= 0.10
        if s50["total"] > 0 and wr50 < 0.48:
            score -= 0.05
        if s20["total"] >= 5 and wr20 >= 0.55:
            score += 0.05
        if s50["total"] >= 10 and wr50 >= 0.53:
            score += 0.05

        eligible = (
            strategy_name != "RANDOM_BALANCED_FALLBACK"
            and ((s20["total"] >= 10) or (s50["total"] >= 25))
            and (score >= 0.50)
        )

        return {
            "strategy": strategy_name,
            "performance_score": round(score, 4),
            "eligible": eligible,
            "loss_streak": loss_streak,
            "stats_20": s20,
            "stats_50": s50,
            "stats_100": s100,
        }

    def selectChampionStrategy(self, logs: list[dict]) -> tuple[str, dict[str, dict]]:
        scored_map = {name: self._score_strategy(logs, name) for name in STRATEGY_NAMES}
        eligible_list = [info for info in scored_map.values() if info["eligible"]]
        best_candidate = max(eligible_list, key=lambda x: x["performance_score"]) if eligible_list else None

        cur_champ = self.locked_champion
        if cur_champ in scored_map and cur_champ != "RANDOM_BALANCED_FALLBACK":
            cur_info = scored_map[cur_champ]
            cur_wr20 = cur_info["stats_20"]["win_rate"] if cur_info["stats_20"]["total"] > 0 else 0.5
            cur_streak = cur_info["loss_streak"]

            keep_old = (cur_streak < 3) and (cur_wr20 >= 0.48) and cur_info["eligible"]
            allow_switch = False
            if best_candidate and best_candidate["strategy"] != cur_champ:
                gain = best_candidate["performance_score"] - cur_info["performance_score"]
                if (not cur_info["eligible"]) or gain >= 0.06 or cur_streak >= 2 or (cur_info["stats_20"]["total"] >= 5 and cur_wr20 < 0.45):
                    allow_switch = True

            if keep_old and not allow_switch:
                return cur_champ, scored_map

        if best_candidate:
            self.locked_champion = best_candidate["strategy"]
            return self.locked_champion, scored_map

        markov_s20 = scored_map["MARKOV_TRANSITION"]["stats_20"]
        if markov_s20["total"] >= 5:
            self.locked_champion = "MARKOV_TRANSITION"
            return "MARKOV_TRANSITION", scored_map

        self.locked_champion = "REVERSE_LAST"
        return "REVERSE_LAST", scored_map

    def _overall_loss_streak(self, logs: list[dict]) -> int:
        streak = 0
        for row in reversed(logs):
            pred = row.get("final_prediction")
            act = row.get("actual")
            if pred in ("L", "N") and act in ("L", "N"):
                if pred != act:
                    streak += 1
                else:
                    break
        return streak

    def _overall_win_rate(self, logs: list[dict], window: int) -> tuple[float, int]:
        sub = [
            r for r in logs[-window:]
            if r.get("final_prediction") in ("L", "N") and r.get("actual") in ("L", "N")
        ]
        if not sub:
            return 0.5, 0
        wins = sum(1 for r in sub if r["final_prediction"] == r["actual"])
        return wins / len(sub), len(sub)

    def evaluate_last_15_predictions(self) -> dict:
        recent_15 = [
            r for r in self.logs
            if r.get("final_prediction") in ("L", "N") and r.get("actual") in ("L", "N")
        ][-15:]

        count = len(recent_15)
        wins = sum(1 for r in recent_15 if r["final_prediction"] == r["actual"])
        losses = count - wins
        rate = round((wins / count) * 100) if count > 0 else 0

        streak_loss = 0
        for r in reversed(recent_15):
            if r["final_prediction"] != r["actual"]:
                streak_loss += 1
            else:
                break

        pick_l_15 = sum(1 for r in recent_15 if r["final_prediction"] == "L")
        pick_n_15 = sum(1 for r in recent_15 if r["final_prediction"] == "N")
        skew_diff = pick_l_15 - pick_n_15
        is_skewed_15 = (count >= 6) and (abs(skew_diff) >= 5)

        verdict = "CHỜ ĐỦ MẪU"
        should_follow = False
        should_skip = False
        reason = "Cần thêm dữ liệu dự đoán (tối thiểu 5-15 phiên) để đánh giá nên bám hay bỏ qua."

        if streak_loss >= 2:
            verdict = "NÊN BỎ QUA"
            should_skip = True
            reason = f"Đang gãy liên tiếp {streak_loss} tay trong 15 phiên -> Nên bỏ qua, chờ cầu ổn định lại."
        elif count >= 6 and rate <= 40:
            verdict = "NÊN BỎ QUA"
            should_skip = True
            reason = f"15 phiên đạt {wins}/{count} ({rate}%) -> Hiệu suất thấp, nên bỏ qua."
        elif count >= 5 and rate >= 60 and not is_skewed_15:
            verdict = "NÊN BÁM"
            should_follow = True
            reason = f"15 phiên đạt {wins}/{count} ({rate}%), cân bằng tốt ({pick_l_15}L/{pick_n_15}N) -> Nên bám."
        elif count > 0:
            verdict = "CÂN NHẮC"
            reason = (
                f"15 phiên hơi nghiêng {'LỚN' if skew_diff > 0 else 'NHỎ'} ({pick_l_15}L/{pick_n_15}N) -> Đã bật tự cân bằng chống nghiêng."
                if is_skewed_15
                else f"15 phiên hiện tại {wins}/{count} ({rate}%) -> Vào nhẹ và quan sát thêm."
            )

        return {
            "count": count,
            "wins": wins,
            "losses": losses,
            "rate": rate,
            "streak_loss": streak_loss,
            "pick_lon_15": pick_l_15,
            "pick_nho_15": pick_n_15,
            "skew_diff": skew_diff,
            "is_skewed_15": is_skewed_15,
            "verdict": verdict,
            "should_follow": should_follow,
            "should_skip": should_skip,
            "reason": reason,
        }

    def _calc_anti_phase_and_reverse_rates(self, logs: list[dict]) -> dict:
        recent_20 = [
            r for r in logs[-20:]
            if r.get("final_prediction") in ("L", "N") and r.get("actual") in ("L", "N")
        ]
        anti_lon = 0.0
        anti_nho = 0.0
        wrong_20 = 0
        if recent_20:
            for r in recent_20:
                pred = r["final_prediction"]
                act = r["actual"]
                if pred != act:
                    wrong_20 += 1
                    if pred == "L":
                        anti_nho += 1.0
                    elif pred == "N":
                        anti_lon += 1.0

        wrong_rate_20 = (wrong_20 / len(recent_20)) if recent_20 else 0.0
        if wrong_rate_20 >= 0.55 and wrong_20 > 0:
            anti_lon = round(anti_lon / wrong_20, 4)
            anti_nho = round(anti_nho / wrong_20, 4)
        else:
            anti_lon = 0.0
            anti_nho = 0.0

        valid_all = [
            r for r in logs[-100:]
            if r.get("final_prediction") in ("L", "N") and r.get("actual") in ("L", "N")
        ]
        if valid_all:
            normal_wins = sum(1 for r in valid_all if r["final_prediction"] == r["actual"])
            reverse_wins = sum(1 for r in valid_all if opposite_code(r["final_prediction"]) == r["actual"])
            normal_win_rate = round(normal_wins / len(valid_all), 4)
            reverse_win_rate = round(reverse_wins / len(valid_all), 4)
        else:
            normal_win_rate = 0.5
            reverse_win_rate = 0.5

        return {
            "wrong_rate_20": round(wrong_rate_20, 4),
            "anti_lon": anti_lon,
            "anti_nho": anti_nho,
            "normal_win_rate": normal_win_rate,
            "reverse_win_rate": reverse_win_rate,
        }

    def record_prediction_for_round(self, round_id: str, final_pred: str, champion_name: str, strategy_preds: dict[str, str]):
        r_str = str(round_id)
        if self.pending_round and self.pending_round.get("round") == r_str:
            return
        self.last_raw_prediction = final_pred
        self.pending_round = {
            "round": r_str,
            "actual": None,
            "raw_prediction": final_pred,
            "final_prediction": final_pred,
            "champion_strategy": champion_name,
            "strategy_predictions": dict(strategy_preds),
            "strategy_correct": {},
        }
        self.save_logs()

    def settle_round_actual(self, round_id: str, actual_code: str) -> dict | None:
        if actual_code not in ("L", "N"):
            return None
        r_str = str(round_id)

        if self.pending_round and self.pending_round.get("round") == r_str:
            entry = dict(self.pending_round)
            entry["actual"] = actual_code
            entry["is_win"] = (entry.get("final_prediction") == actual_code)
            entry["strategy_correct"] = {
                k: (v == actual_code) for k, v in entry.get("strategy_predictions", {}).items()
            }
            self.logs.append(entry)
            self.logs = self.logs[-MAX_STRATEGY_LOGS:]
            self.pending_round = None
            self.save_logs()
            return entry

        for row in reversed(self.logs):
            if row.get("round") == r_str and row.get("actual") not in ("L", "N"):
                row["actual"] = actual_code
                row["is_win"] = (row.get("final_prediction") == actual_code)
                row["strategy_correct"] = {
                    k: (v == actual_code) for k, v in row.get("strategy_predictions", {}).items()
                }
                self.save_logs()
                return row

        return None

    def get_settled_counts(self) -> tuple[int, int]:
        valid = [
            r for r in self.logs
            if r.get("final_prediction") in ("L", "N") and r.get("actual") in ("L", "N")
        ]
        wins = sum(1 for r in valid if r["final_prediction"] == r["actual"])
        losses = len(valid) - wins
        return wins, losses

    def evaluate_next_round(self, round_id: str) -> dict:
        r_str = str(round_id)
        if self.pending_round and self.pending_round.get("round") == r_str and self.pending_round.get("cached_eval"):
            return self.pending_round["cached_eval"]

        records = self.store.records
        seq = [r["ma_cau"] for r in records if r["ma_cau"] in ("L", "N")]
        win_1_8 = analyze_windows_1_to_8(records)
        cau_info = self.cau_analyzer.analyze(records)
        real_kb_info = self.store.query_real_pattern(seq)
        p15_info = self.evaluate_last_15_predictions()

        strat_objs = self.run_all_strategies(seq, records)
        strat_preds = {k: v["prediction"] for k, v in strat_objs.items()}

        champion_name, scored_map = self.selectChampionStrategy(self.logs)
        champ_pred = strat_preds.get(champion_name) or strat_preds["MARKOV_TRANSITION"]

        wr20, tot20 = self._overall_win_rate(self.logs, 20)
        wr50, tot50 = self._overall_win_rate(self.logs, 50)
        loss_streak = self._overall_loss_streak(self.logs)
        anti_rev_info = self._calc_anti_phase_and_reverse_rates(self.logs)

        recovery_mode = bool(
            (tot50 >= 5 and wr50 < 0.45)
            or (tot20 >= 5 and wr20 < 0.40)
            or (loss_streak >= 5)
        )

        strong_1_1 = (cau_info.get("nhom_cau") == "CAU_1_1") and (cau_info.get("conf", 0) >= 0.72)
        reverse_mode = bool(
            not strong_1_1
            and (
                (tot20 >= 20 and wr20 < 0.45)
                or ((anti_rev_info["reverse_win_rate"] - anti_rev_info["normal_win_rate"]) >= 0.15 and tot20 >= 10)
            )
        )

        if recovery_mode:
            weights_cfg = {
                "run": 0.5,
                "pattern": 0.6 if strong_1_1 else 0.4,
                "ema": 0.7,
                "bias": 1.0,
                "hotcold": 0.9,
                "anti_phase": 1.2 if strong_1_1 else 1.5,
                "min_gap": 0.15,
            }
        else:
            weights_cfg = {
                "run": 1.0,
                "pattern": 1.2 if strong_1_1 else 1.0,
                "ema": 1.0,
                "bias": 1.0,
                "hotcold": 1.0,
                "anti_phase": 0.6 if anti_rev_info["wrong_rate_20"] >= 0.55 else 0.0,
                "min_gap": 0.05,
            }

        score_L = 0.0
        score_N = 0.0

        champ_weight = 1.6 if not recovery_mode else 1.1
        if champ_pred == "L":
            score_L += champ_weight
        else:
            score_N += champ_weight

        for s_name in ("RUN_BREAK", "RUN_FOLLOW"):
            if strat_preds[s_name] == "L":
                score_L += 0.6 * weights_cfg["run"]
            else:
                score_N += 0.6 * weights_cfg["run"]

        if strat_preds["ALTERNATING_PATTERN"] == "L":
            score_L += 0.5 * weights_cfg["pattern"]
        else:
            score_N += 0.5 * weights_cfg["pattern"]

        if cau_info["du_doan"] == "L":
            score_L += 0.7 * weights_cfg["pattern"]
        else:
            score_N += 0.7 * weights_cfg["pattern"]

        if strat_preds["MARKOV_TRANSITION"] == "L":
            score_L += 0.7 * weights_cfg["ema"]
        else:
            score_N += 0.7 * weights_cfg["ema"]

        for s_name in ("BIAS_MEAN_REVERSION", "BIAS_MOMENTUM"):
            if strat_preds[s_name] == "L":
                score_L += 0.5 * weights_cfg["bias"]
            else:
                score_N += 0.5 * weights_cfg["bias"]

        for s_name in (
            "LOGIC_1_PARITY_SUM",
            "LOGIC_2_EVEN_ODD_BIAS",
            "LOGIC_3_STDDEV_BAND",
            "LOGIC_4_PATTERN_MATCH",
            "LOGIC_5_WEIGHTED_SUM",
            "LOGIC_7_QUAD_STREAK",
            "LOGIC_8_LONG_MEAN_DIFF",
            "LOGIC_11_QUAD_PATTERN",
            "LOGIC_17_ZSCORE_SPIKE",
            "LOGIC_21_MULTI_WINDOW_VOTE",
            "ROAD_EXTRA_PATTERNS",
        ):
            if strat_preds[s_name] == "L":
                score_L += 0.35 * weights_cfg["pattern"]
            else:
                score_N += 0.35 * weights_cfg["pattern"]

        w20_seq = seq[-20:]
        hot_ratio_L = (w20_seq.count("L") / len(w20_seq)) if w20_seq else 0.5
        hot_pred = "N" if hot_ratio_L >= 0.55 else ("L" if hot_ratio_L <= 0.45 else champ_pred)
        if hot_pred == "L":
            score_L += 0.5 * weights_cfg["hotcold"]
        else:
            score_N += 0.5 * weights_cfg["hotcold"]

        if anti_rev_info["wrong_rate_20"] >= 0.55 and weights_cfg["anti_phase"] > 0:
            score_L += anti_rev_info["anti_lon"] * weights_cfg["anti_phase"]
            score_N += anti_rev_info["anti_nho"] * weights_cfg["anti_phase"]

        total_score = max(1e-6, score_L + score_N)
        gap = abs(score_L - score_N) / total_score

        forced_prediction = gap < weights_cfg["min_gap"]
        base_pred = champ_pred if forced_prediction else ("L" if score_L >= score_N else "N")

        anti_skew_active = False
        if p15_info["is_skewed_15"]:
            anti_skew_active = True
            if gap < 0.10:
                base_pred = "N" if p15_info["skew_diff"] > 0 else "L"

        final_code = opposite_code(base_pred) if reverse_mode else base_pred
        if final_code not in ("L", "N"):
            final_code = "L" if len(seq) % 2 == 0 else "N"

        if recovery_mode and reverse_mode:
            engine_mode = "Recovery + Reverse Mode"
        elif recovery_mode:
            engine_mode = "Recovery Mode"
        elif reverse_mode:
            engine_mode = "Reverse Mode"
        elif forced_prediction:
            engine_mode = "Forced Prediction"
        else:
            engine_mode = "Normal"

        champ_info = scored_map.get(champion_name, {})
        c_s20 = champ_info.get("stats_20", {"win_rate": 0.5, "total": 0})
        c_s50 = champ_info.get("stats_50", {"win_rate": 0.5, "total": 0})
        c_wr20 = c_s20.get("win_rate", 0.5)
        c_wr50 = c_s50.get("win_rate", 0.5)
        c_tot20 = c_s20.get("total", 0)
        c_streak = champ_info.get("loss_streak", 0)

        model_confidence = (
            50.0
            + max(0.0, c_wr20 - 0.50) * 100.0
            + max(0.0, c_wr50 - 0.50) * 50.0
        )

        if c_tot20 < 10:
            model_confidence -= 5.0
        if c_streak >= 3:
            model_confidence -= 8.0
        if c_tot20 > 0 and c_wr20 < 0.48:
            model_confidence -= 8.0
        if c_s50.get("total", 0) > 0 and c_wr50 < 0.50:
            model_confidence -= 5.0
        if recovery_mode:
            model_confidence -= 6.0

        model_confidence = max(45.0, min(75.0, model_confidence))

        recent_wr_for_disp = wr20 if tot20 > 0 else c_wr20
        if (tot20 >= 5 and recent_wr_for_disp < 0.45) or recovery_mode:
            display_conf = min(58.0, model_confidence + 2.0)
        else:
            if model_confidence < 55:
                display_conf = min(58.0, model_confidence + 3.0)
            elif model_confidence < 65:
                display_conf = min(68.0, model_confidence + 5.0)
            else:
                display_conf = min(78.0, model_confidence + 6.0)

        display_conf = min(78.0, round(display_conf, 1))

        eff_wr = wr20 if tot20 >= 5 else c_wr20
        if recovery_mode:
            status_label = "NGUY HIỂM" if eff_wr < 0.35 else "YẾU"
        elif model_confidence >= 65 and c_wr20 >= 0.55 and eff_wr >= 0.50:
            status_label = "MẠNH"
        elif model_confidence >= 58 and eff_wr >= 0.48:
            status_label = "TRUNG BÌNH"
        elif model_confidence >= 50:
            status_label = "YẾU"
        else:
            status_label = "NGUY HIỂM"

        if c_tot20 < 10 and status_label in ("MẠNH", "TRUNG BÌNH"):
            status_label = "YẾU"

        prob_L_pct = round(display_conf if final_code == "L" else (100.0 - display_conf), 1)
        prob_N_pct = round(100.0 - prob_L_pct, 1)

        chot = code_to_label(final_code)
        chot_chi_tiet = mo_ta_lon_nho_chi_tiet(final_code)

        self.record_prediction_for_round(r_str, final_code, champion_name, strat_preds)

        result_obj = {
            "chot_cuoi": chot,
            "chot_chi_tiet": chot_chi_tiet,
            "ma_chot": final_code,
            "tin_cay": display_conf,
            "model_confidence": round(model_confidence, 1),
            "display_confidence": display_conf,
            "status_danh_gia": status_label,
            "engine_mode": engine_mode,
            "champion_strategy": champion_name,
            "recovery_mode": recovery_mode,
            "reverse_mode": reverse_mode,
            "anti_skew_active": anti_skew_active,
            "anti_lon": anti_rev_info["anti_lon"],
            "anti_nho": anti_rev_info["anti_nho"],
            "normal_win_rate": anti_rev_info["normal_win_rate"],
            "reverse_win_rate": anti_rev_info["reverse_win_rate"],
            "prob_L": prob_L_pct,
            "prob_N": prob_N_pct,
            "win_1_8": win_1_8,
            "phan_tich_15_phien": p15_info,
            "real_kb": real_kb_info,
            "cau_info": cau_info,
            "strategies": strat_objs,
            "weights_cfg": weights_cfg,
            "_debug_strategy_rankings": scored_map,
        }

        if self.pending_round and self.pending_round.get("round") == r_str:
            self.pending_round["cached_eval"] = result_obj

        return result_obj


# ==========================================
# 5. TRẠNG THÁI SHARED & VÒNG LẶP CHẠY NỀN 24/7
# ==========================================
store = RealDataStore1000(REAL_DB_FILE)
engine = AdvancedMultiStrategyEngine(store, STRATEGY_LOG_FILE)

_init_w, _init_l = engine.get_settled_counts()

STATE_LOCK = threading.Lock()
LIVE_STATE = {
    "trang_thai_hoc": f"{len(store.records)}/{MIN_LEARN_RECORDS} phiên thật",
    "phien_ke_tiep": {},
    "ket_qua_gan_nhat": {},
    "thong_ke_thang_thua": {
        "tong_thang": _init_w,
        "tong_thua": _init_l,
    },
    "phan_tich_15_phien": engine.evaluate_last_15_predictions(),
    "thong_bao_tach_roi": {
        "thong_bao_1_ket_qua": "",
        "thong_bao_2_thang_thua": f"Tổng thắng: {_init_w} | Tổng thua: {_init_l}",
        "thong_bao_3_phien_ke_tiep": f"Đang học dữ liệu thật: {len(store.records)}/{MIN_LEARN_RECORDS} phiên (Chưa mở phân tích)",
    },
}


def background_worker():
    last_current_issue = None
    win_count, lose_count = engine.get_settled_counts()

    while True:
        try:
            current_info, latest_items = fetch_current_and_latest()
            cur_issue = current_info.get("current_issue", "")
            new_real_rows = store.add_new_real_records(latest_items)
            total_real = len(store.records)

            for row in new_real_rows:
                actual_code = row["ma_cau"]
                settled_entry = engine.settle_round_actual(row["ma_phien"], actual_code)

                tb1 = f"Phiên {row['ma_phien']}: {row['ket_qua']} -> {row['lon_nho_chi_tiet']}"

                if settled_entry is not None:
                    win_count, lose_count = engine.get_settled_counts()

                tb2 = f"Tổng thắng: {win_count} | Tổng thua: {lose_count}"
                p15_now = engine.evaluate_last_15_predictions()

                with STATE_LOCK:
                    LIVE_STATE["trang_thai_hoc"] = f"{total_real}/{MIN_LEARN_RECORDS} phiên thật"
                    LIVE_STATE["ket_qua_gan_nhat"] = row
                    LIVE_STATE["thong_ke_thang_thua"] = {
                        "tong_thang": win_count,
                        "tong_thua": lose_count,
                    }
                    LIVE_STATE["phan_tich_15_phien"] = p15_now
                    LIVE_STATE["thong_bao_tach_roi"]["thong_bao_1_ket_qua"] = tb1
                    LIVE_STATE["thong_bao_tach_roi"]["thong_bao_2_thang_thua"] = tb2

            if cur_issue and cur_issue != last_current_issue:
                last_current_issue = cur_issue

                if not store.is_ready_to_predict():
                    wait_msg = (
                        f"Phiên kế tiếp: {cur_issue}\n"
                        f"Trạng thái: Đang học dữ liệu thật ({total_real}/{MIN_LEARN_RECORDS} phiên) - Đủ 30 phiên sẽ bắt đầu phân tích"
                    )
                    with STATE_LOCK:
                        LIVE_STATE["trang_thai_hoc"] = f"{total_real}/{MIN_LEARN_RECORDS} phiên thật"
                        LIVE_STATE["phien_ke_tiep"] = {
                            "ma_phien": cur_issue,
                            "trang_thai": "DANG_HOC_DU_LIEU",
                            "da_hoc": f"{total_real}/{MIN_LEARN_RECORDS}",
                        }
                        LIVE_STATE["thong_bao_tach_roi"]["thong_bao_3_phien_ke_tiep"] = wait_msg
                else:
                    pred = engine.evaluate_next_round(cur_issue)
                    cau = pred["cau_info"]
                    p15_now = pred["phan_tich_15_phien"]

                    tb3 = (
                        f"Phiên kế tiếp: {cur_issue}\n"
                        f"Dự đoán: {pred['chot_chi_tiet']}\n"
                        f"Tỉ lệ: {pred['tin_cay']}% | Mode: {pred['engine_mode']}\n"
                        f"Champion: {pred['champion_strategy']} | Trạng thái: {pred['status_danh_gia']}\n"
                        f"15P: {p15_now['wins']}/{p15_now['count']} ({p15_now['rate']}%) - {p15_now['verdict']}\n"
                        f"Dạng cầu: {cau['dang_cau']}"
                    )

                    with STATE_LOCK:
                        LIVE_STATE["trang_thai_hoc"] = f"{total_real}/{MAX_REAL_RECORDS} phiên thật (Sẵn sàng)"
                        LIVE_STATE["phan_tich_15_phien"] = p15_now
                        LIVE_STATE["phien_ke_tiep"] = {
                            "ma_phien": cur_issue,
                            "bat_dau": current_info.get("current_start", ""),
                            "ket_thuc_du_kien": current_info.get("current_end", ""),
                            "du_doan": pred["chot_cuoi"],
                            "du_doan_chi_tiet": pred["chot_chi_tiet"],
                            "ti_le": f"{pred['tin_cay']}%",
                            "model_confidence": pred["model_confidence"],
                            "display_confidence": pred["display_confidence"],
                            "status": pred["status_danh_gia"],
                            "mode": pred["engine_mode"],
                            "champion_strategy": pred["champion_strategy"],
                            "recovery_mode": pred["recovery_mode"],
                            "reverse_mode": pred["reverse_mode"],
                            "anti_skew_active": pred["anti_skew_active"],
                            "anti_lon": pred["anti_lon"],
                            "anti_nho": pred["anti_nho"],
                            "normal_win_rate": pred["normal_win_rate"],
                            "reverse_win_rate": pred["reverse_win_rate"],
                            "phan_tich_15_phien": p15_now,
                            "ti_le_chi_tiet": {
                                "lon_5_9": f"{pred['prob_L']}%",
                                "nho_0_4": f"{pred['prob_N']}%",
                            },
                            "dang_cau": cau["dang_cau"],
                            "loai_cau": {
                                "ten_cau": cau["ten_cau"],
                                "dang_cau": cau["dang_cau"],
                                "nhip_cau": cau["nhip_cau"],
                                "bo_loc_chong_loan": cau["trang_thai_cau"],
                                "entropy": cau["entropy"],
                                "chuoi_15_phien": cau["chuoi_15"],
                            },
                            "thong_ke_1_den_8_phien": pred["win_1_8"],
                            "chi_tiet_thuat_toan": {
                                "kho_1000_that": pred["real_kb"],
                                "phan_biet_cau": cau,
                                "chien_thuat": pred["strategies"],
                                "trong_so_che_do": pred["weights_cfg"],
                                "thong_ke_15_phien": p15_now,
                            },
                            "du_lieu_hoc_that": f"{total_real}/{MAX_REAL_RECORDS}",
                        }
                        LIVE_STATE["thong_bao_tach_roi"]["thong_bao_3_phien_ke_tiep"] = tb3
        except Exception:
            pass

        time.sleep(POLL_INTERVAL)


threading.Thread(target=background_worker, daemon=True).start()


# ==========================================
# 6. CÁC ENDPOINT API TRẢ VỀ LINK JSON
# ==========================================
@app.route("/", methods=["GET"])
@app.route("/api/predict", methods=["GET"])
def api_predict():
    with STATE_LOCK:
        return jsonify({
            "status": "online",
            "cap_nhat_luc": now_str(),
            "trang_thai_hoc": LIVE_STATE["trang_thai_hoc"],
            "phien_ke_tiep": LIVE_STATE["phien_ke_tiep"],
            "thong_ke_thang_thua": LIVE_STATE["thong_ke_thang_thua"],
            "phan_tich_15_phien": LIVE_STATE["phan_tich_15_phien"],
            "ket_qua_gan_nhat": LIVE_STATE["ket_qua_gan_nhat"],
            "thong_bao_tach_roi": LIVE_STATE["thong_bao_tach_roi"],
        })


@app.route("/api/history", methods=["GET"])
def api_history():
    return jsonify({
        "tong_so_phien_that": len(store.records),
        "toi_thieu_de_phan_tich": MIN_LEARN_RECORDS,
        "du_lieu_30_phien_gan_nhat": store.records[-30:],
        "locked_champion": engine.locked_champion,
        "so_log_chien_thuat": len(engine.logs),
        "phan_tich_15_phien": engine.evaluate_last_15_predictions(),
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)