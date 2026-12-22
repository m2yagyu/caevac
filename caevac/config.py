"""設定ファイル（YAML）の読み込み．既定値にユーザ設定を上書きする．"""
from __future__ import annotations

import copy
import difflib
from pathlib import Path
from typing import Any

import yaml

DEFAULTS: dict[str, Any] = {
    "name": "run",
    "seed": 0,
    "geometry": {},
    "pedestrians": {
        "number": None,      # 人数（density と排他）
        "density": None,     # 歩行可能な床セルに対する初期密度 (0, 1]
        "region": None,      # [y0, y1, x0, x1]（半開区間）に配置を限定．null なら床全体
    },
    "model": {
        "neighborhood": "von_neumann",  # von_neumann (4+停止) / moore (8+停止)
        "ff_metric": "moore",           # 静的FFの距離: moore / manhattan / euclidean
        "k_S": 2.0,                     # 静的FFの感度
        "k_D": 1.0,                     # 動的FFの感度
        "alpha": 0.3,                   # ボソン拡散確率
        "delta": 0.3,                   # ボソン減衰確率
        "mu": 0.0,                      # 摩擦パラメータ（競合時に誰も動かない確率）
        "self_trace": "none",           # 自分の足跡の扱い: none / burstedde / burstedde_clamp / exact / last
        "exit_trace": False,            # 出口から出る人も出口セルに足跡を残すか
        "boson_boundary": "stay",       # 壁・領域外へ拡散するボソン: stay / absorb / absorb_exit / absorb_walls
        "boson_decay": "binomial",      # 減衰の規則: binomial / kirchner_loop
        "max_bosons": None,             # 1 セルのボソン数の上限（null なら上限なし）
    },
    "simulation": {
        "max_steps": 10000,
        "record_trajectory": False,     # 全ステップの位置を保存（アニメ用）
        "record_dynamic_field": False,  # 全ステップの D を保存（大きくなるので注意）
    },
    "output": {
        "dir": "results",
    },
}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _key(d, p: str):
    """リストに対しては数字をインデックスとして扱う（例: geometry.room.exits.0.width）．"""
    return int(p) if isinstance(d, list) else p


def set_dotted(cfg: dict, key: str, value: Any) -> None:
    """'model.k_S' のようなキーで値を設定する．"""
    *parents, last = key.split(".")
    d = cfg
    for p in parents:
        d = d[int(p)] if isinstance(d, list) else d.setdefault(p, {})
    d[_key(d, last)] = value


def get_dotted(cfg: dict, key: str) -> Any:
    d = cfg
    for p in key.split("."):
        d = d[_key(d, p)]
    return d


class ConfigError(ValueError):
    """設定ファイルの誤り．学生が読んで直せるメッセージを持つ．"""


_HINT = "（全角の文字・空白が混ざっていないか，コロンの後に半角スペースがあるかを確認してください）"

# geometry は DEFAULTS が空なので，使えるキーを別に定義する
_GEOMETRY_KEYS = {"room", "map_file"}
_ROOM_KEYS = {"width", "height", "exits"}
_EXIT_KEYS = {"side", "center", "width"}

# 型の決まり: キー -> (判定関数, 説明)
_INT = (lambda v: isinstance(v, int) and not isinstance(v, bool), "整数")
_NUM = (lambda v: isinstance(v, (int, float)) and not isinstance(v, bool), "数値")
_BOOL = (lambda v: isinstance(v, bool), "true または false")
_STR = (lambda v: isinstance(v, str), "文字列")
_TYPES = {
    "name": _STR, "seed": _INT,
    "model.neighborhood": _STR, "model.ff_metric": _STR,
    "model.k_S": _NUM, "model.k_D": _NUM, "model.alpha": _NUM,
    "model.delta": _NUM, "model.mu": _NUM, "model.self_trace": _STR, "model.exit_trace": _BOOL, "model.boson_boundary": _STR,
    "simulation.max_steps": _INT,
    "simulation.record_trajectory": _BOOL, "simulation.record_dynamic_field": _BOOL,
    "output.dir": _STR,
}


def _unknown(key: str, allowed) -> ConfigError:
    near = difflib.get_close_matches(key.split(".")[-1], list(allowed), n=1, cutoff=0.5)
    hint = f"．もしかして '{near[0]}' ですか？" if near else ""
    return ConfigError(f"設定に知らない項目 '{key}' があります{hint}"
                       f"（使える項目: {', '.join(sorted(allowed))}）")


def _check_keys(d: dict, ref: dict, prefix: str = "") -> None:
    for k, v in d.items():
        key = f"{prefix}{k}"
        if k not in ref and prefix == "" and k == "physical":
            raise ConfigError("'physical'（dt, cell_size）は廃止しました．計算本体はステップ・セル単位だけで動きます．"
                              "秒・メートルへの換算は analysis 側（--sec-per-step, --m-per-cell）で行います．"
                              "設定ファイルから physical の行を削除してください")
        if k not in ref:
            # 別のまとまりの中の項目を，字下げせずに書いてしまった場合
            home = [s for s, sub in ref.items() if isinstance(sub, dict) and k in sub]
            if home:
                raise ConfigError(f"'{key}' は '{prefix}{home[0]}:' の下に字下げして書く項目です"
                                  f"（例: {home[0]}:\n  {k}: ...）")
            raise _unknown(key, ref.keys())
        if isinstance(ref[k], dict) and ref[k]:
            if not isinstance(v, dict):
                raise ConfigError(f"'{key}' の下には項目を字下げして書いてください（今の値: {v!r}）")
            _check_keys(v, ref[k], key + ".")


def _check_geometry(g) -> None:
    if not isinstance(g, dict):
        raise ConfigError(f"'geometry' の下には room か map_file を字下げして書いてください（今の値: {g!r}）")
    for k in g:
        if k not in _GEOMETRY_KEYS:
            raise _unknown(f"geometry.{k}", _GEOMETRY_KEYS)
    room = g.get("room")
    if room is None:
        return
    if not isinstance(room, dict):
        raise ConfigError("'geometry.room' の下には width, height, exits を字下げして書いてください")
    for k in room:
        if k not in _ROOM_KEYS:
            raise _unknown(f"geometry.room.{k}", _ROOM_KEYS)
    for k in ("width", "height"):
        if k in room and not _INT[0](room[k]):
            raise ConfigError(f"geometry.room.{k} は整数で書いてください（今の値: {room[k]!r}）{_HINT}")
    exits = room.get("exits", [])
    if not isinstance(exits, list) or not exits:
        raise ConfigError("geometry.room.exits には出口を1つ以上，'- {side: right, center: 5, width: 1}' のように書いてください")
    for i, ex in enumerate(exits):
        if not isinstance(ex, dict):
            raise ConfigError(f"geometry.room.exits の {i} 番目の書き方が正しくありません（今の値: {ex!r}）{_HINT}")
        for k in ex:
            if k not in _EXIT_KEYS:
                raise _unknown(f"geometry.room.exits.{i}.{k}", _EXIT_KEYS)
        for k in ("center", "width"):
            if k in ex and not _INT[0](ex[k]):
                raise ConfigError(f"geometry.room.exits.{i}.{k} は整数で書いてください（今の値: {ex[k]!r}）{_HINT}")
        if ex.get("side") not in ("left", "right", "top", "bottom"):
            raise ConfigError(f"geometry.room.exits.{i}.side は left / right / top / bottom のどれかにしてください"
                              f"（今の値: {ex.get('side')!r}）")


def validate(cfg: dict) -> None:
    """設定の誤り（知らない項目，型の誤り，範囲外の値）を見つけたら ConfigError を出す．"""
    _check_keys({k: v for k, v in cfg.items() if k != "geometry"}, DEFAULTS)
    _check_geometry(cfg.get("geometry", {}))
    for key, (ok, desc) in _TYPES.items():
        v = get_dotted(cfg, key)
        if not ok(v):
            raise ConfigError(f"{key} は{desc}で書いてください（今の値: {v!r}）{_HINT}")
    m = cfg["model"]
    if m["neighborhood"] not in ("von_neumann", "moore"):
        raise ConfigError(f"model.neighborhood は von_neumann か moore にしてください（今の値: {m['neighborhood']!r}）")
    if m["ff_metric"] not in ("moore", "manhattan", "euclidean"):
        raise ConfigError(f"model.ff_metric は moore / manhattan / euclidean のどれかにしてください（今の値: {m['ff_metric']!r}）")
    if m["self_trace"] not in ("none", "burstedde", "burstedde_clamp", "exact", "last"):
        raise ConfigError("model.self_trace は none / burstedde / burstedde_clamp / exact / last のどれかにしてください"
                          f"（今の値: {m['self_trace']!r}）")
    if m["boson_boundary"] not in ("stay", "absorb", "absorb_exit", "absorb_walls"):
        raise ConfigError("model.boson_boundary は stay / absorb / absorb_exit / absorb_walls のどれかにしてください"
                          f"（今の値: {m['boson_boundary']!r}）")
    if m["boson_decay"] not in ("binomial", "kirchner_loop"):
        raise ConfigError(f"model.boson_decay は binomial か kirchner_loop にしてください（今の値: {m['boson_decay']!r}）")
    if m["max_bosons"] is not None and not (_INT[0](m["max_bosons"]) and m["max_bosons"] >= 1):
        raise ConfigError(f"model.max_bosons は 1 以上の整数か null にしてください（今の値: {m['max_bosons']!r}）")
    for k in ("alpha", "delta", "mu"):
        if not 0.0 <= float(m[k]) <= 1.0:
            raise ConfigError(f"model.{k} は 0 以上 1 以下にしてください（今の値: {m[k]!r}）")
    p = cfg["pedestrians"]
    if p["number"] is not None and p["density"] is not None:
        raise ConfigError("pedestrians.number と density は同時に指定できません．どちらか一方だけを書いてください")
    if p["number"] is not None and not _INT[0](p["number"]):
        raise ConfigError(f"pedestrians.number は整数で書いてください（今の値: {p['number']!r}）{_HINT}")
    if p["density"] is not None and not (_NUM[0](p["density"]) and 0 < p["density"] <= 1):
        raise ConfigError(f"pedestrians.density は 0 より大きく 1 以下の数で書いてください（今の値: {p['density']!r}）")


def load(path: str | Path) -> tuple[dict, Path]:
    """設定を読み込み，(設定, 設定ファイルのあるディレクトリ) を返す．"""
    path = Path(path)
    try:
        with open(path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
    except yaml.YAMLError as e:
        raise ConfigError(f"設定ファイル {path} の書式（YAML）が正しくありません{_HINT}．"
                          f"字下げがそろっているか，タブを使っていないかも確認してください．\n{e}") from None
    if not isinstance(user, dict):
        raise ConfigError(f"設定ファイル {path} が 'キー: 値' の形になっていません{_HINT}")
    cfg = deep_merge(DEFAULTS, user)
    validate(cfg)
    return cfg, path.parent.resolve()


def from_dict(user: dict) -> dict:
    cfg = deep_merge(DEFAULTS, user)
    validate(cfg)
    return cfg
