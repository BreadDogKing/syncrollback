"""Pure text decision for one source event. All positions count model tokens."""
import math
import re

ARMS = ("now", "wait1", "wait2", "fixed_tail", "gap", "la2")
PARTICLES = "的地得了着过"
ALIASES = (
    ("我们", "咱们"), ("但是", "可是", "然而"), ("不过", "但"),
    ("因此", "所以", "因而"), ("如果", "假如", "倘若"), ("由于", "因为"),
    ("一个", "一個"), ("以及", "及", "和", "与"), ("或", "或者"), ("也", "亦"),
    ("可以", "能够", "能"), ("必须", "须"), ("需要", "需"), ("没有", "没"),
    ("无法", "不能"), ("非常", "很", "十分"), ("所有", "全部"), ("许多", "很多"),
    ("已经", "已"), ("仅", "只", "仅仅"), ("一直", "始终"), ("现在", "如今"),
    ("开始", "着手"), ("结束", "终止"), ("看到", "看见"), ("获得", "得到", "取得"),
    ("导致", "造成"), ("进行", "开展"), ("包括", "包含"), ("使用", "利用"),
    ("变成", "成为"), ("给", "给予"), ("帮助", "协助"), ("这", "这个"), ("那", "那个"),
    ("。", "."), ("，", ","), ("！", "!"), ("？", "?"), ("：", ":"),
)
CLUSTERS = {word: group[0] for group in ALIASES for word in group}


def margin(ids, logits, piece):
    masses = {}
    for token, logit in zip(ids, logits, strict=True):
        text = piece(token).strip()
        key = CLUSTERS.get(text, text) if text and "�" not in text else token
        if not masses:
            winning = key
        masses[key] = masses.get(key, 0.) + math.exp(logit - logits[0])
    rival = max((v for k, v in masses.items() if k != winning), default=0.)
    return [math.log(masses[winning] / max(1e-30, rival)), len(ids) - len(masses)]


def units(ids, decode, segment):
    """Coarsen segmentation to prefix-safe token boundaries without splitting modifiers."""
    text = decode(ids)
    if not ids:
        return []
    cuts = {}
    for i in range(1, len(ids)+1):
        prefix = decode(ids[:i])
        if "�" not in prefix and text.startswith(prefix) and prefix+decode(ids[i:]) == text:
            cuts[len(prefix)] = i
    boundaries = []
    offset = 0
    for word in segment(text):
        offset += len(word)
        tail = text[offset:]
        if offset in cuts and tail and tail[0] not in PARTICLES and tail[0].isalnum():
            boundaries.append(cuts[offset])
    result = []
    left = 0
    for right in sorted(set(boundaries + [len(ids)])):
        if right > left:
            result.append((left, right, decode(ids[left:right])))
            left = right
    return result


def decide(arm, age, words, gaps, pending, flush):
    n = words[-1][1] if words else 0
    if age < 0:
        return n, None
    if flush or age >= 2 or pending is False or arm == "now":
        return n, False
    if pending is not None:
        if arm == "wait2":
            return 0, pending
        if arm == "la2":
            k = 0
            for (_, end, text), old in zip(words, pending):
                if text != old:
                    break
                k = end
            return k, False if k == n else pending
        return n, False
    if not any(ch.isalnum() for _, _, text in words for ch in text):
        return n, None
    if arm in ("wait1", "wait2"):
        return 0, True
    if arm == "fixed_tail":
        return words[-1][0], True
    if arm == "gap":
        for start, end, text in words:
            if min(gaps[start:end]) < 1.0 and any(c.isalnum() for c in text):
                return start, True
        return n, False
    if arm == "la2":
        done = max((i+1 for i, (_, _, s) in enumerate(words) if re.search(r"[。！？；，,!?;]$", s)), default=0)
        if done == len(words):
            return n, False
        return words[done][0], [s for _, _, s in words[done:]]
    raise ValueError(arm)
