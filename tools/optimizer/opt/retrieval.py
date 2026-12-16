"""Retrieval check with generated text (stage L): the haystack, the needles, the prompt builder and the scorer.
No model and no dataset is involved; the runner (a later card) sends the prompts and calls `score`.

* Haystack: sentences from a seeded grammar over a small built-in word list (or, when the caller passes `pool`,
  paragraphs of the model's own output; shuffled and repeated). Unit i of the grammar depends only on (seed, i), so every
  depth and task of one length shares the same haystack.
* Needles: "The access code for <word> <word> is <digits>." (digits: config retrieval_needle_value_digits).
* Tasks (RULER-style): `single` (one needle), `multikey` (several keys, ask for one), `multivalue` (one key, several
  values, ask for all).
* Lengths: `lengths(min_ctx, planned_ctx, reserve)`: min_ctx doubling up to the planned context, plus the planned
  context, each minus the output reserve. `build_item` fits the prompt to <= the target; the tolerance is one unit.
* Tokenizer interface: any object with `count(text) -> int`. `ServerTokenizer` uses the server's `/tokenize`;
  `WordTokenizer` is a stub for tests and sample dumps.
* Scorer: `score(item, answer)` drops reasoning blocks, normalises digit runs and needs the exact expected value(s).
  `verdict(rows, cfg)` applies config retrieval_pass (strict per length).
Everything is deterministic from `retrieval_seed` and the config: same inputs give byte-identical prompts.
"""
import json
import random
import re
import urllib.request

DEFAULTS = {
    "retrieval_seed": 20261216,
    "retrieval_depths": [0.1, 0.3, 0.5, 0.7, 0.9],   # needle position as a fraction of the haystack tokens
    "retrieval_tasks": ["single", "multikey", "multivalue"],
    "retrieval_needle_value_digits": 7,
    "retrieval_max_tokens": 64,
    "retrieval_multi_n": 4,        # needles of multikey, values of multivalue
    "retrieval_pass": "strict",    # strict: every single-needle depth passes and >= retrieval_multi_min of the multi items
    "retrieval_multi_min": 0.9,
}

ADJ = ("quiet", "bright", "old", "narrow", "wide", "calm", "heavy", "pale", "sharp", "slow", "warm", "dusty", "green",
       "broken", "gentle", "hollow", "rapid", "steady", "tiny", "vast")
NOUN = ("river", "lantern", "ferry", "orchard", "bridge", "market", "garden", "harbor", "tower", "meadow", "village",
        "workshop", "station", "valley", "library", "kitchen", "canal", "window", "street", "mill")
VERB = ("passes", "crosses", "follows", "watches", "circles", "reaches", "leaves", "guards", "borders", "shades",
        "joins", "faces", "serves", "hides", "lights")
PREP = ("near", "beside", "behind", "under", "above", "across from", "close to", "far from")
TIME = ("at dawn", "in winter", "after the rain", "every evening", "during the harvest", "before noon", "at night")
KEYWORD = ("amber", "falcon", "cobalt", "willow", "saffron", "harbor", "granite", "ember", "juniper", "pelican",
           "quartz", "thistle", "velvet", "walnut", "zephyr", "marble", "copper", "lagoon", "meteor", "tundra",
           "orchid", "beacon", "cinder", "dahlia")

TASK_SINGLE, TASK_MULTIKEY, TASK_MULTIVALUE = "single", "multikey", "multivalue"
THINK_RE = re.compile(r"<(think|thinking|reasoning)>.*?</\1>", re.S | re.I)
DIGIT_RUN = re.compile(r"\d+(?:[-,.]\d+)*")


class WordTokenizer:
    """Test stub: one token per whitespace-separated word, one per punctuation mark."""
    def count(self, text):
        return len(re.findall(r"\w+|[^\w\s]", text))


class ServerTokenizer:
    """The server's /tokenize for the loaded model (exact counts)."""
    def __init__(self, base_url, timeout=600, opener=None):
        self.url = base_url.rstrip("/") + "/tokenize"
        self.timeout = timeout
        self.opener = opener or urllib.request.urlopen

    def count(self, text):
        req = urllib.request.Request(self.url, data=json.dumps({"content": text, "add_special": False}).encode(),
                                     headers={"Content-Type": "application/json"})
        with self.opener(req, timeout=self.timeout) as r:
            return len(json.loads(r.read().decode())["tokens"])


def cfg_value(cfg, key):
    return (cfg or {}).get(key, DEFAULTS[key])


def rng_for(*parts):
    return random.Random("|".join(str(p) for p in parts))


def grammar_sentence(seed, i):
    r = rng_for(seed, "hay", i)
    form = r.randrange(3)
    a, b, c = r.choice(ADJ), r.choice(ADJ), r.choice(ADJ)
    n1, n2, n3 = r.choice(NOUN), r.choice(NOUN), r.choice(NOUN)
    if form == 0:
        return f"The {a} {n1} {r.choice(VERB)} the {b} {n2} {r.choice(PREP)} the {c} {n3}."
    if form == 1:
        return f"{r.choice(TIME).capitalize()}, the {a} {n1} {r.choice(PREP)} the {n2} {r.choice(VERB)} a {b} {n3}."
    return f"A {a} {n1} {r.choice(VERB)} the {n2}, and the {b} {n3} {r.choice(VERB)} it {r.choice(TIME)}."


def haystack_units(seed, n, pool=None):
    """The first n haystack units (sentences, or the pool's paragraphs shuffled and repeated)."""
    if not pool:
        return [grammar_sentence(seed, i) for i in range(n)]
    order = list(range(len(pool)))
    out = []
    epoch = 0
    while len(out) < n:
        rng_for(seed, "pool", epoch).shuffle(order)
        out.extend(pool[j].strip() for j in order)
        epoch += 1
    return out[:n]


def make_value(r, digits):
    return str(r.randrange(1, 10)) + "".join(str(r.randrange(10)) for _ in range(digits - 1))


def needle_sentence(key, value):
    return f"The access code for {key} is {value}."


def make_needles(seed, task, target_tokens, cfg):
    """The needles of one (task, length): {key, expected, sentences (target first), others}. Independent of the depth."""
    r = rng_for(seed, "needle", task, target_tokens)
    digits = int(cfg_value(cfg, "retrieval_needle_value_digits"))
    n = max(2, int(cfg_value(cfg, "retrieval_multi_n")))
    keys = []
    while len(keys) < (n if task == TASK_MULTIKEY else 1):
        k = f"{r.choice(KEYWORD)} {r.choice(KEYWORD)}"
        if k not in keys and len(set(k.split())) == 2:
            keys.append(k)
    values = []
    while len(values) < (n if task in (TASK_MULTIKEY, TASK_MULTIVALUE) else 1):
        v = make_value(r, digits)
        if v not in values:
            values.append(v)
    if task == TASK_MULTIVALUE:
        sentences = [needle_sentence(keys[0], v) for v in values]
        return {"key": keys[0], "expected": values, "sentences": sentences, "others": []}
    target = r.randrange(len(keys))
    sentences = [needle_sentence(k, v) for k, v in zip(keys, values)]
    order = [target] + [i for i in range(len(keys)) if i != target]
    return {"key": keys[target], "expected": [values[target]], "sentences": [sentences[i] for i in order],
            "others": [values[i] for i in order[1:]]}


def question(task, key):
    if task == TASK_MULTIVALUE:
        return f"List every access code for {key}, separated by commas. Answer with the digits only."
    return f"What is the access code for {key}? Answer with the digits only."


PREAMBLE = ("Below is a long text. Some sentences in it state access codes. Read the whole text, then answer the question "
            "at the end.\n\n")


def place(units, counts, needles, depth, task, seed, target_tokens):
    """Insert the needles; returns the unit list with needles and the index of the first inserted one.
    The first needle (multivalue: all of them) goes at the token fraction `depth`; multikey distractors at seeded
    fractions."""
    total = sum(counts) or 1
    cum, s = [], 0
    for c in counts:
        cum.append(s)
        s += c

    def index_for(frac):
        want = frac * total
        for i, c0 in enumerate(cum):
            if c0 >= want:
                return i
        return len(units)

    sents = needles["sentences"]
    if task == TASK_MULTIVALUE:
        ins = [(index_for(depth), k, s0) for k, s0 in enumerate(sents)]
    else:
        ins = [(index_for(depth), 0, sents[0])]
        r = rng_for(seed, "distractor", task, target_tokens)
        for k, s0 in enumerate(sents[1:], 1):
            ins.append((index_for(r.random()), k, s0))
    out = list(units)
    for pos, k, s0 in sorted(ins, key=lambda t: (-t[0], -t[1])):
        out.insert(pos, s0)
    first = min(p for p, _, _ in ins)
    return out, first


def render(units, task, key):
    return PREAMBLE + " ".join(units) + "\n\n" + question(task, key)


def build_item(tok, task, depth, target_tokens, cfg=None, pool=None):
    """One prompt of `task` with the needle at `depth`, at most `target_tokens` tokens (within one unit of it).
    Returns a JSON-able dict: id, task, depth, target_tokens, tokens, needle_fraction, key, expected, others, prompt."""
    seed = cfg_value(cfg, "retrieval_seed")
    if task not in (TASK_SINGLE, TASK_MULTIKEY, TASK_MULTIVALUE):
        raise ValueError(f"unknown retrieval task {task!r}")
    needles = make_needles(seed, task, target_tokens, cfg)
    fixed = tok.count(render([], task, needles["key"])) + sum(tok.count(s) + 1 for s in needles["sentences"])
    if fixed >= target_tokens:
        raise ValueError(f"target of {target_tokens} tokens is below the fixed prompt part ({fixed})")
    probe = haystack_units(seed, 64, pool)
    avg = max(1.0, sum(tok.count(u) + 1 for u in probe) / len(probe))
    n = max(1, int((target_tokens - fixed) / avg))
    cache = {}

    def counts_for(units):
        return [cache.setdefault(u, tok.count(u) + 1) for u in units]

    def attempt(n_units):
        units = haystack_units(seed, n_units, pool)
        counts = counts_for(units)
        placed, first = place(units, counts, needles, depth, task, seed, target_tokens)
        text = render(placed, task, needles["key"])
        return text, placed, first, tok.count(text), max(counts or [1])

    for _ in range(12):
        text, placed, first, used, big = attempt(n)
        if used > target_tokens:
            n = max(1, n - max(1, int((used - target_tokens) / avg + 0.999)))
        elif target_tokens - used > big and n < 10 ** 7:
            n += max(1, int((target_tokens - used) / avg))
            if n > 10 ** 7:
                break
        else:
            break
    while used > target_tokens and n > 1:
        n -= 1
        text, placed, first, used, big = attempt(n)
    if used > target_tokens:
        raise ValueError(f"cannot fit the prompt into {target_tokens} tokens")
    head = PREAMBLE + " ".join(placed[:first])
    fraction = round((tok.count(head) - tok.count(PREAMBLE)) / max(1, used - tok.count(PREAMBLE)), 4)
    return {"id": f"{task}-{target_tokens}-d{depth:g}", "task": task, "depth": depth, "target_tokens": target_tokens,
            "tokens": used, "needle_fraction": fraction, "key": needles["key"], "expected": needles["expected"],
            "others": needles["others"], "prompt": text}


def lengths(min_ctx, planned_ctx, reserve=None, cfg=None):
    """min_ctx doubling up to the planned context, plus the planned context, each minus the output reserve."""
    if reserve is None:
        reserve = int(cfg_value(cfg, "retrieval_max_tokens"))
    out, c = [], int(min_ctx)
    while c < planned_ctx:
        out.append(c)
        c *= 2
    out.append(int(planned_ctx))
    return [c - reserve for c in out if c > reserve]


def items(tok, lens, cfg=None, pool=None):
    """The whole grid, deterministic order: length, task, depth."""
    return [build_item(tok, t, d, n, cfg, pool) for n in lens for t in cfg_value(cfg, "retrieval_tasks")
            for d in cfg_value(cfg, "retrieval_depths")]


def strip_reasoning(text):
    """Remove reasoning blocks; an unclosed one means the answer never came."""
    text = THINK_RE.sub(" ", text or "")
    m = re.search(r"<(think|thinking|reasoning)>", text, re.I)
    return text[:m.start()] if m else text


def candidates(text):
    """Numbers in the answer: plain digit runs, and runs joined by a hyphen, comma or dot without a space."""
    found = set()
    for m in DIGIT_RUN.finditer(text):
        found.add(re.sub(r"\D", "", m.group()))
        found.update(re.findall(r"\d+", m.group()))
    return found


def score(item, answer):
    """Pass/fail of one answer. Every expected value must appear as a whole number; for single and multikey a different
    needle's value in the answer is a failure (the model picked the wrong one)."""
    cands = candidates(strip_reasoning(answer))
    expected = list(item["expected"])
    found = [v for v in expected if v in cands]
    wrong = [v for v in item.get("others", []) if v in cands]
    passed = len(found) == len(expected) and not wrong
    return {"passed": passed, "fraction": len(found) / len(expected), "found": found,
            "missing": [v for v in expected if v not in cands], "wrong_needle": wrong}


def verdict(rows, cfg=None):
    """Per length: strict (retrieval_pass): all single-needle items pass and >= retrieval_multi_min of the multi items.
    rows: dicts with task, target_tokens, passed. Returns {length: {"ok", "single", "multi"}}."""
    minimum = float(cfg_value(cfg, "retrieval_multi_min"))
    out = {}
    for n in sorted({r["target_tokens"] for r in rows}):
        sel = [r for r in rows if r["target_tokens"] == n]
        single = [r["passed"] for r in sel if r["task"] == TASK_SINGLE]
        multi = [r["passed"] for r in sel if r["task"] != TASK_SINGLE]
        s_ok = all(single) if single else True
        m_rate = sum(multi) / len(multi) if multi else 1.0
        out[n] = {"ok": bool(sel) and s_ok and m_rate >= minimum, "single": s_ok, "multi": m_rate}
    return out
