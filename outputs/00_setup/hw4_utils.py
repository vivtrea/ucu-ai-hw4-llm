"""Shared helpers for HW4: paths, data, prompts, answer parsing, code execution, canonical formatting."""
import glob, os, random, re, subprocess, sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from fractions import Fraction

import pandas as pd

ON_KAGGLE = os.path.exists("/kaggle/input")


def find_file(name, roots=None):
    """First file called `name` under the input roots (Kaggle inputs or the local repo / data_hw4)."""
    # /kaggle/working: files this notebook just wrote (e.g. split.csv in 00)
    roots = roots or (["/kaggle/input", "/kaggle/working"] if ON_KAGGLE else ["..", "../../data_hw4"])
    for root in roots:
        hits = sorted(glob.glob(os.path.join(root, "**", name), recursive=True))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"{name} not found under {roots}")


def load_data():
    """train, test, sample submission, with all columns as strings."""
    return [pd.read_csv(find_file(f), dtype=str)
            for f in ("train.csv", "test.csv", "sample_submission.csv")]


def load_split():
    """train.csv joined with the fixed split column ('train' / 'val')."""
    train = pd.read_csv(find_file("train.csv"), dtype=str)
    split = pd.read_csv(find_file("split.csv"), dtype=str)
    return train.merge(split, on="id", validate="one_to_one")


# ---------- numbers ----------

DEC_IN_TEXT = re.compile(r"\d,\d")  # statements write decimals with a comma: 5,4


def statement_has_decimal(statement):
    """Answers are decimals only when the statement itself contains a decimal;
    otherwise a non-integer result is written as a reduced fraction (926 : 1000 -> 463/500)."""
    return bool(DEC_IN_TEXT.search(statement))


def to_fraction(x):
    """int / float / Fraction / str ('17,7', '1 220', '9/10', '3.50') -> Fraction, or None."""
    if x is None or isinstance(x, bool):
        return None
    if isinstance(x, Fraction):
        return x
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        if x != x or x in (float("inf"), float("-inf")):
            return None
        return Fraction(repr(round(x, 9)))  # drop float noise: 0.1 + 0.2 -> 3/10
    s = re.sub(r"[\s\u00a0\u202f]", "", str(x)).replace(",", ".").replace("−", "-")
    try:
        return Fraction(s)
    except (ValueError, ZeroDivisionError):
        return None


def fraction_to_decimal_str(f):
    """Exact decimal string if the fraction terminates (denominator 2^a 5^b), else None."""
    d = f.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return None
    s = format(Decimal(f.numerator) / Decimal(f.denominator), "f")
    return s.rstrip("0").rstrip(".") if "." in s else s


def canonical(x, statement=""):
    """Value -> competition format: 1220, 17.7, 9/10. Returns None if x is not a number."""
    f = to_fraction(x)
    if f is None:
        return None
    if f.denominator == 1:
        return str(f.numerator)
    if statement_has_decimal(statement):
        dec = fraction_to_decimal_str(f)
        if dec is not None:
            return dec
    return f"{f.numerator}/{f.denominator}"


# thousands groups only with a single (nb)space, so "12\n\n2." is not read as 122
NUM = r"-?(?:\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,]\d+)?(?:\s*/\s*\d+)?"
ANSWER_RE = re.compile(r"Відповідь\s*[:：]?\s*\**\s*(" + NUM + ")", re.IGNORECASE)


def extract_answer(text):
    """Number after the last 'Відповідь:'; falls back to the last number in the text. Returns str or None."""
    if not text:
        return None
    hits = ANSWER_RE.findall(text)
    if not hits:
        hits = re.findall(NUM, text)
    return hits[-1].strip() if hits else None


def make_submission(preds, sample, path):
    """preds: DataFrame id, answer. Aligns to the sample order, fills missing with 0, checks format, saves."""
    sub = sample[["id"]].merge(preds[["id", "answer"]], on="id", how="left", validate="one_to_one")
    sub["answer"] = sub["answer"].fillna("0").astype(str)
    assert (sub["id"].values == sample["id"].values).all()
    bad = ~sub["answer"].str.fullmatch(r"-?\d+(\.\d*[1-9])?|-?\d+/\d+")  # wrong answers can be negative
    assert not bad.any(), sub[bad].head()
    sub.to_csv(path, index=False)
    return sub


# ---------- prompts (shared by prompting, teacher data, SFT and inference) ----------

PROMPTS = {
    "zero_shot": "Розв'яжи задачу з математики. Напиши лише відповідь у форматі:\nВідповідь: <число>\n\nЗадача: {statement}",
    "cot": ("Розв'яжи задачу з математики. Міркуй покроково, а в останньому рядку напиши відповідь у форматі:\n"
            "Відповідь: <число>\n\nЗадача: {statement}"),
    "pot": ("Розв'яжи задачу з математики, написавши програму на Python. У задачі десяткові дроби записано з комою, "
            "а знак «:» означає ділення. Коротко поясни хід розв'язання в коментарях, обчислюй точно "
            "(для ділення використовуй fractions.Fraction) і збережи в змінну answer одне число, яке питають "
            "у задачі. Напиши програму в одному блоці ```python```.\n\nЗадача: {statement}"),
}
FEWSHOT_HEAD = "Приклади задач цього типу з правильними відповідями:\n\n{examples}\n\n"


def fewshot_examples(row, pool, k=3, seed=42):
    """k train-split problems of the same skill (never the row itself), fixed per row id."""
    cands = pool[(pool.skill == row.skill) & (pool.id != row.id)]
    idx = random.Random(f"{seed}-{row.id}").sample(range(len(cands)), min(k, len(cands)))
    return [(cands.statement.iloc[i], cands.answer.iloc[i]) for i in idx]


def messages(strategy, statement, examples=()):
    """Chat messages for a strategy; 'fewshot_cot' = cot prompt preceded by solved examples."""
    if strategy == "fewshot_cot":
        ex = "\n\n".join(f"Задача: {s}\nВідповідь: {a}" for s, a in examples)
        text = FEWSHOT_HEAD.format(examples=ex) + PROMPTS["cot"].format(statement=statement)
    else:
        text = PROMPTS[strategy].format(statement=statement)
    return [{"role": "user", "content": text}]


# ---------- program of thought: run the model's code ----------

CODE_RE = re.compile(r"```(?:python|py)?[ \t]*\n(.*?)```", re.S)
# appended to the model's code: report `answer`; floats become exact fractions (0.926 -> 463/500, 0.333.. -> 1/3),
# and so does Fraction(float), which keeps the binary noise: Fraction(9.2) -> 9.2000000000000001776.. -> 46/5
_TAIL = """
from fractions import Fraction as _F
try:
    _a = answer
except NameError:
    _a = None
if isinstance(_a, float):
    _a = _F(repr(round(_a, 9))).limit_denominator(10**6)
elif isinstance(_a, _F) and _a.denominator > 10**6:
    _a = _a.limit_denominator(10**6)
print("__ANSWER__", _a)
"""


def extract_code(text):
    """Last ```python block of a model output, or None."""
    blocks = CODE_RE.findall(text or "")
    return blocks[-1] if blocks else None


def run_code(code, timeout=10):
    """Runs model code in a fresh Python process. Returns (answer str or None, error or None).
    If `answer` is not set, falls back to the last printed number."""
    if code is None:
        return None, "no_code"
    try:
        r = subprocess.run([sys.executable, "-I", "-c", code + "\n" + _TAIL],
                           capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return None, "timeout"
    if r.returncode:
        return None, (r.stderr.strip().splitlines() or ["error"])[-1][:200]
    lines = r.stdout.strip().splitlines()
    ans = lines[-1][len("__ANSWER__ "):] if lines and lines[-1].startswith("__ANSWER__") else "None"
    if ans != "None":
        return ans, None
    printed = extract_answer("\n".join(lines[:-1]))
    return (printed, None) if printed else (None, "no_answer")


def predict(strategy, texts, statements, workers=8):
    """Model outputs -> (canonical predictions, errors). PoT outputs are executed in parallel."""
    if strategy.startswith("pot"):
        with ThreadPoolExecutor(workers) as ex:
            res = list(ex.map(lambda t: run_code(extract_code(t)), texts))
    else:
        res = [(a, None if a else "no_answer") for a in map(extract_answer, texts)]
    preds = [canonical(a, s) for (a, _), s in zip(res, statements)]
    return preds, [e for _, e in res]


def vote(answers):
    """Most common non-empty answer; ties go to the earliest sample."""
    c = Counter(a for a in answers if isinstance(a, str))
    return c.most_common(1)[0][0] if c else None
