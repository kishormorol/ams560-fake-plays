"""Transformer title model for D2: DistilBERT fine-tuned to tell campaign titles from real ones.

The proposal's "small transformer baseline" next to the character n-gram model. It is a drop-in
for ``detector._title_model``: fit on campaign strings (positives) and real strings (negatives),
return a function scoring an array of strings.

To keep a fit near a minute on a laptop, negatives are subsampled to ``max_negative`` (the
n-gram model takes up to 40,000), positives to ``max_positive`` (only the ``spread_tracks``
injector produces more: about 1,400 titles per campaign instead of 8), and training runs
``epochs`` passes with class weights for the imbalance. It runs on Apple's MPS backend when present, else CPU; MPS kernels are not bit-for-bit
deterministic, so scores can differ slightly between runs with the same seed.

The fitted model is a ``BertTitleScorer``: callable like the n-gram closure, movable between
devices (``to("cpu")``) and picklable, so D4 can ship it to scorer processes. A pickled copy
always lands on the CPU, since a child process cannot share the parent's MPS tensors.
"""

import copy
import gc

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL = "distilbert-base-uncased"
MAX_LEN = 32  # tokens; titles and artist names are short


def _device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def fit_title_model(pos, neg, seed=0, max_negative=4000, epochs=2, batch_size=64, lr=5e-5,
                    max_positive=4000):
    """Fine-tune on ``pos`` (generated) vs ``neg`` (real) strings; return ``score(strings)``."""
    pos = sorted(set(pos))
    neg = sorted(set(neg) - set(pos))
    if not pos or not neg:
        raise ValueError("title model needs both generated and real titles")
    rng = np.random.default_rng(seed)
    if len(pos) > max_positive:
        pos = sorted(rng.choice(pos, max_positive, replace=False))
    if len(neg) > max_negative:
        neg = list(rng.choice(neg, max_negative, replace=False))
    text = pos + neg
    y = torch.tensor([1] * len(pos) + [0] * len(neg))

    torch.manual_seed(seed)
    device = _device()
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, num_labels=2).to(device)
    enc = tok(text, padding="max_length", truncation=True, max_length=MAX_LEN, return_tensors="pt")
    weight = torch.tensor([len(text) / (2 * len(neg)), len(text) / (2 * len(pos))], dtype=torch.float)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight.to(device))
    opt = torch.optim.AdamW(model.parameters(), lr=lr)

    model.train()
    for _ in range(epochs):
        order = torch.from_numpy(rng.permutation(len(text)))
        for start in range(0, len(text), batch_size):
            idx = order[start:start + batch_size]
            logits = model(input_ids=enc["input_ids"][idx].to(device),
                           attention_mask=enc["attention_mask"][idx].to(device)).logits
            loss = loss_fn(logits, y[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    del opt, enc  # free the optimizer state and the padded batch; training peaks near 3 GB on MPS
    if device.type == "mps":
        torch.mps.empty_cache()
    return BertTitleScorer(tok, model, device)


def release(scorer):
    """Drop a scorer's model and give its device memory back now. A transformer holds reference
    cycles, so without this each out-of-fold model stays on the GPU until a collection pass; six
    fits per detector run then exceed 4 GB on an 8 GB machine."""
    device = scorer.device
    scorer.model = None
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()


class BertTitleScorer:
    """A fine-tuned title model: ``scorer(strings)`` returns P(generated) per string.

    ``enable_cache()`` keeps every scored string's score: a catalog's titles and artist names
    repeat across accounts and months, so in serving (D4) only strings never seen before reach
    the model. ``hits``/``misses`` count strings served from the cache and by the model; the cache
    travels with a pickled copy, so process children start as warm as the parent.
    """

    def __init__(self, tok, model, device):
        self.tok, self.model, self.device = tok, model, torch.device(device)
        self.cache, self.hits, self.misses = None, 0, 0

    def enable_cache(self, on=True):
        """Turn per-string score caching on (empty) or off; resets the counters."""
        self.cache = {} if on else None
        self.hits = self.misses = 0
        return self

    def cache_stats(self):
        total = self.hits + self.misses
        return {"cached_strings": len(self.cache) if self.cache is not None else 0,
                "hits": self.hits, "misses": self.misses,
                "hit_rate": self.hits / total if total else float("nan")}

    def to(self, device):
        self.device = torch.device(device)
        self.model.to(self.device)
        return self

    def __call__(self, strings, batch=256):
        strings = [str(s) for s in strings]
        if self.cache is None:
            return self._score(strings, batch)
        missing = {s for s in strings if s not in self.cache}
        self.misses += len(missing)  # distinct strings that reach the model
        self.hits += len(strings) - len(missing)
        if missing:
            todo = sorted(missing)
            self.cache.update(zip(todo, self._score(todo, batch).tolist()))
        return np.array([self.cache[s] for s in strings], dtype=np.float32)

    @torch.no_grad()
    def _score(self, strings, batch=256):
        out = []
        for start in range(0, len(strings), batch):
            e = self.tok(strings[start:start + batch], padding=True, truncation=True,
                         max_length=MAX_LEN, return_tensors="pt").to(self.device)
            out.append(torch.softmax(self.model(**e).logits, dim=-1)[:, 1].float().cpu().numpy())
        if self.device.type == "mps":
            torch.mps.empty_cache()  # the MPS allocator otherwise keeps the peak; 8 GB is shared with the CPU
        return np.concatenate(out) if out else np.zeros(0)

    def __getstate__(self):
        state = dict(self.__dict__)
        if self.device.type != "cpu":
            state["model"] = copy.deepcopy(self.model).cpu()
        state["device"] = "cpu"
        return state

    def __setstate__(self, state):
        # Models pickled before the cache existed (e.g. out/live_bert_fit.pkl) lack these fields.
        self.__dict__.update({"cache": None, "hits": 0, "misses": 0, **state})
        self.device = torch.device(state["device"])
