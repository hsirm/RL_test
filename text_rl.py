"""RL + NLP: fine-tune a tiny language model with a reward (standard library only).

A bigram model is first estimated from a few sentences. REINFORCE then pushes it towards
positive sentences. A KL penalty (strength beta) keeps it close to the original model, the
same idea that is used when large language models are tuned with human feedback.
"""

import math
import random
from collections import Counter, defaultdict

CORPUS = (
    "the movie was good",
    "the movie was bad",
    "the movie was very bad",
    "the movie was boring",
    "the plot was boring",
    "the plot was very boring",
    "the plot was great",
    "the acting was awful",
    "the acting was very very good",
    "the acting was bad",
)
SENTIMENT = {"good": 1, "great": 1, "bad": -1, "boring": -1, "awful": -1}
START, END = "<s>", "</s>"


def fit_bigrams(corpus=CORPUS):
    """Return {word: {next word: probability}} estimated by counting."""
    counts = defaultdict(Counter)
    for sentence in corpus:
        words = [START, *sentence.split(), END]
        for word, nxt in zip(words, words[1:]):
            counts[word][nxt] += 1
    return {w: {n: c / sum(nxt.values()) for n, c in nxt.items()} for w, nxt in counts.items()}


def generate(model, rng):
    """Sample one sentence as a list of words, including START and END."""
    words = [START]
    while words[-1] != END:
        options = model[words[-1]]
        words.append(rng.choices(list(options), list(options.values()))[0])
    return words


def reward(words):
    return sum(SENTIMENT.get(word, 0) for word in words)


def log_ratio(model, base, words):
    """log(model probability / base probability) of a sentence."""
    return sum(math.log(model[w][n] / base[w][n]) for w, n in zip(words, words[1:]))


def softmax(logits):
    top = max(logits.values())
    exps = {k: math.exp(v - top) for k, v in logits.items()}
    total = sum(exps.values())
    return {k: e / total for k, e in exps.items()}


def finetune(base, beta, steps=20000, lr=0.05, seed=0):
    """REINFORCE on reward - beta * log(model / base), starting from the base model."""
    rng = random.Random(seed)
    logits = {w: {n: math.log(p) for n, p in nxt.items()} for w, nxt in base.items()}
    model = {w: softmax(nxt) for w, nxt in logits.items()}
    baseline = 0.0
    for _ in range(steps):
        words = generate(model, rng)
        score = reward(words) - beta * log_ratio(model, base, words)
        advantage = score - baseline
        baseline += 0.01 * (score - baseline)
        gradient = defaultdict(float)
        for word, nxt in zip(words, words[1:]):
            for option, p in model[word].items():
                gradient[word, option] += (option == nxt) - p
        for (word, option), g in gradient.items():
            logits[word][option] += lr * advantage * g
        for word in set(words[:-1]):
            model[word] = softmax(logits[word])
    return model


def summarize(model, base, samples=5000, seed=1):
    """Return (share of positive sentences, KL divergence from the base model)."""
    rng = random.Random(seed)
    sentences = [generate(model, rng) for _ in range(samples)]
    positive = sum(reward(s) > 0 for s in sentences) / samples
    return positive, sum(log_ratio(model, base, s) for s in sentences) / samples


def optimal_positive_share(base_share, beta):
    """Best trade-off for rewards of +1 and -1: tilt the base model by exp(reward / beta)."""
    positive = base_share * math.exp(1 / beta)
    return positive / (positive + (1 - base_share) * math.exp(-1 / beta))


def main():
    base = fit_bigrams()
    models = {
        "base model": base,
        "tuned, beta=1": finetune(base, beta=1.0),
        "tuned, beta=0": finetune(base, beta=0.0),
    }
    for name, model in models.items():
        positive, kl = summarize(model, base)
        print(f"{name}: {positive:.0%} positive, KL from base {kl:.2f}")
        rng = random.Random(2)
        for _ in range(4):
            print("   ", " ".join(generate(model, rng)[1:-1]))


if __name__ == "__main__":
    main()
