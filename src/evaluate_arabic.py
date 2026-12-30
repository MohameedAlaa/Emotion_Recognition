"""
How often is the model right on Arabic from people it never heard? All 24 speakers are in the
training of the app's model, so this trains six more, each without a sixth of the speakers, and
asks each about the speakers it did not hear. Writes results/arabic.txt.

Run: python -m src.evaluate_arabic   (needs the same data as src/train_listener.py)
"""
import numpy as np
from sklearn.metrics import classification_report

from src.config import RESULTS_DIR
from src.data_loader import load_arabic_rows
from src.listener import EMOTIONS, SURE
from src.train_listener import arabic_examples, emotion_number, english_examples, mix, train_answer, whisper_layers

FOLDS = 6


def folds(rows):
    """The fold of every row. A speaker is in one fold only, and every fold has several dialects."""
    fold, dialects = {}, sorted({row["dialect"] for row in rows})
    for d, dialect in enumerate(dialects):
        for i, speaker in enumerate(sorted({row["speaker"] for row in rows if row["dialect"] == dialect})):
            fold.setdefault(speaker, (i + 2 * d) % FOLDS)
    return np.array([fold[row["speaker"]] for row in rows])


def answer(layers, x):
    x = np.maximum(x @ layers["hidden"][0].T + layers["hidden"][1], 0) @ layers["answer"][0].T + layers["answer"][1]
    odds = np.exp(x - x.max(axis=1, keepdims=True))
    return (odds / odds.sum(axis=1, keepdims=True)).mean(axis=0)


def main():
    layers, rows = whisper_layers(), load_arabic_rows()
    truth, fold = np.array([emotion_number(row["emotion"]) for row in rows]), folds(rows)
    agreed = np.array([bool(row["agreed"]) for row in rows])
    english, (x, row, version) = english_examples(layers), arabic_examples(layers, rows)
    odds = np.zeros((len(rows), len(EMOTIONS)))
    for held in range(FOLDS):
        learn = (fold[row] != held) & agreed[row]
        trained = train_answer(*mix(english, x[learn], truth[row[learn]]))
        for i in np.flatnonzero(fold == held):
            odds[i] = answer(trained, x[(row == i) & (version == 0)])
    said, sure = odds.argmax(axis=1), odds.max(axis=1) >= SURE
    right = said == truth
    names = np.array(EMOTIONS)
    text = (f"Arabic, {len(rows)} recordings of {len({r['speaker'] for r in rows})} speakers, each heard by a model that never heard "
            f"that speaker.\nRight: {right.mean():.1%}. Sure of {sure.mean():.0%} of them, and right on {right[sure].mean():.0%} of those.\n")
    for dialect in sorted({r["dialect"] for r in rows}):
        text += f"{dialect:10s} {right[[r['dialect'] == dialect for r in rows]].mean():.1%}\n"
    text += "\n" + classification_report(names[truth], names[said], zero_division=0)
    print(text)
    (RESULTS_DIR / "arabic.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
