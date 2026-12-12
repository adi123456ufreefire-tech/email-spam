import csv
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

DATA_PATH = Path(__file__).parent / "data" / "emails.csv"
TOKEN_PATTERN = re.compile(r"[a-z0-9']+")

def tokenize(text):
    """Lowercase email text and return word tokens."""
    return TOKEN_PATTERN.findall(text.lower())

class NaiveBayesSpamFilter:
    """Multinomial Naive Bayes implemented from scratch with Laplace smoothing."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.class_doc_counts = Counter()
        self.word_counts = defaultdict(Counter)
        self.total_words = Counter()
        self.vocabulary = set()
        self.classes = ("ham", "spam")
        self.total_docs = 0

    def fit(self, rows):
        self.class_doc_counts.clear()
        self.word_counts.clear()
        self.total_words.clear()
        self.vocabulary.clear()
        self.total_docs = len(rows)

        for label, text in rows:
            if label not in self.classes:
                continue
            tokens = tokenize(text)
            self.class_doc_counts[label] += 1
            self.word_counts[label].update(tokens)
            self.total_words[label] += len(tokens)
            self.vocabulary.update(tokens)
        return self

    def predict_log_scores(self, text):
        tokens = tokenize(text)
        vocab_size = max(1, len(self.vocabulary))
        scores = {}
        for label in self.classes:
            prior = (self.class_doc_counts[label] / self.total_docs
                     if self.total_docs else 0.5)
            score = math.log(prior if prior > 0 else 1e-12)
            denominator = self.total_words[label] + self.alpha * vocab_size
            for word in tokens:
                # Unknown words are handled with the same smoothing denominator.
                count = self.word_counts[label][word]
                likelihood = (count + self.alpha) / denominator
                score += math.log(likelihood)
            scores[label] = score
        return scores

    def predict_proba(self, text):
        scores = self.predict_log_scores(text)
        max_score = max(scores.values())
        exp_scores = {k: math.exp(v - max_score) for k, v in scores.items()}
        total = sum(exp_scores.values())
        return {k: v / total for k, v in exp_scores.items()}

    def predict(self, text):
        probs = self.predict_proba(text)
        return max(probs, key=probs.get), probs

def load_dataset():
    with open(DATA_PATH, newline="", encoding="utf-8") as f:
        return [(row["label"].strip().lower(), row["text"])
                for row in csv.DictReader(f)]

def stratified_split(rows, test_ratio=0.25, seed=42):
    import random
    rng = random.Random(seed)
    by_class = defaultdict(list)
    for row in rows:
        by_class[row[0]].append(row)
    train, test = [], []
    for label_rows in by_class.values():
        rng.shuffle(label_rows)
        cut = max(1, int(len(label_rows) * (1 - test_ratio)))
        train.extend(label_rows[:cut])
        test.extend(label_rows[cut:])
    rng.shuffle(train)
    rng.shuffle(test)
    return train, test

def evaluate(model, test_rows):
    labels = ("ham", "spam")
    matrix = {actual: {pred: 0 for pred in labels} for actual in labels}
    correct = 0
    for actual, text in test_rows:
        predicted, _ = model.predict(text)
        matrix[actual][predicted] += 1
        correct += int(actual == predicted)
    accuracy = correct / len(test_rows) if test_rows else 0
    return accuracy, matrix

def main():
    rows = load_dataset()
    train_rows, test_rows = stratified_split(rows)
    model = NaiveBayesSpamFilter(alpha=1.0).fit(train_rows)
    accuracy, matrix = evaluate(model, test_rows)

    print("=" * 58)
    print("       BAYESIAN SPAM FILTER - COMMAND LINE")
    print("=" * 58)
    print(f"Dataset emails: {len(rows)} | Training: {len(train_rows)} | Testing: {len(test_rows)}")
    print(f"Accuracy: {accuracy * 100:.2f}%")
    print("\nConfusion matrix (rows = actual, columns = predicted)")
    print("                 Predicted Ham   Predicted Spam")
    print(f"Actual Ham       {matrix['ham']['ham']:>13}   {matrix['ham']['spam']:>13}")
    print(f"Actual Spam      {matrix['spam']['ham']:>13}   {matrix['spam']['spam']:>13}")
    print("\nType an email below. Enter 'quit' to exit.")
    while True:
        try:
            email_text = input("\nEmail: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break
        if email_text.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if not email_text:
            print("Please enter some email text.")
            continue
        predicted, probabilities = model.predict(email_text)
        print(f"Classification: {'SPAM' if predicted == 'spam' else 'NOT SPAM (HAM)'}")
        print(f"P(spam | email): {probabilities['spam'] * 100:.2f}%")
        print(f"P(ham   | email): {probabilities['ham'] * 100:.2f}%")

if __name__ == "__main__":
    main()
