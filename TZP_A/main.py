import sys
import os
import numpy as np
from sgd import SGDLinear

def load_comments(directory):
    comments = []

    for filename in os.listdir(directory):
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            with open(path, "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
                comments.append(content)

    return comments

def load_filenames(directory):
    filenames = []

    for filename in os.listdir(directory):
        path = os.path.join(directory, filename)
        if os.path.isfile(path):
            filenames.append(filename)

    return filenames

def build_vocab(texts):
    vocab = {}
    idx = 0
    for text in texts:
        for word in text.lower().split():
            if word not in vocab:
                vocab[word] = idx
                idx += 1
    vocab["<UNKNOWN>"] = idx
    return vocab

def vectorize(text, vocab):
    vector = [0] * len(vocab)
    for word in text.lower().split():
        if word in vocab:
            idx = vocab[word]
            vector[idx] += 1
        else:
            idx = vocab["<UNKNOWN>"]
            vector[idx] += 1
    return vector

def save_predictions(filenames, predictions, output_path="oceny_studenta.out"):
    with open(output_path, "w") as f:
        for name, label in zip(filenames, predictions):
            f.write(f"{name} {label}\n")

def main():
    if len(sys.argv) != 4:
        print("<pozytywne> <negatywne> <testowe>")
        sys.exit(1)

    dir_pos = sys.argv[1]
    dir_neg = sys.argv[2]
    dir_test = sys.argv[3]

    comments_pos = load_comments(dir_pos)
    comments_neg = load_comments(dir_neg)
    comments_test = load_comments(dir_test)
    test_filenames = load_filenames(dir_test)

    #extraction

    all_comments = comments_pos + comments_neg

    vocab = build_vocab(all_comments)

    X_train = [vectorize(t, vocab) for t in all_comments]
    y_train = [1] * len(comments_pos) + [-1] * len(comments_neg)

    X_train = np.array(X_train)
    y_train = np.array(y_train)

    #SGD

    model = SGDLinear(learning_rate=1e-4, batch_size=32, eps=60)
    model.fit(X_train, y_train)

    #predicting
    X_test = [vectorize(t, vocab) for t in comments_test]
    X_test = np.array(X_test)

    y_pred = model.predict(X_test)
    predictions = [1 if p >= 0 else -1 for p in y_pred]

    save_predictions(test_filenames, predictions, output_path="oceny_studenta.out")

if __name__ == "__main__":
    main()
