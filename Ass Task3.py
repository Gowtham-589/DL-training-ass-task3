   
import re
import random
import importlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# 1. Dataset: synthetic support tickets (4 categories x 150 = 600 texts)

CATS = {
    "billing": dict(
        subj=["my invoice", "the charge on my card", "my subscription fee", "the refund",
              "my payment", "the billing statement", "my last bill", "the renewal charge"],
        prob=["is wrong", "was charged twice", "has not arrived", "looks too high",
              "failed to process", "shows an unknown fee", "needs to be corrected",
              "was taken after I cancelled"],
        ask=["please refund the extra amount", "can you fix the invoice", "I want my money back",
             "please check my payment history", "send me a corrected receipt"]),
    "technical": dict(
        subj=["the app", "the website", "my dashboard", "the login page", "the mobile client",
              "the upload feature", "the search function", "the sync service"],
        prob=["keeps crashing", "shows an error message", "is very slow", "will not load",
              "freezes after the update", "throws a server error", "does not respond",
              "has a bug on startup"],
        ask=["please fix this bug", "can you investigate the crash", "I need technical support",
             "here is the error log", "it stopped working after the update"]),
    "account": dict(
        subj=["my account", "my password", "my profile", "my email address", "the two factor code",
              "my username", "my login details", "the verification link"],
        prob=["is locked", "cannot be reset", "was hacked", "needs to be changed",
              "does not work", "expired", "was deleted by mistake", "is not recognised"],
        ask=["please unlock my account", "help me reset the password", "I want to update my details",
             "please verify my identity", "can you close my account"]),
    "shipping": dict(
        subj=["my order", "the package", "the parcel", "my delivery", "the shipment",
              "the tracking number", "my item", "the courier"],
        prob=["is late", "arrived damaged", "never arrived", "was sent to the wrong address",
              "is stuck in transit", "is missing", "shows no update", "was left outside"],
        ask=["please send a replacement", "where is my parcel", "I need a new delivery date",
             "can you trace the shipment", "please change the delivery address"]),
}
FILLER = ["hello", "hi team", "thanks", "this is urgent", "I contacted you before",
          "please help", "I am a long time customer", "this is very frustrating"]


def make_dataset(n_per_class=150, noise=0.35, label_noise=0.04):
    rows = []
    names = list(CATS)
    for c in names:
        for _ in range(n_per_class):
            d = CATS[c]
            parts = [f"{random.choice(d['subj'])} {random.choice(d['prob'])}"]
            if random.random() < 0.7:
                parts.append(random.choice(d["ask"]))
            # noise: a clause borrowed from another category (makes task non-trivial)
            if random.random() < noise:
                o = CATS[random.choice([x for x in names if x != c])]
                parts.append(f"also {random.choice(o['subj'])} {random.choice(o['prob'])}")
            if random.random() < 0.5:
                parts.insert(0, random.choice(FILLER))
            random.shuffle(parts) if random.random() < 0.3 else None
            text = ", ".join(parts).capitalize() + random.choice([".", "!", "", "..."])
            label = c
            if random.random() < label_noise:  # a few mislabelled tickets
                label = random.choice([x for x in names if x != c])
            rows.append((text, label))
    random.shuffle(rows)
    return pd.DataFrame(rows, columns=["text", "label"])


# 2. Cleaning
def clean(text):
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)   # strip punctuation
    return re.sub(r"\s+", " ", text).strip()


def tokenize(text):
    return clean(text).split()


# 4a. Word vectors
def royalty_corpus(n=3000):
    """Small synthetic corpus with a gender x royalty structure, used ONLY when
    real GloVe cannot be downloaded (so the analogy has something to learn).
    Gender is marked by pronouns and gendered descriptors; royalty by court words;
    king/queen additionally share 'rule' contexts that prince/princess lack."""
    pairs = [("man", "woman"), ("king", "queen"), ("prince", "princess"), ("boy", "girl"),
             ("father", "mother"), ("brother", "sister"), ("uncle", "aunt"),
             ("husband", "wife"), ("son", "daughter")]
    sovereign = {"king", "queen"}
    heir = {"prince", "princess"}
    male_ctx = ["he", "his", "him", "himself", "sir", "lord", "handsome", "beard"]
    female_ctx = ["she", "her", "herself", "madam", "lady", "beautiful", "gown"]
    sov_ctx = ["crown", "throne", "palace", "kingdom", "royal", "rule", "ruled", "reign"]
    heir_ctx = ["crown", "palace", "royal", "inherit", "tutor", "heir", "court"]
    common_ctx = ["walked", "talked", "lived", "worked", "smiled", "travelled", "stayed", "slept"]
    places = ["village", "town", "city", "house", "garden", "market", "river", "forest"]
    sents = []
    for _ in range(n):
        m, f = random.choice(pairs)
        for w, g in ((m, male_ctx), (f, female_ctx)):
            if w in sovereign:
                role = sov_ctx
            elif w in heir:
                role = heir_ctx
            else:
                role = common_ctx
            for _ in range(3):
                sents.append(["the", w, random.choice(g), random.choice(role), random.choice(common_ctx),
                              "in", "the", random.choice(places)])
    return sents


class PPMIEmbedding:
    """Count-based embedding: co-occurrence -> PPMI -> truncated SVD."""

    def __init__(self, sentences, dim=50, window=4, min_count=2):
        freq = {}
        for s in sentences:
            for w in s:
                freq[w] = freq.get(w, 0) + 1
        self.vocab = sorted(w for w, c in freq.items() if c >= min_count)
        self.idx = {w: i for i, w in enumerate(self.vocab)}
        V = len(self.vocab)
        C = np.zeros((V, V))
        for s in sentences:
            ids = [self.idx[w] for w in s if w in self.idx]
            for i, a in enumerate(ids):
                for j in range(max(0, i - window), min(len(ids), i + window + 1)):
                    if i != j:
                        C[a, ids[j]] += 1.0 / abs(i - j)
        total = C.sum()
        pw = C.sum(1, keepdims=True) / total
        pc = (C.sum(0, keepdims=True) ** 0.75)
        pc = pc / pc.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            pmi = np.log((C / total) / (pw * pc))
        ppmi = np.nan_to_num(np.maximum(pmi, 0), neginf=0, posinf=0)
        U, S, _ = np.linalg.svd(ppmi, full_matrices=False)
        k = min(dim, len(S))
        # S^0 weighting (plain left singular vectors) + mean-centring: avoids the first
        # component dominating every vector, which makes all cosines ~1.
        vecs = U[:, :k]
        self.vectors = vecs - vecs.mean(axis=0, keepdims=True)
        norms = np.linalg.norm(self.vectors, axis=1, keepdims=True)
        self.unit = self.vectors / np.maximum(norms, 1e-9)

    def __contains__(self, w):
        return w in self.idx

    def __getitem__(self, w):
        return self.vectors[self.idx[w]]

    def most_similar(self, positive=(), negative=(), topn=5):
        v = sum(self.unit[self.idx[w]] for w in positive) - sum(self.unit[self.idx[w]] for w in negative)
        v = v / max(np.linalg.norm(v), 1e-9)
        sims = self.unit @ v
        skip = {self.idx[w] for w in list(positive) + list(negative)}
        order = [i for i in np.argsort(-sims) if i not in skip][:topn]
        return [(self.vocab[i], float(sims[i])) for i in order]

    @property
    def dim(self):
        return self.vectors.shape[1]


class GensimWrapper:
    def __init__(self, kv):
        self.kv = kv
        self.dim = kv.vector_size

    def __contains__(self, w):
        return w in self.kv

    def __getitem__(self, w):
        return self.kv[w]

    def most_similar(self, positive=(), negative=(), topn=5):
        return self.kv.most_similar(positive=list(positive), negative=list(negative), topn=topn)


def load_vectors(train_token_lists):
    try:
        api = importlib.import_module("gensim.downloader")
        kv = api.load("glove-wiki-gigaword-50")
        print("[embeddings] Loaded real GloVe: glove-wiki-gigaword-50")
        return GloVeOrWrapper(kv), "glove-wiki-gigaword-50"
    
    except Exception as e:  # gensim missing or no network
        print(f"[embeddings] GloVe unavailable ({type(e).__name__}); training local PPMI+SVD vectors instead")
        corpus = train_token_lists + royalty_corpus()
        emb = PPMIEmbedding(corpus, dim=50)        # used for ticket words + sentence vectors
        emb.analogy = PPMIEmbedding(corpus, dim=150)  # higher-rank model for the king/queen analogy
        return emb, "local PPMI+SVD (50-d)"


def GloVeOrWrapper(kv):
    return GensimWrapper(kv)


def sentence_vector(tokens, emb):
    vecs = [emb[t] for t in tokens if t in emb]
    return np.mean(vecs, axis=0) if vecs else np.zeros(emb.dim)


# Main
def main():
    output_dir = Path(__file__).resolve().parent
    df = make_dataset()
    df["clean"] = df["text"].map(clean)
    df["tokens"] = df["text"].map(tokenize)
    print(f"Dataset: {len(df)} texts, classes = {sorted(df.label.unique())}")
    print(df.label.value_counts().to_string(), "\n")
    print("Example raw   :", df.text.iloc[0])
    print("Example clean :", df.clean.iloc[0])
    print("Example tokens:", df.tokens.iloc[0], "\n")
    df[["text", "label"]].to_csv(output_dir / "tickets_dataset.csv", index=False)

    X_tr, X_te, y_tr, y_te = train_test_split(
        df, df.label, test_size=0.25, stratify=df.label, random_state=SEED)

    # TF-IDF + LogReg 
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, stop_words="english")),
        ("clf", LogisticRegression(max_iter=1000, C=3.0)),
    ])
    pipe.fit(X_tr.clean, y_tr)
    pred = pipe.predict(X_te.clean)
    labels = sorted(df.label.unique())
    acc, f1 = accuracy_score(y_te, pred), f1_score(y_te, pred, average="macro")
    print("=" * 60)
    print(f"TF-IDF baseline: accuracy {acc:.2f}, macro F1 {f1:.2f}")
    print("=" * 60)
    cm = confusion_matrix(y_te, pred, labels=labels)
    print("Confusion matrix (rows = true, cols = predicted):")
    print(pd.DataFrame(cm, index=[f"true:{l}" for l in labels], columns=labels).to_string(), "\n")
    print(classification_report(y_te, pred, digits=2))

    print("Top 10 words per class (largest positive LogReg coefficients):")
    vocab = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    coef = pipe.named_steps["clf"].coef_
    for i, c in enumerate(pipe.named_steps["clf"].classes_):
        top = vocab[np.argsort(-coef[i])[:10]]
        print(f"  {c:<10}: {', '.join(top)}")

    # Word vectors
    print("\n" + "=" * 60)
    emb, emb_name = load_vectors(list(X_tr.tokens))
    print(f"Embeddings used: {emb_name}")
    print("=" * 60)
    local = emb_name.startswith("local")
    ana = getattr(emb, "analogy", emb)   # separate 150-d model for the analogy in local mode
    if local:
        print("(local mode: 'king' neighbours/analogy use a 150-d model; ticket words use the 50-d model)")
    queries = [("king", ana), ("refund", emb), ("package", emb)] if local else \
              [("king", emb), ("computer", emb)]
    for w, m in queries:
        nn = m.most_similar(positive=[w], topn=5)
        print(f"5 nearest to '{w}': " + ", ".join(f"{x} ({sc:.2f})" for x, sc in nn))
    res = ana.most_similar(positive=["king", "woman"], negative=["man"], topn=3)
    print("\nking - man + woman -> " + res[0][0])
    print("   top-3:", ", ".join(f"{x} ({sc:.2f})" for x, sc in res))

    # Averaged sentence vectors 
    Xtr_v = np.vstack([sentence_vector(t, emb) for t in X_tr.tokens])
    Xte_v = np.vstack([sentence_vector(t, emb) for t in X_te.tokens])
    clf = LogisticRegression(max_iter=2000, C=10.0).fit(Xtr_v, y_tr)
    p2 = clf.predict(Xte_v)
    acc2, f12 = accuracy_score(y_te, p2), f1_score(y_te, p2, average="macro")

    print("\n" + "=" * 60)
    print("Feature comparison (same split, same classifier family)")
    print("=" * 60)
    print(pd.DataFrame({
        "features": ["TF-IDF (1-2 grams)", f"Avg word vectors [{emb_name}]"],
        "accuracy": [round(acc, 3), round(acc2, 3)],
        "macro_F1": [round(f1, 3), round(f12, 3)],
    }).to_string(index=False))


if __name__ == "__main__":
    main()