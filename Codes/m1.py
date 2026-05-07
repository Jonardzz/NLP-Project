import pandas as pd
import os, re

def load_data(path="reviews_segment.pkl"):
    df = pd.read_pickle(path)
    df["review_text_clean"] = df["review_text"].astype(str).str.lower()
    df["review_title_clean"] = df["review_title"].astype(str).str.lower()
    df["customer_review_rating"] = pd.to_numeric(df["customer_review_rating"], errors="coerce")
    return df.dropna(subset=["customer_review_rating"])

def loadLex():
    with open("positive-words.txt", "r", encoding="ISO-8859-1") as f:
        pos = {w.strip() for w in f if w.strip() and not w.startswith(";")}
    with open("negative-words.txt", "r", encoding="ISO-8859-1") as f:
        neg = {w.strip() for w in f if w.strip() and not w.startswith(";")}
    return pos, neg

def boolean_match(text, words):
    return any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in words)

def aspect_match(text, aspect_phrase, aspect_terms):
    if re.search(r"\b" + re.escape(aspect_phrase) + r"\b", text):
        return True
    return any(re.search(r"\b" + re.escape(w) + r"\b", text) for w in aspect_terms)

def M1(df, aspect, opinion, pos_lex, neg_lex):
    df["all_text"] = df["review_text_clean"] + " " + df["review_title_clean"]
    aspect_terms = aspect.lower().split()

    if opinion in pos_lex:
        polarity = "pos"
    elif opinion in neg_lex:
        polarity = "neg"
    else:
        return pd.DataFrame()

    df_bool = df[
        df["all_text"].apply(lambda t: aspect_match(t, aspect, aspect_terms)) &
        df["all_text"].apply(lambda t: boolean_match(t, [opinion]))
    ]

    if polarity == "pos":
        return df_bool[df_bool["customer_review_rating"] > 3]
    else:
        return df_bool[df_bool["customer_review_rating"] <= 3]

def save_results(df, filename):
    out = "../Outputs/AdvancedModel/M1/"
    os.makedirs(out, exist_ok=True)
    with open(out + filename, "w") as f:
        for _, r in df.iterrows():
            f.write(r["review_id"].replace("'", "") + "\n")

if __name__ == "__main__":
    df = load_data("reviews_segment.pkl")
    pos_lex, neg_lex = loadLex()

    queries = {
        "audio_quality_test4.txt": ("audio quality", "poor"),
        "wifi_signal_test4.txt": ("wifi signal", "strong"),
        "mouse_button_test4.txt": ("mouse button", "problem"),
        "gps_map_test4.txt": ("gps map", "useful"),
        "image_quality_test4.txt": ("image quality", "sharp")
    }

    for file, (aspect, opinion) in queries.items():
        out = M1(df, aspect, opinion, pos_lex, neg_lex)
        save_results(out, file)