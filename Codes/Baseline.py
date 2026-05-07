import pandas as pd
import os

DATA_PATH = "reviews_segment.pkl"
OUTPUT_DIR = "../Outputs/Baseline/"

QUERIES = {
    "audio_quality": {"aspect": ["audio", "quality"], "opinion": ["poor"]},
    "wifi_signal": {"aspect": ["wifi", "signal"], "opinion": ["strong"]},
    "mouse_button": {"aspect": ["mouse", "button"], "opinion": ["click", "problem"]},
    "gps_map": {"aspect": ["gps", "map"], "opinion": ["useful"]},
    "image_quality": {"aspect": ["image", "quality"], "opinion": ["sharp"]},
}

def baseline_write_ids(path, ids):
    with open(path, "w") as f:
        for rid in ids:
            f.write(str(rid).replace("'", "") + "\n")

def baseline_match(text, words):
    return any(w in text for w in words)

def baseline_run():
    print("Loading data...")

    df = pd.read_pickle(DATA_PATH)

    if "review_text" not in df.columns:
        if "reviewText" in df.columns:
            df["review_text"] = df["reviewText"]
        else:
            print("Could not find the review text column.")
            print("Columns:", df.columns)
            return

    df["clean_text"] = df["review_text"].str.lower().fillna("")

    if "review_id" not in df.columns:
        df["review_id"] = df.index

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Running baseline...\n")

    for name, info in QUERIES.items():
        print("Working on:", name)

        aspect = [a.lower() for a in info["aspect"]]
        opinion = [o.lower() for o in info["opinion"]]

        # Test 1
        t1 = df[df["clean_text"].apply(
            lambda t: baseline_match(t, aspect)
        )]["review_id"].tolist()
        baseline_write_ids(f"{OUTPUT_DIR}{name}_test1.txt", t1)

        # Test 2
        t2 = df[df["clean_text"].apply(
            lambda t: baseline_match(t, aspect) and baseline_match(t, opinion)
        )]["review_id"].tolist()
        baseline_write_ids(f"{OUTPUT_DIR}{name}_test2.txt", t2)

        # Test 3
        t3 = df[df["clean_text"].apply(
            lambda t: baseline_match(t, aspect) or baseline_match(t, opinion)
        )]["review_id"].tolist()
        baseline_write_ids(f"{OUTPUT_DIR}{name}_test3.txt", t3)

    print("\nBaseline complete.")

if __name__ == "__main__":
    baseline_run()