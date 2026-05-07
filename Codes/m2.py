#Credit : SBERT template shared by Navid (TA), with modifications
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from sentence_transformers import SentenceTransformer
import torch
import os
import re

def loadLex():
    with open("positive-words.txt", "r", encoding="ISO-8859-1") as f:
        pos = {w.strip() for w in f if w.strip() and not w.startswith(";")}
    with open("negative-words.txt", "r", encoding="ISO-8859-1") as f:
        neg = {w.strip() for w in f if w.strip() and not w.startswith(";")}
    return pos, neg

def lexicon_match(sentence, polarity, pos_lex, neg_lex):
    tokens = set(re.findall(r'\b\w+\b', sentence.lower()))
    if polarity == "pos":
        return any(w in pos_lex for w in tokens)
    elif polarity == "neg":
        return any(w in neg_lex for w in tokens)
    return False

def save_results(indices, dataset, filename):
    out = "../Outputs/AdvancedModel/M2/"
    os.makedirs(out, exist_ok=True)
    seen = set()
    with open(out + filename, "w") as f:
        for idx in indices:
            doc_id = str(dataset.loc[idx, "document_id"]).replace("'", "")
            if doc_id not in seen:
                seen.add(doc_id)
                f.write(doc_id + "\n")

queries = {
    "audio_quality_test4.txt": ("audio quality", ["poor", "bad", "terrible", "awful","low", "weak"]),
    "wifi_signal_test4.txt": ("wifi signal", ["strong", "fast", "stable", "great", "reliable", "solid"]),
    "mouse_button_test4.txt": ("mouse button", ["broken", "stuck", "unresponsive", "problem", "issue"]),
    "gps_map_test4.txt": ("gps map", ["accurate", "helpful", "clear", "useful", "detailed", "reliable"]),
    "image_quality_test4.txt": ("image quality", ["sharp", "clear", "bright", "vivid", "clean", "crisp"])
}

pos_lex, neg_lex = loadLex()

directory = "data.pkl"
device = "cuda" if torch.cuda.is_available() else "cpu"
similarity_threshold = 0.5

dataset = pd.read_pickle(directory)
all_data = np.stack(dataset["embedding"].values)

model = SentenceTransformer('all-MiniLM-L6-v2', device=device)

for file, (aspect, opinions) in queries.items():
    main_opinion = opinions[0]
    target_sentence = f"The {aspect} is {main_opinion}."

    embeddings = model.encode([target_sentence], convert_to_numpy=True, device=device)
    cosine_similarities = cosine_similarity(all_data, embeddings).ravel()
    indices = np.where(cosine_similarities >= similarity_threshold)[0]

    if any(w in pos_lex for w in opinions):
        polarity = "pos"
    elif any(w in neg_lex for w in opinions):
        polarity = "neg"
    else:
        polarity = None

    filtered_indices = []
    for idx in indices:
        sent = dataset.loc[idx, 'sentence'].lower()
        if aspect.split()[0] not in sent:
            continue
        if polarity is None or lexicon_match(sent, polarity, pos_lex, neg_lex):
            filtered_indices.append(idx)

    save_results(filtered_indices, dataset, file)