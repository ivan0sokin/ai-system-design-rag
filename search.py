import json
import re
from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import file_digest
from itertools import batched, chain, pairwise
from pathlib import Path

import pandas as pd
import torch
from huggingface_hub import snapshot_download, try_to_load_from_cache
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "data/rfc6455.txt"
QUESTIONS = ROOT / "data/questions.tsv"
RESULTS = ROOT / "results"
CHUNKS_PATH = RESULTS / "chunks.tsv"
RANKINGS_PATH = RESULTS / "rankings.tsv"
METRICS_PATH = RESULTS / "metrics.tsv"
MODEL_DIR = ROOT / "model_data"
MODEL_HASHES = ROOT / "data/model_hashes.json"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"

PAGE_MARKS_REGEX = re.compile(r"^(?:RFC 6455|Fette & Melnikov).*", re.MULTILINE)
SECTIONS_REGEX = re.compile(r"^(\d+(?:\.\d+)*)\. +", re.MULTILINE)
LAST_SECTION = "12"
CHUNK_SIZE = 192
BATCH_SIZE = 32

BASELINE = "baseline"
STRUCTURED = "structure-aware"
PROMOTION_TOP_K = 15
MIN_CHILD_SCORE = 0.0
MIN_CHILDREN = 2
MIN_COVERAGE = 0.5
SIBLING_WEIGHT = 0.3

HIT_K, MRR_K = 5, 10
TOP_K = max(HIT_K, MRR_K)
HIT, MRR = f"Hit@{HIT_K}", f"MRR@{MRR_K}"
PRECISION = 4
MISSING_RANK = 0
ALL_TYPES = "all"
CHUNK_COLUMNS = ["method", "chunk", "section_id", "begin", "end", "title"]
RANK_COLUMNS = ["id", "type", "gold", "method", "rank", f"top{TOP_K}"]

def load_model():
    hashes = json.loads(MODEL_HASHES.read_text())
    cached = all(
        isinstance(try_to_load_from_cache(MODEL, name, cache_dir=MODEL_DIR), str)
        for name in hashes
    )
    folder = snapshot_download(MODEL, cache_dir=MODEL_DIR, allow_patterns=list(hashes), local_files_only=cached)
    for name, expected in hashes.items():
        with (Path(folder) / name).open("rb") as file:
            if file_digest(file, "sha256").hexdigest() != expected:
                raise ValueError(f"SHA-256 mismatch for {name} in {folder}")
    return SentenceTransformer(folder, device=DEVICE, local_files_only=True).eval()

def read_corpus(tokenizer):
    text = PAGE_MARKS_REGEX.sub("", CORPUS.read_text(encoding="utf-8"))
    sections, titles, children = [], {}, defaultdict(list)
    for heading, following in pairwise(SECTIONS_REGEX.finditer(text)):
        sid = heading[1]
        body = text[heading.end() : following.start()]
        titles[sid] = body.splitlines()[0]
        ids = tokenizer.encode(body, add_special_tokens=False, verbose=False)
        sections.append([(sid, token) for token in ids])
        parent = sid.rpartition(".")[0]
        if parent:
            children[parent].append(sid)
        if sid == LAST_SECTION:
            break
    return sections, titles, children

def split_chunks(streams):
    chunks, sources = [], []
    for stream in streams:
        for chunk in batched(stream, CHUNK_SIZE):
            owners, tokens = zip(*chunk)
            chunks.append(tokens)
            sources.append(Counter(owners))
    return chunks, sources

@torch.inference_mode()
def embed_chunks(model, chunks):
    tok = model.tokenizer
    vectors = []
    for batch in batched(chunks, BATCH_SIZE):
        rows = [[tok.cls_token_id, *ids, tok.sep_token_id] for ids in batch]
        inputs = tok.pad({"input_ids": rows}, return_tensors="pt", verbose=False)
        vectors.append(model(inputs.to(model.device))["sentence_embedding"])
    return torch.cat(vectors)

def rank(similarities, sources, children):
    matches = defaultdict(list)
    for score, owners in zip(similarities, sources, strict=True):
        for sid, overlap in owners.items():
            matches[sid].append((score, overlap))
    scores = {sid: max(values) for sid, values in matches.items()}
    ordered = sorted(scores, key=scores.get, reverse=True)
    if not children:
        return ordered[:TOP_K]

    top = ordered[:PROMOTION_TOP_K]
    support = {sid: scores[sid][0] for sid in top if scores[sid][0] > MIN_CHILD_SCORE}
    for parent, kids in children.items():
        hits = [support[kid] for kid in kids if kid in support]
        if len(hits) >= MIN_CHILDREN and len(hits) / len(kids) >= MIN_COVERAGE:
            best = max(hits)
            promoted = best + SIBLING_WEIGHT * (sum(hits) - best)
            score, overlap = scores[parent]
            scores[parent] = max(score, promoted), overlap
    return sorted(scores, key=scores.get, reverse=True)[:TOP_K]

def search(texts):
    model = load_model()
    sections, titles, children = read_corpus(model.tokenizer)
    queries = model.encode(texts, convert_to_tensor=True)
    methods = (
        (BASELINE, [chain.from_iterable(sections)], {}),
        (STRUCTURED, sections, children),
    )
    for method, streams, tree in methods:
        chunks, sources = split_chunks(streams)
        index = embed_chunks(model, chunks)
        scores = (queries @ index.T).tolist()
        results = [rank(row, sources, tree) for row in scores]
        yield method, titles, sources, results

def save_results(mapping, rankings):
    chunks = pd.DataFrame(mapping, columns=CHUNK_COLUMNS)
    ranks = pd.DataFrame(rankings, columns=RANK_COLUMNS)
    rows = pd.concat([ranks.assign(type=ALL_TYPES), ranks])
    rows["n"] = 1
    rows[HIT] = rows["rank"].between(1, HIT_K)
    rows[MRR] = rows["rank"].map(lambda r: 1 / r if 1 <= r <= MRR_K else 0)
    groups = rows.groupby(["method", "type"], as_index=False, sort=False)
    metrics = groups.agg({"n": "sum", HIT: "mean", MRR: "mean"}).round(PRECISION)

    RESULTS.mkdir(exist_ok=True)
    chunks.to_csv(CHUNKS_PATH, sep='\t', index=False)
    ranks.to_csv(RANKINGS_PATH, sep='\t', index=False)
    metrics.to_csv(METRICS_PATH, sep='\t', index=False)
    print(metrics.to_string(index=False))


def main(query=None):
    if query:
        for method, titles, _, results in search([query]):
            table = pd.DataFrame({"section_id": results[0]})
            table["title"] = table.section_id.map(titles)
            print(method)
            print(table.to_string(index=False))
        return

    questions = pd.read_csv(QUESTIONS, sep='\t', dtype=str)
    mapping, rankings = [], []
    for method, titles, sources, results in search(questions.question.tolist()):
        offset = 0
        for i, owners in enumerate(sources, 1):
            for sid, size in owners.items():
                mapping.append((method, i, sid, offset, offset + size, titles[sid]))
                offset += size
        for q, top in zip(questions.itertuples(), results, strict=True):
            if q.gold not in titles:
                raise ValueError(f"Unknown gold section ID: {q.gold}")
            position = top.index(q.gold) + 1 if q.gold in top else MISSING_RANK
            rankings.append((q.id, q.type, q.gold, method, position, " ".join(top)))

    save_results(mapping, rankings)

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("query", nargs="?")
    main(parser.parse_args().query)
