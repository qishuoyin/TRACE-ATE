"""Embeddings of the posts, with late chunking.

The model reads the whole post. Its token states are then averaged within groups of
sentences, so each group's vector also reflects the text around it.
"""

import logging
import os

import numpy as np
import pandas as pd
from tqdm import tqdm

from experiments.hidden_states.pooling import chunk_spans

log = logging.getLogger(__name__)


def late_chunk_embed_story(
    text: str,
    tokenizer,
    model,
    max_length: int = 32768,
    sentences_per_chunk: int = 3,
    max_chunks: int = 10,
) -> np.ndarray:
    """Embed one story; returns one row per group of sentences."""
    import torch
    chunk_char_spans = chunk_spans(text, sentences_per_chunk, max_chunks)
    if not chunk_char_spans:
        return np.zeros((0, model.config.hidden_size))

    # Tokenize the whole story, and keep each token's position in the text.
    encoded = tokenizer(
        text,
        return_tensors="pt",
        return_offsets_mapping=True,
        max_length=max_length,
        truncation=True,
    )
    offsets = encoded.pop("offset_mapping")[0].tolist()
    encoded = encoded.to(model.device)

    # One pass over the whole story.
    with torch.no_grad():
        token_embeddings = model(**encoded).last_hidden_state[0]  # one row per token

    # Average the tokens of each group.
    hidden_dim = token_embeddings.shape[-1]
    chunk_embeddings = []

    for char_start, char_end in chunk_char_spans:
        token_indices = [
            i for i, (ts, te) in enumerate(offsets)
            if ts >= char_start and te <= char_end and te > ts  # skip special tokens
        ]
        if token_indices:
            emb = token_embeddings[token_indices].mean(dim=0)
        else:
            emb = torch.zeros(hidden_dim, device=token_embeddings.device)

        chunk_embeddings.append(emb.cpu().float().numpy())

    return np.stack(chunk_embeddings)


def process_dataset(input_csv, output_dir, model_name, max_length,
                    sentences_per_chunk, max_chunks):
    """Embed every story and write ``posts.csv`` and ``features/late_chunk.npy``."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    os.makedirs(output_dir, exist_ok=True)

    log.info("reading %s", input_csv)
    df = pd.read_csv(input_csv)
    log.info("%d stories", len(df))
    log.info("sentences_per_chunk=%s, max_chunks=%s", sentences_per_chunk, max_chunks)

    log.info("loading %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        model_name,
        trust_remote_code=True,
        dtype=torch.bfloat16,
    )
    if torch.cuda.is_available():
        model = model.cuda()
        log.info("using CUDA")
    else:
        log.info("using the CPU")
    model.eval()

    hidden_dim = model.config.hidden_size
    total_dim = max_chunks * hidden_dim
    log.info("embedding size: %d * %d = %d", max_chunks, hidden_dim, total_dim)

    checkpoint_path = os.path.join(output_dir, "late_chunk_checkpoint.npz")
    start_idx = 0
    if os.path.exists(checkpoint_path):
        ckpt = np.load(checkpoint_path)
        start_idx = int(ckpt["processed"])
        embeddings = ckpt["embeddings"]  # one row per story
        chunk_counts = ckpt["chunk_counts"].tolist()
        log.info("resuming from the checkpoint at story %d/%d", start_idx, len(df))
    else:
        embeddings = np.zeros((len(df), total_dim), dtype=np.float32)
        chunk_counts = [0] * len(df)

    log.info("embedding the stories with late chunking")
    for i in tqdm(range(start_idx, len(df)), initial=start_idx, total=len(df), desc="Embedding"):
        story = str(df.iloc[i]["story"]).strip()
        if not story:
            continue

        # One row per group of sentences.
        chunk_embs = late_chunk_embed_story(
            story, tokenizer, model,
            max_length=max_length,
            sentences_per_chunk=sentences_per_chunk,
            max_chunks=max_chunks,
        )

        # Join the groups and fill up with zeros.
        chunk_counts[i] = chunk_embs.shape[0]
        flat = chunk_embs.reshape(-1).astype(np.float32)
        embeddings[i, :len(flat)] = flat

        # Save progress every 1000 stories.
        if (i + 1) % 1000 == 0:
            np.savez_compressed(
                checkpoint_path,
                embeddings=embeddings,
                chunk_counts=np.array(chunk_counts),
                processed=np.array(i + 1),
            )
            log.info("checkpoint saved at story %d/%d", i + 1, len(df))

    # Written together, so that both files have the same order.
    emb_path = os.path.join(output_dir, "features", "late_chunk.npy")
    os.makedirs(os.path.dirname(emb_path), exist_ok=True)
    np.save(emb_path, embeddings)
    meta = df[["post", "top_verdict", "rand_verdict"]].copy()
    meta["num_chunks"] = chunk_counts
    meta.to_csv(os.path.join(output_dir, "posts.csv"), index=False)
    if os.path.exists(checkpoint_path):
        os.remove(checkpoint_path)
    log.info("wrote %s with shape %s", emb_path, embeddings.shape)
