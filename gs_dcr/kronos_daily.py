"""Exact one-step Kronos sampler with a common causal prefix across draws."""

import numpy as np
import torch
from torch.nn import functional as F


def decode_terminal(tokenizer, prefix_tokens, sampled_tokens):
    """Decode only the last token for each branch, sharing the identical historical keys/values."""

    def embed(tokens):
        return tokenizer.post_quant_embed(tokenizer.indices_to_bits(tokens, half=True))

    hist, tail = embed(prefix_tokens), embed(sampled_tokens)
    for layer in tokenizer.decoder:
        att = layer.self_attn

        def heads(proj, values):
            batch, length = values.shape[:2]
            return (
                proj(values)
                .reshape(batch, length, att.n_heads, att.head_dim)
                .transpose(1, 2)
            )

        a, b = layer.norm1(hist), layer.norm1(tail)
        past_k, past_v = heads(att.k_proj, a), heads(att.v_proj, a)
        q, k, v = heads(att.q_proj, b), heads(att.k_proj, b), heads(att.v_proj, b)
        cos, sin = att.rotary._update_cos_sin_cache(q, hist.shape[1] + 1)

        def rotate(vec, c, s):
            return vec * c + att.rotary._rotate_half(vec) * s

        past_k = rotate(past_k, cos[:, :, :-1], sin[:, :, :-1])
        q, k = [rotate(x, cos[:, :, -1:], sin[:, :, -1:]) for x in (q, k)]
        # Last query sees the whole prefix and its own key, exactly as causal attention does.
        scores = torch.cat(
            (
                torch.einsum("nhd,hld->nhl", q[:, :, 0], past_k[0]).unsqueeze(2),
                (q * k).sum(-1, keepdim=True),
            ),
            dim=-1,
        )
        weight = (scores * (att.head_dim**-0.5)).softmax(-1)
        update = (
            torch.einsum("nhl,hld->nhd", weight[:, :, 0, :-1], past_v[0]).unsqueeze(2)
            + weight[:, :, :, -1:] * v
        )
        tail = tail + att.out_proj(update.transpose(1, 2).reshape_as(tail))
        tail = tail + layer.ffn(layer.norm2(tail))
        hist = layer(hist)
    return tokenizer.head(tail)[:, 0]


@torch.inference_mode()
def sample_day(predictor, history, timestamps, paths, rng, verify=False):
    from model.kronos import top_k_top_p_filtering

    tok, net = predictor.tokenizer, predictor.model
    mean = history.mean(axis=0)
    scale = history.std(axis=0) + 1e-5
    x = torch.from_numpy(
        np.clip((history - mean) / scale, -5, 5)[None].astype("float32")
    )
    stamp = torch.as_tensor(timestamps[None], dtype=torch.float32)
    ids = tok.encode(x, half=True)
    logits, context = net.decode_s1(ids[0], ids[1], stamp)

    def probabilities(logits):
        return top_k_top_p_filtering(logits.clone(), 0, 0.9).softmax(-1)

    first = torch.multinomial(
        probabilities(logits[:, -1]), paths, replacement=True, generator=rng
    ).T
    unique, inv = first[:, 0].unique(return_inverse=True)
    # Sibling attention in the pinned upstream uses one query and the entire historical context.
    layer = net.dep_layer
    att = layer.cross_attn

    # Upstream decode_s2 calls RoPE with a single query (position zero):
    # the cached cosines are one and the sines zero for every historical key.
    # Batch the unique sibling queries on a single shared key/value sequence.
    def heads(values):
        return values.reshape(1, -1, att.n_heads, att.head_dim).transpose(1, 2)

    query = heads(att.q_proj(net.embedding.emb_s1(unique)))
    keys = heads(att.k_proj(context))
    values = heads(att.v_proj(context))
    update = F.scaled_dot_product_attention(query, keys, values)
    update = att.out_proj(update.transpose(1, 2).reshape(len(unique), att.d_model))
    logits = net.head.cond_forward(layer.norm(context[0, -1] + update))
    if verify:
        count = min(8, len(unique))
        ref = net.decode_s2(context.expand(count, -1, -1), unique[:count, None])[:, -1]
        torch.testing.assert_close(logits[:count], ref, rtol=3e-5, atol=2e-5)
    second = torch.multinomial(probabilities(logits)[inv], 1, generator=rng)
    # A repeated token pair decodes to exactly the same OHLCV at a given origin.
    # Keep its Monte Carlo multiplicity while decoding each distinct pair once.
    radix = logits.shape[-1]
    pair, back = (first[:, 0] * radix + second[:, 0]).unique(return_inverse=True)
    unique_terminal = [pair[:, None] // radix, pair[:, None] % radix]
    terminal = decode_terminal(tok, ids, unique_terminal)[back]
    if verify:
        size = min(paths, 16)
        reference = tok.decode(
            [
                torch.cat((prefix.expand(size, -1), last[:size]), dim=1)
                for prefix, last in zip(ids, (first, second))
            ],
            half=True,
        )[:, -1]
        torch.testing.assert_close(terminal[:size], reference, rtol=3e-5, atol=2e-5)
    return (terminal[:, 3].numpy() * scale[3] + mean[3]) / history[-1, 3] - 1
