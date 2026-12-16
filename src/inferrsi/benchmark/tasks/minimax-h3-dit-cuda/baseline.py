"""Agent entry point. The unmodified starter dispatches to upstream PR #5691."""


def block(x, temb, tags, freqs, cu, layer):
    return layer(
        x, t_emb=temb, combined_indices=tags, rope_freqs=freqs, cu_seqlens=cu, max_seqlen=x.shape[0]
    )
