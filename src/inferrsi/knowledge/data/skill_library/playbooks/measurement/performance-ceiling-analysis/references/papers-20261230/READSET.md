# Pack B exact readset and provenance

One paper. The original arXiv abstract page was used to verify title, identifier, version and license, followed by the versioned full HTML and the text of the versioned PDF. Checked 2026-12-30. All results are author-reported; empirical_validation: **not_run**. The downloaded files are outside this deliverable tree. The bibliography supplies unread leads only; no second paper or implementation was opened.

## Pin and actual inspection

- **ReaDy: Recurrent States as Dynamic Context for Speculative Drafting in Hybrid Linear Attention Large Language Models**, [2610.20503v2](https://arxiv.org/abs/2610.20503v2), CC BY 4.0, code at <https://github.com/StartLuxLabs/ReaDy>. Abstract; §§1–6, including §2 and its Equations (1)–(2), §3.1 (state interface, position-conditioned reading, fusion and residual injection, drafting/verification/commitment), §3.2 (state-access footprint, data movement, operator latency) and §§4.1–4.4; Appendices A (Propositions 1–2 and proofs), B (training details, Tables 7–8), C (qualitative example), D (background, target and drafter architectures) and E (draft-prefix survival protocol). Tables 1–8 and all numbered equations were read as text. Figures 1–6 were read as captions and surrounding text only; no figure was rendered or digitized. [Detailed scope/evidence](references/ready.md)

"Read" does not mean numerically digitized, reproduced, implementation-matched or independently verified. Numerical claims keep the paper's own conditions.

## Local original-byte checksums

SHA-256 of the downloaded versioned files:

- PDF (4,669,068 bytes): `bfb2dfddd4d1c4cfe3854aa080cbab61526ff9c780eeca62c79b971a501adc52`
- HTML (272,041 bytes): `b6aabb4f8d307c96569eeab680d938339c06658f75d2cb04135f2811eb544338`

The PDF was read through text extraction (`pdftotext -layout`, 12 pages); it was not rendered. Dynamic arXiv page chrome may change without changing the versioned paper. Pin the version and these digests, not a claim that web rendering is immutable.

## Prior-readset check

[Pack A](../papers-20261015/READSET.md) covers optimization modeling and experiment governance and does not include this paper. The #177 research note for ReaDy is the earlier extraction of this source; its numbers agree with this readset.
