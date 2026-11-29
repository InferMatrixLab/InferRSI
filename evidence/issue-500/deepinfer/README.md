# DeepInfer checkout migration evidence

The sealed candidate was built twice from commit
'3d24177536313b7eb8b222ccabd22d5c4555a40f' on candidate base
'e11dbffe1c5a5d128520148bf90e0973be2ef38e'. The resulting installations
match across 3,524 files, with 1,502 catalog entries and 34 existing
host skills. Candidate generation
'sha256:a9f758decdb502c85801ba2cc1e919e5909b0d92675d811014b7f7c9c04193ed'.

The archive includes 30 native CLI call receipts and the frozen ledger
from the InferRSI v0.3.4 release wheel, along with grouped Reader
replays, exact file reads, old revisions, budget and authorization cases,
and the verifier. The two old partial judgment cards omit validation.
One referenced old package had no declared document. The candidate
preserves the two checkout identities, six required originals in source
order, and four relative links. This evidence addresses the checkout
migration and candidate installed Reader.

Reproduce from the candidate checkout with the repository's Python
dependencies installed and its 'src' directory on 'PYTHONPATH'. Unzip
the evidence and use the v0.3.4 wheel and a checkout of frozen source
'e2f3be102c66c358803ed2186ed67bf627ebcbdf'. Use a short temporary directory
on Windows. Replace the example paths with local paths.

    python path/to/verify_deepinfer_3d241775_500.py --frozen path/to/old --wheel path/to/v0.3.4.whl --source-root path/to/frozen-checkout --scratch path/to/temp --output path/to/output

The archive's inner 'SHA256SUMS' covers each payload file. The copy next
to the archive authenticates the single ZIP download.
