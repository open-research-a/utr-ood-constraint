# Why the encoder runs at fp32

The OOD score *is* the embedding. A candidate is inside the trust region when
its kNN distance to the reference corpus falls below that corpus's self-kNN
percentile, and the p90 threshold is about 0.023 in cosine distance.

Under bf16 autocast the same forward pass moves an L2-normalised embedding by a
cosine distance of up to about 2.6e-3 — roughly a tenth of the threshold being
tested. That is not noise around a measurement; it is a measurable shift of the
instrument, and bf16 rounding differs between implementations, so a score
computed that way is specific to one implementation's arithmetic.

At fp32 the arithmetic is reproducible across implementations. The clean-room
encoder shipped here and the original authors' own implementation agree, at
fp32, to a per-row cosine distance of median 0.0 and maximum 2.4e-7; the MRL
predictions agree to max|diff| = 4.6e-5.

For this reason the precision is part of what an embedding cache records
(`precision = "fp32"` in `configs/ood.toml`), and a cache built at one precision
is refused for a run at another rather than silently reused.

The `legacy-utr-insight` backend, which would allow bf16 scoring through the
original authors' own code, is absent: that code comes from a fork whose
upstream repository states no licence, so it cannot be redistributed here.
Selecting the backend raises.
