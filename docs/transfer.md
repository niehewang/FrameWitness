# Content transfer and matched input controls

Use the same trained fusion modules, public front ends, clip preparation, numerical settings and codec as for the KoNViD experiment. Prepare the three additional collections in the directory `collections/prepared` as described in the [README](../README.md). Supply `ucf.npy` for UCF101, `live.npy` for LSVQ and `reds.npy` for REDS. Each array contains 128 five-frame crops in uint8 RGB format with shape (128, 5, 128, 128, 3). The loader verifies checksums for the complete files, then groups consecutive clips into sixteen sets of eight. The distribution includes no footage.

Run from the project root in the inference environment. Supply the paths used during fusion training and the completed KoNViD study. Both output directories must be new.

~~~sh
python -B -m unittest discover -s framewitness/tests -p test_transfer.py
python -B transfer_experiment.py --clips clips --models fastdvdnet --fusion fusion --holdout holdout --panels collections/prepared --out transfer --workers 4
python -B transfer_results.py --transfer transfer --out transfer-results
~~~

The evaluation checks the training identities, query seeds, local reference outputs, symmetric midpoints and shared carriers. The optional `--example` flag on the first experiment command saves the queries and five response batches for the first REDS group and owner in `illustrations.npz`. Use these locally under the original data terms. The numeric analysis uses the same observations with or without this file.

## Study design

The external corpora use the two-frame probe (`gap2`) at QP 32. Each observation has a known source video group and owner. The service supplies one of fourteen heads behind either its native or exchanged front, relative to the owner. The fourteen slots are the original head, its continuation and twelve independent heads. This stage measures ranking only. For the same owners and independent heads, the five controls on the original KoNViD groups use direct RGB8 and QP 32 and 38. In all there are 64 × 28 × (3 + 5 × 3) = 32,256 observations.

| Control | Change to the input |
|---|---|
| gap10 | Radius ten, six steps of 2.5 and final signed truncation toward zero |
| oneside | Optimize one member of the pair and hold the other at its noisy midpoint |
| random2 | Random signs at the largest feasible symmetric displacement in the last two frames |
| far_gap | Optimize only the last frame using the same two-front contrast |
| refresh | Keep the center frame and refresh the Gaussian noise on the four other frames |

## Reading the results

`analysis.json` contains the design, per-corpus tables, intervals, valid counts and projection diagnostics. The key `ucf_gap2_32_direction` selects the projected, pooled tile score on UCF101. For `konvid_far_gap_32_direction` the last-frame control replaces the probe. Each three-digit cell selects exact (0) or continued (1) reuse, installation of the positive, and installation of the independent rivals. The latter two digits use 0 for the owner's native front and 1 for the exchanged front. Cells 010 and 011 therefore place the exact copy behind the exchanged front in both cases.

The field `win` gives the fraction of 768 comparisons won with half credit for ties. Multiplying `top` by 64 gives the number of first places with fractional tie credit. For KoNViD, `paired_win` is the original two-frame probe minus the named control. For the three external corpora, `paired_win` is the current readout minus its named comparator. The pointwise 95% percentile intervals use 20,000 shared draws of groups and independent heads stratified by training front. They condition on the four owners.

| Resolution | Projection | Mean of window cosines | Cosine after pooling |
|---|---|---|---|
| Tiles | No | blocks | tile |
| Tiles | Yes | tile_exclusive | direction |
| Pixels | No | luma | pooled_luma |
| Pixels | Yes | exclusive | pooled_exclusive |

The analysis recomputes tile scores from signed integer sums and pixel scores from integer inner products. It checks both front hypotheses before taking their maximum. Each hypothesis applies to the entire group. A zero denominator contributes zero and retains its place in the sample. `endpoints.npz` stores the corresponding score and validity arrays with axes group, owner, relative front and head. Opening the arrays does not require object deserialization.
