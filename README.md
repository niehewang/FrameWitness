# FrameWitness

Can an owner recognize a temporal fusion head after a video service replaces the front end of a denoiser? FrameWitness probes the response to *future* frames. It keeps a three-frame prefix fixed, changes two frames symmetrically around a noisy input and compares decoded center frames. Eight pairs cost sixteen service requests.

## Main experiment

1. **Train.** Keep two public FastDVDnet triplet estimators fixed and fit independent second stages. Assign separate heads to ownership, local controls, development, testing and calibration.
2. **Enroll.** Optimize two-frame inputs on the local models. Remove shared response directions from the owner's tile vectors and concatenate eight windows per template. Both possible front ends see the same queries.
3. **Verify.** Rank a service by its better whole-group cosine. For an alert, compare its score with independent fits stratified by training and installed front. A second calculation accounts for uncertainty about compression.

The test concerns reuse in a controlled model family. A rank-based alert has a marginal interpretation for a fixed claim under exchangeability in the relevant stratum. Repeated observations of the same pair of heads can be correlated.

## Reproduction map

| Question | Entry points |
| --- | --- |
| Which frames carry discriminating responses? | `fusion_experiment.py`, `library_experiment.py`, `support_experiment.py` |
| Can a reused head be identified after coding? | `calibration_experiment.py`, `holdout_experiment.py`, `holdout_results.py` |
| What changes under unknown delivery? | `channel_envelope.py`, `angular_check.py` |
| How do five independently adapted protocols compare? | `independent_experiment.py`, `comparison_summary.py` |
| Do pruning and weight precision affect restoration? | `transform_experiment.py`, `transform_results.py` |
| How does ranking transfer to UCF101, LSVQ and REDS? | [Content transfer and input controls](docs/transfer.md) |

For the primary study, follow Installation and input preparation, then start at **Independent temporal fusion**. The additive and original two-stage experiments are separate diagnostic controls.

## Layout

* `inputs/` fetches, decodes and checks the registered datasets. Network access is explicit.
* `framewitness/` implements paired queries, training, video delivery, external model adapters and output similarities.
* `experiment.py` trains and evaluates the models. `comparisons.py` specifies candidates, conditions and control checks.
* `rank.py` computes paired wins, fractional first place and the margin over the strongest independent candidate.
* `response_study.py` rebuilds the development observations, checks their original per-window scores and compares seven ways of aggregating spatial responses.
* `fusion_experiment.py` and `library_experiment.py` train independent fusion models and evaluate two possible front ends.
* `temporal_support.py` and `support_experiment.py` implement paired temporal readouts and a development comparison on additional videos.
* `calibration_experiment.py` trains a separate collection of fusion models and checks for reused states.
* `holdout_experiment.py` and `holdout_results.py` evaluate frozen queries and independently replay the projected scores.
* `independent_experiment.py` and `comparison_summary.py` evaluate other query protocols and compute paired differences.
* `fusion_transforms.py`, `transform_experiment.py` and `transform_results.py` modify fusion weights and measure changes in identification and denoising quality.
* `tests/` includes small synthetic checks of the ranking conventions. Additional numerical tests are in the corresponding modules.

## Installation

Use separate environments for decoding and inference. Input preparation uses Python 3.12 and the packages in requirements-inputs.txt. The controlled GPU study uses Python 3.10, PyTorch 2.5.1 with CUDA 12.1, NumPy 2.2.6 and FFmpeg 4.4.2 with libx264. Set the number of OpenMP, OpenBLAS and MKL threads to two. Use a compatible PyTorch wheel for your device. The code disables TF32 and convolution autotuning. Different devices, native codecs and software releases can change pixel values and training trajectories. A CPU run can check the interface but does not reproduce the registered GPU random streams.

Install the appropriate requirements file in a fresh environment. These commands use the model environment.

```sh
python -B check_tree.py
python -m pip install -r requirements.txt
python -B -m unittest discover -s tests
python -B -m unittest discover -s framewitness/tests
python -B experiment.py --help
python -B response_study.py --help
python -B fusion_experiment.py --help
python -B library_experiment.py --help
python -B support_experiment.py --help
python -B calibration_experiment.py --help
python -B holdout_experiment.py --help
python -B holdout_results.py --help
python -B independent_experiment.py --help
python -B comparison_summary.py --help
python -B transform_experiment.py --help
python -B transform_results.py --help
```

## Quick start with one dataset

In the decoding environment use a fresh output directory. The first command after installation that uses the network is the explicit fetch command.

```sh
python -m pip install -r requirements-inputs.txt
python -B -m unittest inputs.test_inputs inputs.test_transfer
python -B -m inputs fetch --source sources --only Vid4
python -B -m inputs prepare --source sources --output clips --only Vid4
python -B -m inputs verify --output clips --only Vid4
```

For the complete controlled experiments, supply DAVIS-train, DAVIS-test, REDS4, Set8, UDM10 and Vid4 to `--only` in all three commands. Use separate new paths if you have already run the example. Omitting the filter also includes the separately selected KoNViD inputs. For offline use, supply matching upstream files in the source tree and skip fetch. The input module documents filenames and decoder restrictions.

## Optional additive controls

Return to the model environment and provide the prepared clips. Each output directory must be new. Use `--device cpu` for CPU checks. The default device is CUDA.

```sh
python -B experiment.py train --clips clips --out models
python -B experiment.py validation --clips clips --models models --out validation
python -B response_study.py --clips clips --models models --validation validation --out responses
python -B rank.py validation --mode far --field score --channel 32
python -B experiment.py benchmark --clips clips --models models --out benchmark
python -B rank.py benchmark --mode far --field score --channel 32
python -B rank.py benchmark --mode both --field score --channel 32 --base 1
python -B rank.py benchmark --mode random --field neg_l1 --channel 32
python -B rank.py benchmark --mode refresh --field rawread.modeldiff --channel 32
python -B rank.py benchmark --mode far --field matchedread.sac --channel 32
python -B rank.py benchmark --mode far --field rawread.nfard --channel 32 --tuned
python -B rank.py benchmark --mode zestedge --field zest.raw --channel 32
```

Use `--index 0` through `--index 46` with benchmark or cascade for a single registered video without changing seeds. Macro reporting requires all 47 distinct files. Provide all input archives for the selected experiment. The reporting program rejects partial or duplicate video lists.

The training split uses 74 of the 90 sequences in the combined DAVIS training and validation pool. Sixteen development sequences are excluded. The separate validation comparison aggregates one window from each of eight DAVIS test videos before ranking. The five-corpus benchmark uses the remaining 22 DAVIS videos, four REDS4, seven Set8, ten UDM10 and four Vid4 videos. It omits park_joy. The primary score averages six directional cosines per source video before ranking. Pooled cosine and full-output comparisons compute one score jointly. Zest fits a regression over its mask set. Each corpus receives equal weight in the macro estimate. Repeated windows and shared model parameters do not create independent trials.

Candidate labels begin with b0 or b1 for the original or replacement spatial network. Temporal indices 0 through 3 identify owners, 4 through 7 calibration controls, 8 through 15 independent candidates and 16 through 19 continued copies. Select `--base 1` to put the independent candidates on the same replacement spatial network as the positive candidate. Select `--tuned` to replace the positive with its continued copy. The primary pair fraction gives ties half credit. The top-one score splits the credit among all candidates tied for first place.

Channel 0 means raw RGB. Channels 32 and 38 use closed five-frame H.264 groups with no B frames. The validation stress condition -32 enables B frames at a nominal base setting of 32 and is available for far and refresh. The query count per candidate is 16 in validation and 12 per video in the benchmark. Zest uses separate masks at the same total call count. For validation it uses eight masks each on two anchors. In the benchmark it uses twelve masks on the first window. Its scene coverage differs from the paired probes.

The fields score, pooled, neg_l1 and matched describe the average paired cosine, concatenated cosine, negative mean absolute response error and delivery-matched cosine. For far and refresh select rawread or matchedread followed by modeldiff, sac, nfard, cka, mae or cosine. Use zest or zestedge with zest.raw or zest.matched for full-window or last-frame masks. Only the calibration-based readout uses independently trained control outputs.

## Published two-stage models

Obtain the three upstream files specified in [THIRD_PARTY.md](THIRD_PARTY.md). Keep them in one directory. Inspect the model definition before running the loader. The loader checks the pinned file digests. It does not download code.

```sh
python -B experiment.py cascade --clips clips --models fastdvdnet --out cascade
python -B rank.py cascade --cascade --mode far --channel 32
```

A label XY uses first stage X and second stage Y. A is the ordinary-noise model and B is the clipped-noise model. The contrast compares the candidate retaining the second stage to the one retaining the first. Scores for the two source directions are reported separately. These two public models do not form an independent population.

## Independent temporal fusion

Use the same verified front ends from [THIRD_PARTY.md](THIRD_PARTY.md) and the two prepared DAVIS archives. For the fusion, library, temporal support and calibration commands set OMP_NUM_THREADS and MKL_NUM_THREADS to 2 and OPENBLAS_NUM_THREADS to 1. Use the same device throughout. This separate command fits new fusion weights while keeping the three-frame front ends fixed.

```sh
python -B fusion_experiment.py --clips clips --models fastdvdnet --out fusion
```

The first two fits check whether fusion improves center-frame quality over the three-frame estimate. If both mean gains are below 0.05 dB, the run records the quality measurements and stops. Otherwise the development comparison uses four owners, four controls and eight independent alternatives. Twelve additional independent fusion heads are reserved for later evaluation. Each owner also has a continuation with a fresh optimizer.

## Two public front ends

After a complete fusion run, evaluate the two local reference hypotheses with a fixed candidate list. Both references use the same protected fusion weights. A comparison selects one reference for the full query set. The scorer does not receive the actual front label.

```sh
python -B library_experiment.py --clips clips --models fastdvdnet --fusion fusion --out library_results
```

The finite set of model variants follows Maho, Furon and Le Merrer, [Fingerprinting Classifiers With Benign Inputs](https://hal.science/hal-04176514/document#page=10), 2023, Eq. (22). This adaptation uses continuous video responses in place of the original classification distances.

## Temporal support on additional development videos

Use the completed fusion directory, the DAVIS training pool and all five benchmark collections. The two-front library comparison and this command share the same models and can run separately. Heads 16 through 27 remain reserved. No extra training takes place.

~~~sh
python -B support_experiment.py --clips clips --models fastdvdnet --fusion fusion --out support --workers 4
~~~

Three groups each contain eight videos. Use the next eight DAVIS test videos after the first eight validation videos, all four REDS4 and four Vid4 videos, then the first four eligible Set8 and first four UDM10 videos. Each contributes the center 128 by 128 crop of its third five-frame window. The noise seeds are 92800, 92841 and 92882. Each design makes one opposite-sign pair per window, or 16 service calls per candidate. The same pairs serve all readouts. The codec batches up to six candidates and checks sequential delivery against the requested one to four workers at QP 32 and 38. The experiment reuses benchmark content for development.

The suffix design optimizes the final two input frames through the native owner. Joint2 adds gradients across both local front ends. Gap2 also subtracts the mean of the four control gradients per front. Twin adds a second target for the preceding output by rotating the center carrier through 90 degrees. Twinres adds the control subtraction to Twin. The bounded designs take six signed steps of five RGB levels with radius 20. Far changes only the final input. Refresh resamples noise on all noncentral frames.

Each time and each front has its own least-squares projection of the local template outside the four control responses. The representation averages luminance over 8 by 8 tiles. The relative singular-value cutoff is 0.000001. Direction pools all center responses, early uses the preceding responses, paired concatenates the two sets of moments and phase averages their two cosines. A single front hypothesis covers all windows and both times before maximization. Suffix, twin and refresh also include the full-output comparisons.

Each of the 84 JSON files records both hypotheses and counts of changed RGB components. The corresponding NPZ stores the queries and the preceding and central outputs. The summary contains 5,040 candidate observations across delivery conditions. Read results by channel, design, metric, exact or tune, positive front and negative front. Front f0 matches the owner, f1 is exchanged. Each of three groups and four owners has equal weight. Each owner triplet lists pairwise wins, fractional first place and margin. Reused heads and videos create dependence among comparisons.

The selection field reports suffix direction separately. Eligibility covers direction and paired for suffix, joint2, gap2, twin and twinres. For exchanged positives, both negative fronts must attain at least 0.85 exact and 0.75 continued pairwise wins plus 0.60 exact first place at QP 32. The exact gain over center RGB must average at least 0.05 across negative fronts. Advancement also requires 0.75 exact wins against both fronts at QP 38. Break ties by the largest minimum QP 32 win fraction, then the largest sums of QP 38 wins and QP 32 first-place fractions, then lower gradient cost and lexical order. A null choice means no eligible design passed. This comparison only selects a design for subsequent evaluation.

## Separate calibration model bank

This calibration step uses the DAVIS archives and the same public model files. It reads only metadata from the complete fusion directory. The development windows are checked for split consistency and discarded before training.

~~~sh
python -B calibration_experiment.py --clips clips --models fastdvdnet --fusion fusion --out calibration
~~~

Seeds 29000 through 29037 alternate the two fixed fronts, giving 19 new heads per front. Each starts with a newly initialized fusion block and zero final convolution. Each receives 3,500 Adam updates on batches of twelve 48 by 48 crops from the same 444 training windows with Gaussian noise of standard deviation 25/255. The initial learning rate of 0.0008 drops by a factor of four after step 2,800. The command reloads each checkpoint, checks state hashes against all prior heads and stores the 38 records in calibration.json. The resulting 133,000 updates produce no evaluation scores or fitted thresholds. Distinct hashes alone cannot establish statistical independence.

Keep generated checkpoints, arrays and logs local and separate from the software distribution. All experiment commands require new output directories.

## Fixed KoNViD evaluation and replay

Prepare KoNViD-128 in the same input tree as DAVIS-train and DAVIS-test. Supply the complete local fusion and calibration directories from the preceding commands. Use the same device and software environment used for training. A compatible FFmpeg build and FFprobe are required. No other benchmark inputs are opened by this command.

~~~sh
python -B holdout_experiment.py --clips clips --models fastdvdnet --fusion fusion --calibration calibration --out holdout --workers 4
python -B holdout_results.py --holdout holdout --out endpoints
~~~

The primary experiment fixes gap2 and direction. It takes the third five-frame window from each of 128 videos, sorts by the SHA-256 digest of the ASCII prefix video-panel-v1/ followed by the video ID, and divides this order into 16 disjoint groups of eight. Group n uses seed 190636 + 43n. The 128 by 128 center crops supply eight query pairs per group. Each pair preserves the first three inputs. The first output must remain unchanged. The primary estimate uses the center output.

For each of four owners, each front end has one local owner and four local controls. The service bank places each exact head, its continuation, twelve reserved heads and 38 separate calibration heads on both front ends. Heads 8 through 15 are excluded. Each group records 104 service configurations under raw, QP 32 and QP 38 delivery. The 19,968 observations reuse models and videos. Treating them as independent would understate uncertainty.

Each group and owner produces one JSON file and one NPZ archive. Keep these local because the queries contain video-derived data. The archives contain RGB8 queries, luminance carriers and signed tile measurements for the preceding and central outputs. The measurements use 32-bit integer sums of the RGB differences weighted by 299, 587 and 114 over each 8 by 8 tile. Dividing by 64,000 gives the mean luminance difference. The replay command checks local file digests and recomputes the projections from singular vectors, including the two delivery-matched template banks. Its absolute tolerance is 0.00000002. Full RGB outputs are represented by digests and scores. The tile data alone cannot reconstruct the full-output baselines.

In endpoints/analysis.json, select tables, then 32_direction for the primary readout. The three digits of a cell denote exact or continued head, native or exchanged positive front and native or exchanged negative front, respectively. Zero denotes the first option on each axis. Cells 010 and 011 contrast an exchanged exact head against the two negative deployments. The criteria field reports retrieval and operating criteria separately. In endpoints.npz, scores are ordered by group, owner, deployment and head. The last axis holds the exact head, continuation, reserved indices 16 through 27 and the 38 calibration heads in seed order.

The operating rule counts calibration scores greater than or equal to the candidate in each of four training and deployment combinations. Each count uses 19 heads. Add one to the largest count and divide by 20. At level 0.05 a valid candidate must strictly exceed every calibration score. A missing direction abstains with probability value one and remains in the unconditional denominator. The calibration interpretation requires exchangeability within the covered model strata. The conditional 95% percentile summaries use 20,000 resamples of whole video groups and reserved heads stratified by training front, with owners and calibration draws held fixed.

At QP 32, the `paired_win` entries in `intervals` give the primary win rate minus each comparison win rate for the same video groups and opponents. For example, `32_010` uses an exact head on the exchanged front and negatives on the native front. The `exclusive` score uses a full-resolution luminance projection. The `ctrl_1` and `ctrl_2` scores restrict the projection to the first one or two of the four control heads. Each interval is pointwise.

## Delivery uncertainty and geometric bounds

Run these on the same 64 groups of paired measurements from the primary experiment. Each file describes one owner and video group. The channel calculation uses the maximum over twelve calibration strata, comparing a single observed score to all three possible channels. The angular analysis uses the moments of the actual installation.

~~~sh
python -B channel_envelope.py holdout channels.json
python -B angular_check.py holdout geometry.json
~~~

## Independently designed comparison queries

Use the same video groups, trained models and calibration bank as the fixed KoNViD evaluation. This command generates its own queries. It does not read the primary experiment's responses.

~~~sh
python -B independent_experiment.py --clips clips --models fastdvdnet --fusion fusion --calibration calibration --out independent --workers 4
~~~

Each protocol uses 16 five-frame requests per candidate and group. Registration uses raw RGB8 center outputs. Candidate outputs are evaluated as raw RGB and at QPs 32 and 38. The noise seed for group n is 190636 + 43n. The second seed is 87001 + 17n. Query optimization, where applicable, uses only the differentiable native owner. The service provides no gradients. These low-budget video adaptations differ from the original classification experiments.

| Protocol | Query construction | Primary readout |
| --- | --- | --- |
| natural | Two independent noisy views of each of eight clips | NFARD on aligned RGB with four controls per front, without entropy selection |
| mixed | Two donor permutations with no self-matches, a common corner patch across the five frames, then spatial transpose | SAC-m using negative mean absolute differences of the two 16 by 16 cosine matrices |
| masks | Sixteen distinct binary masks on the last frame of the first clip only, with nine regions and an unmasked first query | Zest using ordinary least-squares slope cosine |
| dispersion | Eight anchors and eight last-frame changes optimizing output divergence plus 0.5 times diversity | ModelDiff using cosine of the paired dissimilarity vectors |
| bits | Eight anchors and eight interventions for a balanced target word | FIT-ModelDiff adaptation with cosine bias cos(pi/8) and margin 0.01 |
| adjusted | The same word and starting points, with independent optimization under the development rule | FIT-ModelDiff adaptation with a bias and margin fixed on eight DAVIS development clips |

The first three protocols share a query set across owners within each protocol. Each ordered score table uses owner-relative front labels f0 and f1. Output digests for these shared jobs use physical front labels, so swap the labels for odd owners. For owner-specific jobs, both tables and output digests already use relative labels. Local templates appear in native then exchanged order. Take a maximum over the two complete front scores only after processing all queries. Bit readouts decode each candidate directly and do not select a template.

For masks, a full-rank design including the intercept is required. At most 32 consecutive seeds are tried solely to check this rank. The ridge-one score and the score normalized by mean control distance are diagnostics. A control distance no greater than 0.000000000001 makes the normalized value unavailable. If both front values are missing, omit that sensitivity summary. The mask protocol covers only one base clip.

The three owner-specific protocols change only the last frame in the second member of each pair. They use six projected steps of five RGB levels and a radius of 20. Each target word has four positive and four negative bits. A missing cosine counts as half an error in the eight-bit denominator. A word with no valid bits cannot trigger an alert. The score is one minus the bit error rate. Input-norm diagnostics quantify whether the perturbation alone distinguishes target signs.

Development calibration uses noise seed 939201 and starting seed 413706. It takes paired medians of initial and maximized cosine distances on raw RGB8 centers within each of four owners, then medians over owners. If the two distances fail to separate, adjusted is omitted and development_rule.json records the reason. No service or calibration-bank scores enter the fit.

The local output contains lineage.json, development_rule.json, summary.json and one JSON and NPZ pair per job. A file stem includes the group index, protocol and owner index or all. Each query archive contains the exact RGB8 array in request, time, channel, height and width order. The JSON records include separate per-front scores or bit diagnostics, query and response digests, and timings. There are 19,968 logical candidate observations per completed protocol. Score comparisons must calibrate each protocol and delivery condition separately, using the same identities as the primary experiment. Preserve raw responses and unavailable measurements when reporting failures.

### Paired comparison summary

After completing the holdout experiment, its replay and the independent comparisons, use the three existing directories and a new output directory. This command requires NumPy and reads local files only.

~~~sh
python -B comparison_summary.py --independent independent --holdout holdout --endpoints endpoints --out comparison
python -B -m unittest discover -s tests -p test_comparison_summary.py
~~~

The program checks the independent query bytes and score files against their recorded digests. It verifies the video grouping, training and calibration identities across experiments and recomputes the reference operating decisions from the saved scores. These checks establish local consistency. Reproducing the original RGB responses requires the evaluation programs.

In comparison/analysis.json, the tables use channel, protocol and readout labels such as 32_natural_nfard. The cell indices follow the holdout convention. The intervals section reports the primary direction result, the independent result and their paired difference at QP 32. Each difference is **primary minus independent**, including false-positive rates. A negative difference in false-positive rates favors the primary method. The 20,000 crossed resamples use identical group and model draws for both methods, with owners and calibration heads fixed. The fit section separates continuous registration diagnostics from decoded observations. Consult unavailable before interpreting missing tables.

In comparison/endpoints.npz, each label is followed by two underscores and a field name. Scores have shape (16, 4, 2, 52) for groups, owners, relative deployments and candidate slots. The first 14 slots are test cases and the remaining 38 are calibration heads. Validity flags distinguish undefined scores from observed zeros. The archive retains calibration counts and thresholds even when a relative Zest sensitivity has missing scales. For that sensitivity, use only tables marked available.

## Pruning and simulated weight quantization

Run these commands after the fixed KoNViD evaluation. Keep its environment, model checkpoints and video crops unchanged. Both output directories must be new. The replay reads the original and transformed records directly.

~~~sh
python -B transform_experiment.py --clips clips --models fastdvdnet --fusion fusion --holdout holdout --out transforms --workers 4
python -B transform_results.py --holdout holdout --transforms transforms --out transform-results
python -B -m unittest discover -s framewitness/tests -p test_transform_experiment.py
~~~

Each intervention starts from the original head and modifies only convolution kernels in the fusion stage. The front, biases and batch normalization state stay fixed. The p10 and p30 variants prune 10% and 30% of weights by magnitude within each layer. The q8 and q4 variants simulate symmetric 8-bit and 4-bit quantization per output channel. Inference uses reconstructed floating-point kernels. The experiment measures no integer hardware speedup.

Each of the four owner heads and twelve reserved negative heads receives all four interventions. Local registration, query pairs and the original 38 calibration heads stay fixed. Across 16 groups, four owners, two deployments, thirteen candidate slots, four variants and three delivery conditions, the experiment records 19,968 scores. The program checks query bytes and reference responses against the original evaluation. The replay checks projected scores against the saved integer tiles.

In `transform-results/analysis.json`, select a channel and variant such as `32_p30`. The two cell digits index the positive and negative deployments relative to the owner. Zero denotes native and one denotes exchanged. The original threshold applies unchanged to each variant. Paired differences are **transformed minus original** for wins, true-positive rates and false-positive rates. These are empirical stress tests with fixed calibration. The `utility` section reports PSNR in dB on a shared noise draw, with deployment relative to each evaluated model's own training front. It includes continued heads for quality comparisons.

In `transform-results/endpoints.npz`, suffixes `__scores` and `__valid` identify the score and validity arrays. Each has shape (16, 4, 2, 13) in group, owner, relative deployment and candidate order. Slot zero holds the transformed owner. The remaining slots hold the transformed negatives in index order from 16 to 27.

## Additional corpora and input controls

Review the [dataset conditions](THIRD_PARTY.md) first. The explicit fetch step downloads pinned archives and a deterministic subset of videos. In the input environment, run the following commands with at least 7 GiB of free space. The second command also checks the three panels against the earlier windows.

~~~sh
python -B -m inputs.transfer_fetch --source collections ucf live reds
python -B -m inputs.transfer_extract --source collections --clips clips ucf live reds
~~~

The resulting arrays are under `collections/prepared`. Follow the [transfer instructions](docs/transfer.md) for the inference commands. Each corpus contributes 128 clips. The KoNViD input controls reuse the original owners, clips and rivals.

## Data, citation and license

This archive contains source code and small synthetic tests. No videos, trained weights or measured outputs are distributed. The input specifications provide provenance and verification digests. See [THIRD_PARTY.md](THIRD_PARTY.md) for original resources, credit and the adaptations used here.

Cite the software by the title and version in CITATION.cff. No open-source license is granted with this version. All rights reserved. Check the terms of third-party resources separately.
