"""FrameWitness investigates temporal component reuse in video denoisers.

The core API needs NumPy and PyTorch. For compressed delivery install FFmpeg
with libx264 and FFprobe. No model, video or external source is fetched on
import. Run the synthetic checks from the directory containing this package
with python -B -m unittest discover -s framewitness/tests -v.

Example using floating-point RGB windows and compatible denoisers:

    query_seed, quality_seed, mask_seed = video_seeds(index)
    q, w = make_pairs(clean, models["owner"], "far", query_seed)
    target = w.permute(0, 2, 3, 1).cpu().numpy()
    for qp, raw, delivered in observations(models, ("owner", "candidate"), q, (0, 32, 38)):
        a = observed_centers(raw)
        b = observed_centers(delivered)
        result = similarity(a["owner"], b["candidate"], target, b["owner"])

The raw-reference response cosine is the mean of result["score"] within
one source video. Each candidate receives the same twelve five-frame calls
for a video with six windows. Repeated windows, models and delivery channels
are dependent observations. A high score alone cannot establish ownership.

Use restorer for controlled training and probe construction, delivery for
closed GOPs, measure for aligned observations, baselines for fixed-query
RGB adaptations and fastdvd_adapter for independently supplied FastDVDnet
assets. The latter combines two temporal stages. Independent training of
the two upstream checkpoints is not assumed.
"""

from .baselines import compare, prepare_owner, zest_masks, zest_similarity
from .delivery import cos, delta, encode, pack
from .fastdvd_adapter import build_cross, load_pair, preflight
from .measure import masked, observations, observed_centers, quality, similarity, video_seeds
from .restorer import (
    CONTINUATION_SEEDS,
    SPATIAL_SEEDS,
    TEMPORAL_SEEDS,
    Denoise,
    Local,
    Residual,
    assemble,
    configure,
    fit_controlled,
    make_pairs,
    render,
    train,
)

__all__ = [
    "CONTINUATION_SEEDS", "SPATIAL_SEEDS", "TEMPORAL_SEEDS", "Denoise", "Local",
    "Residual", "assemble", "build_cross", "compare", "configure", "cos", "delta",
    "encode", "fit_controlled", "load_pair", "make_pairs", "masked", "observations",
    "observed_centers", "pack", "preflight", "prepare_owner", "quality", "render",
    "similarity", "train", "video_seeds", "zest_masks", "zest_similarity",
]
