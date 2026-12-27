"""Native-scale, five-frame RGB inputs for video restoration experiments.

Run the following commands from the package root with Python 3.12.

    python -B -m unittest inputs.test_inputs
    python -B -m inputs fetch --source sources --only Vid4
    python -B -m inputs prepare --source sources --output clips --only Vid4
    python -B -m inputs verify --output clips --only Vid4

Omit --only for the entire collection. Only fetch uses the network. Prepare
also accepts manually obtained files with the same names and digests. Supply
testset_<name>.tar.gz at the source root and KoNViD MP4s in its konvid
subdirectory. A local KoNViD catalogue is optional for offline preparation.
Reserve 6 GB for inputs and outputs. Use a fresh output directory for a new
run. Existing bundles are verified and never silently replaced.

Use numpy==2.2.4, Pillow==11.1.0, opencv-python==4.11.0.86 and requests.
For an existing bundle, load and training_indices only require NumPy.
The read-only interface supports Python 3.9 with a compatible NumPy build.
The MP4 reference decoder uses OpenCV CAP_FFMPEG with libavcodec 58.134.100
and libavformat 58.76.100. Matching Python package versions alone cannot
guarantee identical native decoders. Verify the ordered row digest and every
RGB window. A mismatch stops preparation. Use --strict-npz to additionally
require the original compressed bytes. ZIP compression can vary across
library builds even with identical arrays. Runtime metadata and JSON line
endings do not enter the canonical row digest.

The VRT v0.0 archives provide DAVIS-train, DAVIS-test, Set8, Vid4, UDM10
and REDS4. DAVIS-train is a 90-video pool. Use training_indices(rows) on
that pool to select the 74 videos unused in preliminary experiments. Each
video contributes six five-frame windows. Some short sequences reuse frames.
Use (collection, video) as the grouping key. Names can recur across sources.
All test windows are preserved here. Evaluation-specific subsets belong to
the corresponding experiment configuration.

VRT source and upstream dataset citations
    https://github.com/JingyunLiang/VRT/releases/tag/v0.0
    https://github.com/JingyunLiang/VRT
KoNViD-1k research access and citation
    https://database.mmsp-kn.de/konvid-1k-database.html
    https://doi.org/10.1109/QoMEX.2017.7965673

The KoNViD sample uses a third-party mirror with pinned object digests.
The filename inventory agrees with the public DOVER KoNViD list. The
mirror was not compared byte-for-byte with the full original ZIP. Distinct
Flickr IDs do not guarantee distinct creators or scenes. No media or model
weights are distributed. Obtain the data under their original terms, cite
the datasets and check per-item permissions before displaying any frames.
"""

from .bundle import load, training_indices
from .contracts import CONTRACTS, PILOT_VIDEOS

__all__ = ["load", "training_indices", "CONTRACTS", "PILOT_VIDEOS"]
