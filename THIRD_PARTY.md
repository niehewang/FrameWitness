# Sources and dependencies

No video, external model source or pretrained weights are bundled. Users must check the applicable access and reuse terms. Keep the original notices with any separately obtained material.

* The VRT authors provide the [evaluation archives](https://github.com/JingyunLiang/VRT/releases/tag/v0.0). Their [project](https://github.com/JingyunLiang/VRT) credits the individual collections. This implementation reads only the high-quality video sources for the controlled tests. The name DAVIS-train in that distribution denotes a combined training and validation pool.
* The [KoNViD-1k project](https://database.mmsp-kn.de/konvid-1k-database.html) provides instructions for research access. The optional helper in inputs pins a public mirror, identifies videos by their original IDs and checks per-object digests. No redistributable rights over individual videos are implied.
* [FastDVDnet](https://github.com/m-tassano/fastdvdnet/tree/c8fdf6182a0340e89dd18f5df25b47337cbede6f) is by Matias Tassano and collaborators. The linked revision provides an MIT notice. Check the terms for the separate weights. The loader reads models.py, model.pth and model_clipped_noise.pth from that revision. All three files are required for the cascade experiment.
* Python dependencies and the external FFmpeg build are distributed separately. Their authors retain their respective rights. FFmpeg must provide the libx264 encoder and a compatible decoder.

## Paired-output comparisons

* [ModelDiff](https://doi.org/10.1145/3460319.3464816) uses a vector of within-pair dissimilarities. Alongside the common-query comparison, the independent dispersion protocol uses owner gradients to optimize divergence and diversity of RGB outputs.
* [SAC](https://proceedings.neurips.cc/paper_files/paper/2022/file/ed189de2611f200bd4c2ab30c576e99e-Paper-Conference.pdf) supplies the query correlation comparison. The separate SAC-m protocol adapts its mixed inputs to video with the same patch and donor throughout each clip.
* [NFARD](https://doi.org/10.1109/TNNLS.2025.3578664) supplies the reference-distance calibration. We use aligned RGB coordinates and four control models.
* [Zest](https://openreview.net/forum?id=OUz_9TiTv9j) motivates the comparison of local regression coefficients. Video masks and reduced query counts are specific to this implementation.
* [Linear CKA](https://proceedings.mlr.press/v97/kornblith19a.html) compares centered observations. We apply it to returned images.
* [FIT-Print: Toward False-Claim-Resistant Model Ownership Verification via Targeted Fingerprint](https://ieeexplore.ieee.org/document/11557390) by Shao and collaborators motivates the FIT-ModelDiff target-bit comparison. Our video adaptation uses eight balanced bits, owner-only input gradients, six bounded updates and center-frame RGB. A separate variant estimates the bias and margin on development data.

These are independent adaptations. The original papers use different models, access assumptions, query generation or output representations.

## Additional video sources

* [UCF101](https://www.crcv.ucf.edu/research/data-sets/ucf101/) is credited to K. Soomro, A. R. Zamir and M. Shah. The input script selects one clip per included action group from a pinned [mirror](https://huggingface.co/datasets/bitmind/UCF101-Videos).
* [LIVE Video Quality Database](https://github.com/baidut/PatchVQ) is provided by the Laboratory for Image and Video Engineering at The University of Texas at Austin. Preserve its copyright notice. The acquisition helper saves that notice before downloading the first Internet Archive batch from the [LSVQ mirror](https://huggingface.co/datasets/IntMeGroup/LSVQ).
* [REDS](https://seungjunnah.github.io/Datasets/reds.html), by S. Nah and collaborators, is available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [input archive](https://huggingface.co/datasets/snah/REDS) provides the 4× bicubic training sequences. The code excludes the four development sequences and extracts centered crops.
