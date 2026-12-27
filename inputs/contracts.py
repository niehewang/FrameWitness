"""Reproducible input identities. A row digest binds order, crops, sources and pixels."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Contract:
    sequences: int
    size: int
    source: str
    rows: str
    compressed: str
    subtree: str | None = None


CONTRACTS = {
    "DAVIS-train": Contract(
        90, 816158720,
        "db0d88031542325fc0a1e62877883ed700ef94d8bb4244135fa29602ada5d2ff",
        "a1286310d982f53c2bdf0028bb9d9a4178fe7e88c55e18ffe8019541e944608c",
        "831d73fdf168dd267ec8bcbe07cfe2eb7388208b7fa95c08360690c3f8d613a3",
        "DAVIS-train",
    ),
    "DAVIS-test": Contract(
        30, 318085120,
        "fb8a69e11aa1be02bc83ed0fcbca80b55b16824f01efa4457e764584e4f1a04c",
        "28ba955e3d61dd0c1b62df7419da34fe9b3f8a57ad19e649272f1410c2768d86",
        "6590f8e3de1fe1547d33ceab83ea418bc8e288980b1cca99fa7d3b9472a9e043",
        "DAVIS-test",
    ),
    "Set8": Contract(
        8, 503664640,
        "b14add4b185140108ab07e869b586600c7bcbc646e8bef3bce17f4872c6471be",
        "88e260bc021f75804d1c73e85cd6a0e27b558b7f56734e682bbdb7c63e5e2639",
        "d61b3fea8b03cf53c7376b5f917c4c92e061455ccb300b3c2b92a885efdfc384",
        "Set8",
    ),
    "Vid4": Contract(
        4, 136068781,
        "4a6c343cf7fb12bd90d721ea0d9b783c1e9ea4ed25270c90ef41eda8b25eab61",
        "3f068313e044f3cf19df455db84f85939529247f0527b390dd479fa3a8e01668",
        "3da502635ba445a1812b73b3971f270d724e61f08edc109f2591292a6e032d65",
        "Vid4/GT",
    ),
    "UDM10": Contract(
        10, 308974756,
        "1130d68253ff0754f46b5d80939e5e8e226df7ad3510a3c3a74faf9d400eb887",
        "efedf50f83ec170f8ae65127415d02c73ab8e2d3c33076f70ca9770127d6d321",
        "76655b63672de117ea89983b583e2c4f6f05c53a1c3edbc41fbda1b4ed24a6d4",
        "UDM10/GT",
    ),
    "REDS4": Contract(
        4, 1098971330,
        "8b77b5d77b7fca4237e1cdb2f157dabdf833cd6b3627e7b43034cf803b3b337c",
        "e69894d4c374e24550faea0419286a4d1d8c9224fa2fcca8db0e4444177c489a",
        "a56b464bc83eea07f92c3b223e1b9693fe64491b166703b16bf63c2114433f30",
        "REDS4/GT",
    ),
    "KoNViD-128": Contract(
        128, 265235200,
        "5e5a4be7e7235597273963c8545c6b33c2f5f44ccc92e8a5549612be6899b873",
        "75dd393f509386c28e59b954f69092bab0fb8170667180a6fe1423f47693dff6",
        "4dbe14bccb9e6f3d07cb5ffcbb94b6ef7b72982ce463a2cfc8025ce75a94e13c",
    ),
}

PILOT_VIDEOS = (
    "skate-park", "bike-packing", "loading", "walking",
    "motocross-bumps", "hockey", "bmx-trees", "motorbike",
    "scooter-board", "dog", "boxing-fisheye", "mallard-water",
    "paragliding-launch", "upside-down", "car-shadow", "dogs-scale",
)
TRAIN_ROWS = "42616ce01239e5c6145347550981e38eefb331a682b92e52815fc10626836400"
CATALOG = "5c8b662784ac73a6889ce9b9f909fff174bd980aca2d710e6982f5d279d4b58f"
