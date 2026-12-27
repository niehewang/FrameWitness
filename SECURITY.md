# Safe use

Process only inputs obtained from the listed providers. Keep native decoders up to date and isolate decoding from valuable files. Use a fresh environment without credentials. Run the synthetic tests before using a GPU.

The external model loader verifies the bytes of the upstream model definition before executing it and reads weights with tensor-only deserialization. Review that source at the pinned revision. A checksum verifies consistency with the listed copy, not that the code is free from defects.

Do not send personal footage, secret material, trained weights or access details in a defect report. Send a minimal synthetic test, dependency versions and a description of the expected behavior through the distribution channel. Do not rely on the scores as a legal determination or an authorization decision.
