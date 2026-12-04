"""MedirAI explainable skin-lesion service: one photograph in, a decision with a checked explanation out.

The app depends only on the versioned contract in schemas.py (CONTRACT_VERSION, served under /v1). Everything behind
it (classifier, segmentation, features, trees, phrase bank, language model) can change without an app release, and
every response says which versions produced it.
"""
SERVICE_VERSION = "1.0.0"
CONTRACT_VERSION = "1.0.0"   # semver: additive changes bump minor; a breaking change means /v2
