# Artefact verification

Each saved trainer model has a canonical `artefact.json` (for `model.pkl`),
or a filename-specific `<model>.artefact.json` for other names. The SHA-256
of the canonical JSON without `artefact_sha256` is the manifest's identifier.

Run `autoxgb verify-artefact DIR` or supply a model file directly. Add
`--json` for a structured result. Verification is read-only, never loads
the pickle, and exits non-zero on a mismatch. Keep the expected artefact
hash externally: this is integrity evidence, not a cryptographic signature.

For native-format models, the JSON preprocessing companion is also hashed.

The data hash is the fingerprint of final training rows captured at fit time,
not a hash of the input CSV. The verifier checks it against the saved
provenance and workspace metadata; it does not claim to reconstruct those
rows or to verify an external dataset. Reports not yet created are null.
Workspace saves pin an inventory snapshot; generating a model card pins its
JSON bytes, not a duplicate of its fields. For governed experiments the
manifest pins the actual experiment reports when available and the ledger
head. A subsequent ledger append changes the head: regenerate the report
to pin the new evidence. Keep the original model and experiment directory
layout for verification of governed reports.

Schema: [artefact.schema.json](schemas/artefact.schema.json).
