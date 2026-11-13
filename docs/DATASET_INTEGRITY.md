# Dataset integrity verification

From the project root, run:

```powershell
python -B -m src.real_data.quality_gate
python -B -O -m src.real_data.quality_gate
python -B -m pytest tests/test_integrity.py tests/test_real_data.py -q -p no:cacheprovider
```

The gate prints its result to stdout and does not persist it. `-B` prevents
interpreter bytecode caches. It does not acquire data, train models, run a live
server or run UI tests. Existing server-smoke JSON is checked as historical
evidence only. UI tests remain in `tests/test_integration.py`.

The original experiment manifest, dataset and model files remain unchanged.
`reports/results/real/dataset_integrity_contract.json` is a separate provenance
addendum. It pins the original manifest bytes, current LF artifact hash,
historical CRLF hash, serialization properties, dimensions, stored schema,
and ordered-cell digest. The historical 26-column manifest schema includes
six features derived during training; the stored CSV has 20 columns.

Only the two enumerated exact byte representations are accepted by the generic
verifier. The project gate additionally requires the current artifact to remain
LF. It reconstructs the historical CRLF representation in memory and checks
both its exact hash and ordered-cell digest. Nothing is normalized on disk.
Changing values, row count, row order, quoting, encoding, BOM or undeclared
serialization bytes fails verification. Checks raise `IntegrityError` and
remain active under Python optimization.

The ordered-cell digest uses compact JSON arrays for each parsed CSV record,
including the header, UTF-8 encoding, ensure_ascii=False and an LF separator.
No numerical, whitespace, missing-value or row-order normalization is applied.
It expresses equality of parsed cell strings, not approximate numeric equality.

Acquisition code now explicitly writes UTF-8 without BOM, comma delimiters,
LF line endings and final newlines. Future acquisition/training manifests
record observed stored-byte serialization metadata. These commands were not
executed to migrate the current experiment.

The integrity contract is trusted project metadata, not a signed attestation.
Review contract changes with the same care as source and experiment changes.
The original saved quality-gate report remains historical and is not replaced
by a verification run. Successful integrity checks do not establish new model
performance or deployment readiness.
