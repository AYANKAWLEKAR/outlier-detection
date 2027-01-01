# fake60-identity: frozen input of the engine output-identity check

This folder holds a byte-for-byte copy of `tests/tier2/data/fake60` as it was before Task 5.0b
(git tree `a5407d86a95fbcfdcf7b05fd13e055b0078a8d84`; dataset id
`62c9d41abaa0410513c8952d5e339c5c18c18dd26afa2cb4b4fddeb12a2262b5`).

It is the input of the `fake60` case in `scripts/make_identity_fixture.py`. The case is checked by
`tests/core/test_output_identity.py` against `tests/core/data/identity-fake60.json`. That fixture
was written once, before any engine edit, and is never regenerated. Its input is therefore frozen
too.

This is **not** the current fake60. The current dataset lives in `tests/tier2/data/fake60` and may
be regenerated (`AFW_REGEN_FAKE60=1`). Never regenerate or edit the files here.
