# Synthetic extraction fixture

`synthetic_mgb2.txt` was authored for software inspection. It is not a publication, an experimental measurement, or part of the manuscript gold set.

The expected software behavior is material `MgB<sub>2</sub>`, `tc_K=39.0`, experimental article type, and a supporting sentence containing 39 K. The unrelated 750 K Debye statement must not replace superconducting Tc. Auxiliary fields can remain absent when the fixture does not meet their extraction patterns.

`tests/test_pipeline.py` also creates a small synthetic PDF in a temporary directory and verifies that the same extraction pipeline can read it. No third-party PDF is bundled.
