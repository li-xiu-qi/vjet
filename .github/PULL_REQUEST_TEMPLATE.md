## Summary
- What changed and why:

## Verification
- [ ] `python -B -m unittest discover -s tests` passes
- [ ] `python -B scripts/audit_release.py .` passes
- [ ] If touching docs/site config: `npm run docs:build` passes
- [ ] If touching inference math/kernels: verified `min_cos_vs_hf` on real weights
- [ ] If claiming a speedup: before/after numbers on identical hardware, corpus, dtype, and `max_length` included below

## Benchmark / parity notes (if applicable)
- Hardware & dtype:
- Before vs after:
