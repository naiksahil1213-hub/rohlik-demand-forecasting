# AI usage declaration

Following the course guideline (IBS6 Industrial Analytics, Appendix A, APA 7 style).

**Tool:** Anthropic. (2026). *Claude* (Claude Opus 5.5) [Large language model]. https://claude.ai

**How it was used**
- **Code:** the Python modules in `src/`, the tests in `tests/` and the notebooks were written with Claude as a coding assistant.
- **Documentation:** first drafts of the README and the files in `docs/` were written with Claude.

**What I did myself**
- Defined the business question, scope, metrics, split and hypotheses, and approved every step before it was built.
- Chose between alternatives at each decision point (e.g. the test period, the models to compare, the selection rule).
- Reviewed and ran all code, checked results by hand (e.g. one lag value and one forecast traced back to the raw data),
  and can explain every step.

**Verification**
- Every number in the README, notebooks and presentation is produced by code in this repository (`results/`).
- Automated tests check the metric (WMAE) and the stock simulation against hand-calculated examples.

**In-text citation:** (Anthropic, 2026)
