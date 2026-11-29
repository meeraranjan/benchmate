# BenchMate: notes for coding agents

Read ../AGENTS.md first: it is the team's source of truth (work streams, file ownership,
shared contracts in app/contracts.py, timeline). Then README.md for the robot skills. Rules:

- All arm motion and camera access goes through the RUA station: `skills/arm.py` (and the
  RUA SDK it wraps). Never open serial ports or drive servos directly.
- New behaviour builds on `skills/api.py`; expose it to a model through `skills/tools.py`
  and keep `stubs/mock_robot.py` in step (same methods, same `SkillResult`s).
- Inputs and outputs are defined in `skills/results.py`. New target forms go in
  `target_pixel`; new failure kinds need a code, advice and a `classify` rule.
- Fast checks: `uv run pytest tests/test_*.py`. Sim checks need `sim/up.sh` first and score
  against `/tmp/bm-sim/objects.json`; skills must never read that file.
- RUA docs and examples are in `../rua/docs` and `../rua/examples`.
