## Summary
Describe what this PR changes and why.

## Related Issue
Closes #

## Type of Change
- [ ] Bug fix
- [ ] New feature
- [ ] Refactor / cleanup
- [ ] Tests
- [ ] Documentation / tooling

## Safety Checklist
- [ ] No blocking I/O (disk, network, subprocess) added to the 60 Hz main control loop (`engine/flight_engine.py`).
- [ ] Existing failsafes, touch-release paths, watchdog timeouts, CSRF checks, and upload limits remain intact.
- [ ] If flight control or touch injection changed: propeller-off verification plan or regression test is included.
- [ ] No secrets or runtime artifacts committed (`.neo_access_url`, `models/`, `logs/`, `ai-log/`).

## Verification
Run locally before requesting review:
- [ ] `bash -n setup_pi.sh`
- [ ] `node --check web/app.js web/selftest.js web/modules/*.js web/modules/panels/*.js web/modules/util/*.js`
- [ ] `PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v`
- [ ] `PYTHONDONTWRITEBYTECODE=1 python -m pytest -q`
