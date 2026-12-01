# Security Scan — Bandit

Static analysis run on the QUAD codebase (1519 lines scanned).

    bandit -r . -x ./venv,./.venv

**Result: 4 findings, all Low severity. No Medium or High.**

Note on confidence: Bandit reported High confidence on all four.
That means it is confident the *pattern* exists in the code, not
that the pattern is exploitable here. Judging exploitability is
the human's job.

| ID | CWE | Location | Verdict |
|----|-----|----------|---------|
| B404 | CWE-78 | `shared_core/audio.py:4` | Informational |
| B607 | CWE-78 | `shared_core/audio.py:199` | Real — hardening needed |
| B603 | CWE-78 | `shared_core/audio.py:199` | False positive |
| B311 | CWE-330 | `shared_core/brain.py:339` | False positive |

## B404 — `import subprocess`
Bandit flags the import itself, not any specific call. No action.

## B607 — partial executable path
`subprocess.run(["say", ...])` resolves `say` through `PATH`. If an
attacker can place an executable named `say` earlier in `PATH`, it
runs instead of the system binary. Low risk on a single-user
machine, but trivially avoidable.

**Planned fix:** use the absolute path `/usr/bin/say`.

## B603 — subprocess call with untrusted input
Bandit warns about possible command injection. Not applicable here:
arguments are passed as a **list** and `shell=True` is not used, so
no shell interprets the string. A `;` inside the text is read as a
literal character, not a command separator.

One remaining edge: text beginning with `-` could be parsed as a
flag by `say`. **Planned fix:** add a `--` separator before the
text argument.

## B311 — `random` not suitable for security
`random.uniform(0, 1)` is used as jitter in the exponential backoff
for API retries. Not a security-sensitive use; `secrets` would be
required for tokens or keys, not for a retry delay. No action.

## What Bandit did not find
API keys are loaded from the environment via `python-dotenv`, so no
hardcoded credentials exist in the source. Worth noting that
Bandit's hardcoded-secret checks match specific identifier patterns
(`password`, `secret`, `token`) and would not reliably catch a
variable named `API_KEY` — this was verified by manual inspection,
not by the tool.
