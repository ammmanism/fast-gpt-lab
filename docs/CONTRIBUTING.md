# Contributing to fast-gpt-lab

We welcome contributions that improve **speed, accuracy, or pedagogical clarity**.
This is a high-standards codebase — please read the full guide before opening a PR.

---

## Development Setup

```bash
git clone https://github.com/your-username/fast-gpt-lab
cd fast-gpt-lab
# Install uv if not present: https://github.com/astral-sh/uv
uv sync
pre-commit install
```

## Branch Strategy

```
main        ← PRs land here (CI runs ruff + the eval/ suite on every PR)
develop     ← integration branch (exists; the enforced gate is on main)
feat/*      ← new features (e.g. feat/rope-embeddings)
fix/*       ← bug fixes
bench/*     ← benchmark improvements
docs/*      ← documentation only
```

## Code Standards

### Mandatory
- **Type hints** on every public function
- **Docstring** explaining *what* and *why* (not just *what*)
- **Inline math comments** for any numerical operation
- Tests in `eval/` for new evaluation functions
- `torch.allclose` validation for new Triton kernels

### Commit Message Format (Conventional Commits)
```
type(scope): short description

Longer explanation if needed.
References: paper/issue
```
Types: `feat`, `fix`, `perf`, `docs`, `bench`, `refactor`, `chore`, `test`

### Examples
```
feat(kernels): add Triton RoPE kernel with fused sin/cos
perf(attention): reduce SDPA overhead by fusing QKV projection
docs(theory): add BPE algorithm complexity proof
bench: compare RoPE vs ALiBi on 8k context
```

## Performance Bar

Every performance-critical PR must include:
1. `make bench` output before and after
2. MFU% delta (report before/after — there is no automated regression gate)
3. Memory usage table
4. Any performance number added to docs must be backed by a committed
   CSV/JSON under `benchmarks/results/` — a number without a committed
   artifact is deleted on review.

## Running Tests

```bash
make test          # full test suite (pytest eval/)
make check         # lint (ruff — the CI gate)
make typecheck     # mypy — informational, currently failing; not CI-enforced
make bench         # throughput benchmark table
make profile       # parity + one-step timing → benchmarks/data/minimal_repro.csv
```

## Submitting a PR

1. Branch from `develop` or latest `main`
2. Fill out the PR template completely
3. Ensure all CI checks pass
4. Request review from a maintainer

---

Thank you for making fast-gpt-lab faster. ⚡
