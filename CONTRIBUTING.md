# Development guide

The package supports two development workflows. The graph and fusion demo runs with NumPy and pandas. PyTorch and the sensor classifiers are optional, so a minimal installation skips their tests.

## Set up a working copy

Clone [the repository](https://github.com/zITnEt/cuhkx-multimodal-qa) and open the repository root. CI uses Python 3.11 and 3.12.

**Linux or macOS**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For the graph and documentation tests, install `python -m pip install -e ".[dev]"`. For the complete suite, use the following commands.

```bash
python -m pip install -e ".[model,imu,dev]"
cuhkx-demo
python examples/train_step.py
python -m pytest -q -rs
ruff check src tests examples
ruff format --check src tests examples
```

For the exact Linux CPU PyTorch installation used in CI, see [the workflow](.github/workflows/tests.yml). Use `python -m cuhkx.demo` if your shell cannot find the installed command.

## Where to make changes

| Area | Start here | Check |
| --- | --- | --- |
| Query retrieval and set loss | [Hierarchical head](src/cuhkx/hierarchical_head.py) | [Both probability routes receive gradients](tests/test_neural.py) |
| Relations across questions | [Joint graph](src/cuhkx/joint_consistency_clip_graph.py) | [Masks, recording boundaries and enumeration limits](tests/test_joint_consistency_clip_graph.py) |
| Option order and duplicates | [Canonical adapter](src/cuhkx/canonical_relational_clip_graph.py) | [Reordered copies preserve predictions](tests/test_canonical_relational_clip_graph.py) |
| Emotion and motion | [Sensor features](src/cuhkx/imu.py) | [Frequency bands and semantic labels](tests/test_imu.py) |
| Documentation | [Usage guide](docs/usage.md) | [Runnable snippets and local links](tests/test_docs.py) |

## Before opening a pull request

1. Add a small synthetic example that would fail without the change. For graph changes, consider shuffling questions or answer options. For a scoring change, verify that unavailable candidates remain masked.
2. Run the relevant tests and report any skipped optional dependencies. Include the command and observed result in the pull request.
3. Keep recordings, test answers, credentials, model checkpoints and feature archives out of commits. The source license covers original code only.
4. Label new measurements with the dataset split, denominator and baseline. Keep development accuracy separate from private leaderboard results. See [evaluation and provenance](docs/results.md).
