# Contributing to SaVer-Toolbox

SaVer-Toolbox is the research code behind two papers: the SAVER reach-set toolbox (HSCC 2025) and SAVER-Tubes. Its numbers appear in those papers, so correctness and reproducibility come before features. Contributions are welcome. Following this guide will help yours get merged.

## Setting up

Clone the repository, create a virtual environment and install the package in editable mode:

```bash
git clone https://github.com/vigsiv/SaVer-Toolbox.git
cd SaVer-Toolbox
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -e .
pip install pytest pyflakes
pytest tests
```

You need Python 3.10 or newer. `pip install -e .` also installs PyTorch, torchvision, CVXPY, h5py and ONNX, which together take several GB. `import saverToolbox` loads PyTorch and CVXPY, so every example needs those two. torchvision is used by the MNIST example, h5py by the TaxiNet examples and ONNX by the docking example. The figure scripts render text with LaTeX, so you need a TeX installation to reproduce the paper's figures.

### Working from a fork

If you do not have write access, fork the repository on GitHub. In the first step above, clone your fork instead of the original. The remaining steps are the same. Then add the original as `upstream`:

```bash
git remote add upstream https://github.com/vigsiv/SaVer-Toolbox.git
git fetch upstream
git merge upstream/main   # keep your main up to date
```

## Pull requests

Every change goes in through a pull request against `main`, and a maintainer must approve it before it is merged.

- **Say why.** Start the description with a sentence or two on what the change does and why it improves the toolbox. Then say how you tested it, and whether any number the paper scripts print changes.
- **Keep it small.** A large diff is hard to review and will likely be sent back. Split it into pieces that are each clearly correct on their own. A common pattern is a refactor PR first, so that the feature becomes a short change on top of it.
- **Write meaningful commits.** Keep each commit to one change, and write a message that explains it without needing the diff.
- **Name the branch by its purpose**, with a prefix such as `feature/`, `fix/`, `refactor/`, `docs/` or `chore/`: for example `fix/dkw-root-finding` or `feature/polytope-volume`. Nothing checks this, but it keeps the branch list readable.

## What we want

- **Bug fixes with a regression test.** The test should fail before the fix and pass after it. A test that records a known bug with `@pytest.mark.xfail(strict=True, reason=...)` is also useful, even without the fix. With `strict=True`, the suite flags it once the bug is fixed.
- **New sublevel-set functions** in `saverToolbox/levelSetFunction.py`. They should follow the existing classes: `eval(point, zero_radius)` takes points of shape `(n, N)` and returns `(N,)`, and `bbox(theta)` returns a box containing `{g <= theta}`. Include a closed-form `volume(theta)` where one exists. Otherwise `tubeUtils.mc_volume` estimates the volume from `bbox`. Add tests.
- **New examples.** Each lives in its own folder under `examples/`. Name the folder and its main script after the system, for example `examples/quadrotor/quadrotor.py`. A second script in the same folder is fine when it reuses that system. The example carries its own simulator, writes its outputs next to the script, and sets every seed. If it uses a third-party controller, model or published result, record where it came from in [examples/SOURCES.md](examples/SOURCES.md).
- **Tests** that are not brittle, especially ones that check sample counts and levels against the equations they implement.
- **Refactors that are clear wins**, such as two functions merged into one that is easier to read. Moving code around is not enough. A refactor must leave every number the seeded scripts print unchanged. Say in the PR which scripts you reran.
- **Documentation fixes** where the README or a docstring disagrees with what the code does, such as a wrong shape or an outdated call. Point to the code that shows the mismatch.
- **Removing dead code** from `saverToolbox/`. Less to read means less to misunderstand.

## What will be closed

- **Cosmetic-only changes**, such as whitespace, reformatting, or renames without a reason. They make history harder to read and can introduce bugs.
- **Code golf.** The goal is code that is easy to read and check, not fewer lines.
- **Unmeasured speedups.** A speedup claim needs a timing before and after, on a stated machine. Even a measured speedup has to justify any cost in readability.
- **Changes to the certification math without a source.** A change to a sample bound, a level-selection rule or an accuracy statement must give its source: the equation or theorem it implements (the existing docstrings name them), a published reference, or a short proof in the PR.
- **Changes to the paper scripts that are not fixes.** The scripts in the [Reproducing paper results](README.md#reproducing-paper-results) tables produce published or submitted numbers. Change them only to fix a bug, and please explain any number that changes.
- **Examples that break the folder convention.** Recorded datasets, such as `examples/taxiNet/taxiNetTraj.h5`, are fine.
- **Submissions the author cannot explain** (see below).

## Use of LLM-based tools

This package benefitted from LLM-based tools such as Claude Code.
Therefore, you may use LLM-based coding tools, but you are responsible for every line you submit. We therefore request that you:

1. **Understand your code.** If a reviewer asks about your modifications, please be ready to explain them.
2. **Disclose what you used it for**, preferably in the pull request description.
3. **Review and refactor** generated code so that it matches the style and conventions of the surrounding code.
4. **Test thoroughly.** Generated code can look right and still be subtly wrong.

Pull requests that read as unreviewed generated code will be closed and, when possible, with feedback.

## Conventions

The [Conventions](README.md#conventions) section of the README covers array shapes and the meaning of `T` and `theta`. Contributions must also follow these rules:

- Trajectories have shape `(n, N, T)`, and `T` counts the time steps including `k = 0`.
- `theta` is a level offset: the certified set at step `k` is `{g_k(x) <= theta[k]}`.
- Certify only through `usingScenario` and `usingDKW` in `saverToolbox/verify.py`.
- Draw the initialization batches, certification samples and test trajectories from separate random streams, so they never overlap.
- Never reduce the sample count below what a certifier requires without saying so. `modifySet()` refuses too few samples unless `degraded=True`, and the result must be reported as degraded.
- Report coverage and similar statistics on test trajectories drawn after the levels are fixed, and volumes at the certified levels. Where no test trajectories exist, label the numbers in-sample.

## Code style

No formatter is enforced. Match the code around your change in naming, comment density and idiom, and do not reformat lines you did not otherwise change. Your change should add no [pyflakes](https://pypi.org/project/pyflakes/) warnings. The package and the tests are currently clean:

```bash
python -m pyflakes saverToolbox tests
```

Docstrings are for the people using the code. Say what a function does, what shapes it takes and returns, and which equation it implements, where there is one.

## Testing

Run the unit tests before opening a pull request:

```bash
pytest tests
```

If you change anything in `saverToolbox/` that the examples use, also rerun the affected scripts from the repository root:

```bash
MPLBACKEND=Agg python examples/<folder>/<script>.py
```

The first table under [Reproducing paper results](README.md#reproducing-paper-results) lists the scripts of the SAVER-Tubes paper, what each one writes and how long it takes. The sample counts each script prints must not change, and any other number that moves must be explained in the pull request.

## Reporting bugs

Open an issue at [github.com/vigsiv/SaVer-Toolbox/issues](https://github.com/vigsiv/SaVer-Toolbox/issues). Include a minimal script that shows the problem, the seed, your Python and NumPy versions, and the commit you ran (`git rev-parse --short HEAD`). The package version is not updated between releases, so it does not identify the code.

## License

By contributing, you agree that your contributions are licensed under the [MIT License](LICENSE) that covers the project.
