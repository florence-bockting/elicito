# Release a version

This page is for maintainers. A release goes to PyPI first, and then to conda-forge.

> **Warning:** You cannot replace a version on PyPI. If a release has an error, you need a
> new version number.

## Choose the version number

The version follows [Semantic Versioning](https://semver.org/): `major.minor.patch`.
Before version 1.0, a minor version can contain breaking changes.

| The release contains | Rule for the workflow | Example |
| :-- | :-- | :-- |
| only corrections | `no-pre-release` | 0.9.1a1 becomes 0.9.1 |
| new features or breaking changes | `minor` | 0.9.1a1 becomes 0.10.0 |

`main` always has a pre-release number, such as `0.9.1a1`. This is why there is no rule
`patch`.

## Before the release

1. Check that the CI of `main` passes.
2. Read the changelog as one text, and correct the entries in `changelog/`:

    ```sh
    make changelog-draft
    ```

3. Build the package, and install it in a new environment outside the repository:

    ```sh
    rm -rf /tmp/elicito-dist
    uv build -o /tmp/elicito-dist
    uv venv -p 3.13 /tmp/elicito-test
    uv pip install -p /tmp/elicito-test /tmp/elicito-dist/*.whl
    /tmp/elicito-test/bin/python scripts/test-install.py
    ```

    Do the same for the other Python versions that `pyproject.toml` allows.

4. Install the extra `plots` in this environment. Then run the example of the README.

    ```sh
    uv pip install -p /tmp/elicito-test "$(ls /tmp/elicito-dist/*.whl)[plots]"
    ```

## Release on PyPI

1. Start the workflow
   [Bump version](https://github.com/florence-bockting/elicito/actions/workflows/bump.yaml)
   from `main`, with the rule from the table above. The workflow:

    - sets the version, and moves the entries from `changelog/` to the changelog page,
    - pushes a commit and a tag, such as `v0.10.0`,
    - sets the next pre-release number on `main`.

2. The tag starts a second workflow, which creates a draft in the
   [releases](https://github.com/florence-bockting/elicito/releases). Open the draft.
   Replace the placeholder "Announcement 1".
3. Publish the draft. This uploads the package to PyPI.
4. Install the version from PyPI in a new environment, and import it.

## Release on conda-forge

A bot opens a pull request in the
[feedstock](https://github.com/conda-forge/elicito-feedstock/pulls) for each new version on
PyPI. This can take some hours.

> **Warning:** The bot changes only the version and the checksum. It does not change the
> dependencies. If they changed, the build fails, or users get a package that does not
> work.

1. Open the pull request of the bot. You can push to its branch.
2. Compare the section `requirements: run` in `recipe/meta.yaml` with `dependencies` in
   `pyproject.toml`. Add the new dependencies, remove the old ones, and update the limits.
3. Compare the limits of Python with `requires-python` in `pyproject.toml`.
4. Wait until all builds pass. Then merge.
5. Close older pull requests of the bot for versions that you skip. The bot stops if more
   than three of its pull requests are open.
6. Start the workflow
   [Test installation conda](https://github.com/florence-bockting/elicito/actions/workflows/install-conda.yaml).

## How the build works

We build with [pdm](https://pdm-project.org/en/latest/), and use `uv` for everything else.
With [pdm-build-locked](https://pdm-build-locked.readthedocs.io/en/stable/), a release also
has the extra `elicito[locked]`, which installs the exact versions from the time of the
release. For this, the release workflows create the file `pdm.lock` before the build.
