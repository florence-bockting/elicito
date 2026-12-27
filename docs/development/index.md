# Contribute to elicito

We welcome all contributions: bug reports, ideas, corrections of the docs, tutorials and
code. For a larger change, please open an
[issue](https://github.com/florence-bockting/elicito/issues) first, so that we can
discuss it.

The page [Package architecture](architecture.ipynb) shows how the modules work together.
The page [Release a version](release.md) is for maintainers.

## Set up the project

You need [git](https://git-scm.com/), `make` and
[uv](https://docs.astral.sh/uv/getting-started/installation/). Fork the repository
on GitHub. Then clone your fork, with your GitHub name in the address:

```sh
git clone https://github.com/<your-name>/elicito.git
cd elicito
make virtual-environment
```

The last command installs all dependencies. It also installs the pre-commit hooks, which
check the format of the code at each commit.

## Make a change

1. Create a branch from `main`.
2. Write the change, with a test. The tests are in `tests/`.
3. Run the tests of the part that you changed, for example:

    ```sh
    uv run pytest tests/unit/test_plots.py
    ```

4. Run the linters and the type checker:

    ```sh
    make checks
    ```

5. Open a pull request. Keep it small: one topic for each pull request.
6. Add a changelog entry (see below).

The command `make test` runs all tests. It is slow. The CI also runs all tests for each
pull request.

Some CI jobs, such as `docs` and `mypy`, do not run for a draft pull request.
After you mark it as ready, they start with your next push.

We write the code and the docs in British English.

## Add a changelog entry

Each pull request adds a small file to the folder `changelog/`. Its name is
`<number of the pull request>.<type>.md`, for example `123.fix.md`. So you can add it only
after you open the pull request.

| Type | Use it for |
| :-- | :-- |
| `breaking` | a change that can break the code of a user |
| `deprecation` | a feature that a later version removes |
| `feature` | a new feature |
| `improvement` | a better version of an existing feature |
| `fix` | a corrected bug |
| `docs` | a change of the docs |
| `trivial` | an internal change; the changelog does not show its text |

Write for the users of `elicito`, in the past tense. Then check that your entry appears in
the draft. An entry with an unknown type is left out without a warning:

```sh
make changelog-draft
```

## Change the docs

This command shows the docs in your browser, and updates them when you save a file:

```sh
make docs-serve
```

This command finds broken links, as in the CI:

```sh
make docs-strict
```

### Pages with code

A page with code has two files: a `.py` page and a notebook (`.ipynb`) with its results.
The build of the docs does not run any code. It shows the notebook from the repository.

1. Edit the `.py` page, not the notebook.
2. Run the page. This also updates the notebook:

    ```sh
    make docs-notebooks PAGES=docs/tutorials/getting-started-param.py
    ```

3. Commit both files.

Without `PAGES`, the command runs all pages. This is slow. It leaves out the case studies
that still use TensorFlow. The site does not show them.

The CI checks that each notebook matches its page, and that its cells ran once from top to
bottom. To run this check yourself, use `make docs-check-notebooks`.

[Read the Docs](https://about.readthedocs.com/) hosts the site. It builds the docs again
after each merge into `main`. The settings are in `.readthedocs.yaml`.
