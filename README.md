# `elicito`: A Python package for expert prior elicitation

[![PyPI](https://img.shields.io/pypi/v/elicito.svg)](https://pypi.org/project/elicito/)
[![Conda](https://img.shields.io/conda/vn/conda-forge/elicito.svg)](https://anaconda.org/conda-forge/elicito)
[![Docs](https://readthedocs.org/projects/elicito/badge/?version=latest)](https://elicito.readthedocs.io/en/latest/)
[![CI](https://github.com/florence-bockting/elicito/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/florence-bockting/elicito/actions/workflows/ci.yaml)
[![Coverage](https://codecov.io/gh/florence-bockting/elicito/branch/main/graph/badge.svg)](https://codecov.io/gh/florence-bockting/elicito)
[![Licence](https://img.shields.io/pypi/l/elicito?label=license)](https://github.com/florence-bockting/elicito/blob/main/LICENCE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.15241852.svg)](https://doi.org/10.5281/zenodo.15241852)

`elicito` learns prior distributions for Bayesian models from expert knowledge.
The expert answers questions about quantities they know, such as the expected
outcome of a study. `elicito` then finds a prior that reproduces these answers.

[Documentation](https://elicito.readthedocs.io/en/latest/) |
[Tutorials](https://elicito.readthedocs.io/en/latest/tutorials/) |
[Case studies](https://elicito.readthedocs.io/en/latest/case-studies/) |
[Function reference](https://elicito.readthedocs.io/en/latest/reference/) |
[Changelog](https://elicito.readthedocs.io/en/latest/changelog/)

## Why `elicito`?

A Bayesian model needs a prior for each parameter.
Domain experts often have useful knowledge for these priors.
However, their knowledge is mostly about observable quantities, and not about
the parameters of a statistical model.
It is difficult to translate one into the other by hand.

`elicito` does this translation by simulation:

1. It draws parameters from the prior and simulates data from the model.
2. It computes the same quantities that the expert was asked about.
3. It adjusts the prior until the simulated quantities match the expert's answers.

![Workflow of elicito, from the generative model to the learned prior](https://raw.githubusercontent.com/florence-bockting/elicito/main/docs/graphics/conceptual-workflow.png)

The package is for researchers and statisticians who build Bayesian models and
want to base their priors on expert knowledge. It is also for methods
researchers who develop and compare elicitation methods.

## Features

- **Models**: write the generative model in JAX with NumPyro, or use a PyMC model.
- **Questions**: ask about parameters, about outcomes, or about any quantity that
  the model can compute, such as R². Ask for quantiles, correlations, or a
  custom summary.
- **Priors**: learn an independent parametric prior for each parameter, or a
  joint non-parametric prior with a normalizing flow.
- **Experts**: use the answers of one expert or of a panel of experts.
- **Diagnostics**: plot the loss, the learned prior, and its fit to the expert's answers.

## Installation

<!--- --8<-- [start:installation] -->
### For users

`elicito` needs Python 3.12 or 3.13.

**Install the development version for now.** This page and the latest documentation
describe the development version, which uses JAX. Releases up to 0.9.0 use
TensorFlow, and their interface is different.

```sh
pip install "elicito[full] @ git+https://github.com/florence-bockting/elicito"
```

This also installs the dependencies, mainly JAX, NumPyro, Equinox, Optax, `cma`
and xarray. The full list is in
[`pyproject.toml`](https://github.com/florence-bockting/elicito/blob/main/pyproject.toml).

To install the latest release instead, run:

```sh
pip install elicito
```

Some features need optional dependencies:

```sh
pip install "elicito[plots]"  # plots, with matplotlib and arviz-stats
pip install "elicito[pymc]"   # support for PyMC models
pip install "elicito[full]"   # all optional dependencies
```

On macOS and Linux, you can also install `elicito` with `conda`.
Install the optional dependencies separately in this case.
The version on conda-forge can be older than the version on PyPI.

```sh
conda install conda-forge::elicito
```

### For developers

We use [uv](https://docs.astral.sh/uv/getting-started/installation/) to manage
the dependencies, and a `Makefile` for the common tasks:

```sh
git clone https://github.com/florence-bockting/elicito.git
cd elicito
make virtual-environment  # create the environment
make test                 # run the test suite
make checks               # run the linters and the type checker
```

The [development guide](https://elicito.readthedocs.io/en/latest/development/) has more details.
<!--- --8<-- [end:installation] -->

## Example

We learn the priors of a linear regression with one predictor.
The expert states quantiles of the outcome at a low, a medium and a high value of
the predictor. The example needs the development version with the `plots` extra.

```python
import jax.numpy as jnp
import numpyro.distributions as dist

import elicito as el

X = jnp.array([0.84, 1.68, 2.51])


# 1. The generative model, for one draw of the parameters
def model(beta0, beta1, sigma, *, key):
    y = dist.Normal(beta0 + beta1 * X, sigma).sample(key)
    return dict(y_low=y[0], y_medium=y[1], y_high=y[2])


# 2. The prior families, with a name for each hyperparameter to learn
parameters = {
    "beta0": el.prior(dist.Normal, loc="mu0", scale="sigma0"),
    "beta1": el.prior(dist.Normal, loc="mu1", scale="sigma1"),
    "sigma": el.prior(dist.HalfNormal, scale="sigma2"),
}

# 3. The questions for the expert: quantiles of the outcome
probs = (0.05, 0.25, 0.50, 0.75, 0.95)
targets = [el.quantiles(name, probs=probs) for name in ("y_low", "y_medium", "y_high")]

# 4. The answers of the expert
expert_data = {
    "y_low": [-12.5, -0.6, 3.3, 7.1, 19.1],
    "y_medium": [-11.2, 1.5, 5.0, 8.8, 20.4],
    "y_high": [-9.3, 3.1, 6.8, 10.5, 23.3],
}

# 5. Learn the prior
eliobj = el.Elicit(model, targets, parameters, seeds=(1, 2), epochs=800, kappa=0.1)
fit = eliobj.fit(expert_data)

print(fit)  # the learned hyperparameters and the fit to the expert
fit.plot.elicits()  # expert data against the learned prior
```

The [first tutorial](https://elicito.readthedocs.io/en/latest/tutorials/getting-started-param/) explains each step
and shows how to check the result. From there, you can go on with:

- a [joint, non-parametric prior](https://elicito.readthedocs.io/en/latest/tutorials/getting-started-deep/)
- a [panel of experts](https://elicito.readthedocs.io/en/latest/tutorials/multiple-experts/)
- the [how-to guides](https://elicito.readthedocs.io/en/latest/how-to-guides/), for example on [PyMC models](https://elicito.readthedocs.io/en/latest/how-to-guides/use-pymc-model/)
- the [case studies](https://elicito.readthedocs.io/en/latest/case-studies/), with models from cognitive science and human growth

## Related software

Other packages also support prior elicitation, with a different focus:

- [PreliZ](https://preliz.readthedocs.io) (Python) is a toolbox to explore and
  elicit prior distributions, with interactive tools.
- [SHELF](https://cran.r-project.org/package=SHELF) (R) supports elicitation
  sessions that follow the Sheffield Elicitation Framework.
- [pbbo](https://github.com/hhau/pbbo) (R) matches a prior to a
  prior predictive distribution with Bayesian optimization.
- [makemyprior](https://cran.r-project.org/package=makemyprior) (R) constructs
  joint priors for the variance parameters of latent Gaussian models.

`elicito` puts the parts of an elicitation method into one modular workflow: the
model, the questions, the prior, the loss and the optimizer. You can change one
part and keep the others, which makes it easier to compare methods. Section 5 of the
[software paper](https://arxiv.org/abs/2506.16830) compares the packages in more detail.

## Contributing and support

`elicito` is in active development. Contributions of all kinds are welcome.

- **Ask a question or get help**: open an [issue](https://github.com/florence-bockting/elicito/issues).
- **Report a bug**: open an [issue](https://github.com/florence-bockting/elicito/issues/new/choose) with a small example
  that shows the problem, and the version of `elicito`.
- **Request a feature**: open an [issue](https://github.com/florence-bockting/elicito/issues/new/choose) that describes your use case.
- **Contribute code or documentation**: read the
  [development guide](https://elicito.readthedocs.io/en/latest/development/), then open a pull request.
  For larger changes, please open an issue first.

## Citation

If you use `elicito` in your work, please cite the software paper:

> Bockting F., & Bürkner P.-C. (2025). elicito: A Python package for expert prior
> elicitation. *arXiv*. <https://arxiv.org/abs/2506.16830>

```bibtex
@misc{bockting2025elicito,
  title         = {elicito: A Python Package for Expert Prior Elicitation},
  author        = {Bockting, Florence and B{\"u}rkner, Paul-Christian},
  year          = {2025},
  eprint        = {2506.16830},
  archivePrefix = {arXiv},
}
```

Please also cite the paper of the method that you use:

- Parametric priors: Bockting F., Radev S. T., & Bürkner P.-C. (2024). Simulation-based
  prior knowledge elicitation for parametric Bayesian models. *Scientific Reports, 14*(1),
  17330. <https://doi.org/10.1038/s41598-024-68090-7>
- Non-parametric joint priors: Bockting F., Radev S. T., & Bürkner P.-C. (2025).
  Expert-elicitation method for non-parametric joint priors using normalizing flows.
  *Statistics and Computing, 35*(5), 132. <https://doi.org/10.1007/s11222-025-10665-z>

To cite a specific version, use its DOI from
[Zenodo](https://doi.org/10.5281/zenodo.15241852), for example
[v0.6.0](https://doi.org/10.5281/zenodo.15671710),
[v0.5.1](https://doi.org/10.5281/zenodo.15452973),
[v0.3.1](https://zenodo.org/doi/10.5281/zenodo.15241853).

## Licence

`elicito` is available under the [Apache License 2.0](https://github.com/florence-bockting/elicito/blob/main/LICENCE).

The project was generated from the
[copier core python repository](https://gitlab.com/openscm/copier-core-python-repository) template.
