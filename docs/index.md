# `elicito`: A Python package for expert prior elicitation

`elicito` learns prior distributions for Bayesian models from expert knowledge.
The expert answers questions about quantities they know, such as the expected
outcome of a study. `elicito` then finds a prior that reproduces these answers.

[Install `elicito`](installation.md), then start with the
[first tutorial](tutorials/getting-started-param.ipynb).

## How it works

A Bayesian model needs a prior for each parameter. Experts often know much about
the outcome, but little about the parameters of a statistical model. `elicito`
connects the two by simulation:

1. **Model:** you write the generative model. Then you choose a family for each prior, or
   a normalizing flow for a joint prior.
2. **Questions:** you choose what to ask the expert, for example quantiles of the outcome.
3. **Simulation:** `elicito` draws parameters from the prior, simulates the outcome,
   and computes the same quantities.
4. **Comparison:** a loss function measures the difference between the simulated
   quantities and the answers of the expert.
5. **Optimization:** `elicito` adjusts the prior until the difference is small. It changes
   the hyperparameters of the prior families, or the weights of the flow.

![Workflow of elicito, from the generative model to the learned prior](graphics/conceptual-workflow.png)

## The main parts

You describe the elicitation with the class `Elicit`. `Elicit.fit()` takes the
answers of the expert and learns the prior.

| argument of `Elicit` | what it sets |
| :-- | :-- |
| `model` | the generative model: a function that takes one draw of the parameters and a random `key`, or a PyMC model |
| `targets` | the questions to the expert, for example `el.quantiles`, with their loss and weight |
| `parameters` | the parameters and their prior families; optional for a PyMC model |
| `network` | a normalizing flow, to learn a joint prior without a prior family |
| `optimizer` | CMA-ES by default for a parametric prior, Adam for a joint prior |
| `initializer` | the start values for a gradient optimizer |
| `seeds`, `epochs`, `B`, `num_samples` | the replications, the length of the training, and the sample sizes |
| `pool` | how to combine the answers of a panel of experts |

The entry of [`Elicit`][elicito.elicit.Elicit] explains all arguments. The
[function reference](reference/index.md) lists all functions by task.

## Where to go next

<div class="grid cards link-cards" markdown>

-   **[Tutorials](tutorials/index.md)**

    Learn the basics with one complete elicitation at a time.

-   **[How-to guides](how-to-guides/index.md)**

    Solve one task, for example use a PyMC model or save a fit.

-   **[Case studies](case-studies/index.md)**

    See elicitations for models from research.

-   **[Further background](further-background/index.md)**

    Understand the methods and the design of the package.

</div>

If you find an error or have a question, open an
[issue](https://github.com/florence-bockting/elicito/issues). We are happy to hear
from you.

## References

- **Software:** Bockting F., & Bürkner P.-C. (2025). elicito: A Python package for
  expert prior elicitation. *arXiv*. <https://arxiv.org/abs/2506.16830>
- **Parametric priors:** Bockting F., Radev S. T., & Bürkner P.-C. (2024).
  Simulation-based prior knowledge elicitation for parametric Bayesian models.
  *Scientific Reports, 14*(1), 17330. <https://doi.org/10.1038/s41598-024-68090-7>
- **Joint priors:** Bockting F., Radev S. T., & Bürkner P.-C. (2025).
  Expert-elicitation method for non-parametric joint priors using normalizing flows.
  *Statistics and Computing, 35*(5), 132. <https://doi.org/10.1007/s11222-025-10665-z>
