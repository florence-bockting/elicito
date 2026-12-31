---
hide:
  - toc
---

# Tutorials

The tutorials are **learning-oriented**. Each tutorial takes you through
one complete elicitation, from the generative model to the learned prior.
Start with the first one: the other two build on it.

<div class="grid cards picture-cards" markdown>

-   ![Expert data against the statistics of the learned prior](../graphics/getting-started-param-goal.png){ .first-panels }

    **[Parametric priors](getting-started-param.ipynb)**

    Learn one prior for each parameter of a linear regression from the data
    of one expert.

    *Start here. The fit takes less than a minute.*

-   ![Learned joint prior of three model parameters](../graphics/getting-started-deep-goal.png)

    **[A joint prior](getting-started-deep.ipynb)**

    Learn a joint prior with a normalizing flow, without a prior family. The
    parameters can be correlated.

    *The fit takes about four minutes.*

-   ![Prior of each expert and the population prior](../graphics/getting-started-panel-goal.png){ .whole }

    **[A panel of experts](multiple-experts.ipynb)** (experimental)

    Learn a prior for each of five experts who do not agree, and one
    population prior for the panel.

    *The fit takes about five minutes.*

</div>
