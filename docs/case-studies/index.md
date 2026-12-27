---
hide:
  - toc
---

# Case studies

Each case study elicits a prior for a model from research, from the first question to
the learned prior. It also teaches one lesson that you can use for your own model.
If you are new to `elicito`, start with the [tutorials](../tutorials/index.md).

<div class="grid cards link-cards" markdown>

-   **[Risk taking in a balloon game (BART)](bart-risk-taking.ipynb)**

    How much risk does a player take?

    *Lesson: test a question before you ask it. Many priors can give the same answer.*

-   **[How boys grow](human-growth.ipynb)**

    How tall is a boy at each age?

    *Lesson: ask about heights, not about parameters. Then show the expert the whole
    curve.*

-   **[Memory retention](memory-retention.ipynb)**

    How fast do people forget?

    *Lesson: the learned prior does not always match the expert. Find the reason, and let
    the expert decide.*

</div>

## Source and licence

The balloon game and memory retention use models of the book *Bayesian Cognitive
Modeling* (Lee & Wagenmakers, 2013). The PyMC3 models and the data come from the
[pymc-resources](https://github.com/pymc-devs/pymc-resources/tree/main/BCM/CaseStudies)
repository (commit `c24940c`). That repository uses the MIT licence,
Copyright (c) 2017 Repository Contributors. The folder `data/` keeps the
[licence text](data/LICENSE).

Lee, M. D., & Wagenmakers, E.-J. (2013). *Bayesian Cognitive Modeling: A
Practical Course*. Cambridge University Press.
