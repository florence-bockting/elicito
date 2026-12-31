---
hide:
  - toc
---

# How-to guides

The how-to guides are **problem-oriented**. Each guide solves one task.
If you are new to `elicito`, start with the [tutorials](../tutorials/index.md).

## Model and priors

<div class="grid cards link-cards" markdown>

-   **[Specify the generative model](define-generative-model.ipynb)**

    Write the model for one draw of the parameters, test it, and give it data.

-   **[Use a discrete likelihood](use-discrete-rv.ipynb)**

    Learn a prior for a model of counts, such as a Binomial.

-   **[Use a PyMC model](use-pymc-model.ipynb)** (experimental)

    Learn the priors of a PyMC model, and write them back into it.

-   **[Share a hyperparameter](share-a-hyperparameter.ipynb)**

    Let two priors use the same hyperparameter.

</div>

The [supported PyMC functions][supported-pymc-functions] are in the
[function reference](../reference/index.md).

## Questions to the expert

<div class="grid cards link-cards" markdown>

-   **[Use a custom elicitation technique](use-custom-query.ipynb)**

    Ask for something other than quantiles, such as a probability.

</div>

## Training

<div class="grid cards link-cards" markdown>

-   **[Choose an initialization method](choose-initialization.md)**

    Choose where a gradient optimizer, such as Adam, starts.

-   **[Speed up the training on the CPU](speed-up-training-on-the-cpu.md)**

    Set one XLA flag that can shorten the training of a deep prior.

</div>

## Results

<div class="grid cards link-cards" markdown>

-   **[Save and load the eliobj](save-and-load-eliobj.ipynb)**

    Keep a fit in a file, and use it in another session.

</div>
