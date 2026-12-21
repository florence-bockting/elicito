# Speed up the training on the CPU

This guide shows one XLA setting that makes the training of a deep prior
faster on the CPU.

> **Warning:** The setting is experimental in XLA. A later version of JAX can
> rename or remove it, and XLA then stops with an error about an unknown flag.
> Remove the setting if that happens.

> **Note:** The setting changes the floating point results in the last digits.
> A run with the setting and a run without it are not identical.

On the CPU, XLA computes some matrix products with the YNNPACK library. In the
backward pass of the flow of a deep prior, one of these products is slow.
Switch the YNNPACK fusions off before JAX starts, in the shell:

```bash
export XLA_FLAGS="$XLA_FLAGS --xla_cpu_experimental_ynn_fusion_type="
```

Or at the top of the script, before the first import of `jax` or `elicito`:

```python
import os

flag = "--xla_cpu_experimental_ynn_fusion_type="
os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {flag}".strip()

import elicito as el
```

If `XLA_FLAGS` already holds other flags, add this flag to them. Do not
replace them.

## What it gains

Measured with JAX 0.12.1 on an Intel Core Ultra 5 235H, with the models of the
getting-started tutorials:

| Training | Default | YNNPACK fusions off |
| :-- | --: | --: |
| Deep prior, Adam, time per epoch | 336 ms | 248 ms |
| Parametric prior, CMA-ES, time per generation | 39 ms | 39 ms |

The gain depends on the CPU, the JAX version and the size of the flow. Measure
your own model with and without the setting before you keep it. elicito does
not set the flag itself, because `XLA_FLAGS` applies to the whole Python
process.
