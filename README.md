# Smooth Abstract Interpretation

**Provably satisfy a program's boolean output conditions by smoothing its discontinuous semantics into a continuous optimization problem.**

```mermaid
flowchart TD
    A["Discontinuous program: branches + assertions<br/>over unknown parameters"]
    B["Build AST<br/>expression.py arithmetic, program.py statements<br/>partial Lark surface syntax in parser.py"]
    C["Interval abstract domain (abdomain.py)<br/>AbsInterval L, H, alpha<br/>meet / join / smooth_join"]
    D["Smoothed abstract interpretation (program.py)<br/>assertion-violating volume becomes differentiable loss"]
    E["Continuous optimizer (optimizer.py)<br/>anneal beta from 10 to 0.05<br/>SGD or Nelder-Mead over parameters"]
    F["Inferred parameter interval that<br/>provably satisfies every condition"]
    A --> B --> C --> D --> E --> F
    E -->|"re-propagate each step, restart until satisfied"| C
```

Given a program whose branches and assertions make its input-to-output behavior discontinuous, this tool searches for unknown parameters that make every boolean condition hold. It runs the program over an interval abstract domain, replaces the hard branch join with a temperature-controlled `smooth_join` so the whole computation becomes differentiable, then minimizes the volume of assertion-violating states — annealing the smoothing away — until it recovers concrete parameters that provably satisfy the conditions. Adapted from Chaudhuri, Clochard, and Solar-Lezama, *Bridging boolean and quantitative synthesis using smoothed proof search* (2014).

## Features

- **Small imperative AST.** Arithmetic expressions with operator overloading (`expression.py`: variables, constants, `+ - * /`, negation) and statements (`program.py`: assignment, if-then-else, assert, return, sequencing), with linear branch conditions of the form `b·x + c ≥ 0` (`IntervalBool`). A partial Lark grammar (`parser.py`) sketches a C-like surface syntax; the shipped examples are built directly from the AST.
- **Interval abstract domain.** `AbsInterval` (`abdomain.py`) tracks a per-dimension lower and upper bound plus an `alpha` weight, with a sound `meet` (intersect a half-space), `join` (interval hull), interval arithmetic, and volume.
- **The `smooth_join` operator.** The smoothing primitive from Chaudhuri–Clochard–Solar-Lezama (2014): it blends branch results by their `alpha` weights under a temperature `beta`, so control-flow joins vary continuously instead of jumping as a branch flips.
- **Conditions as loss.** Assertions accumulate the volume of their violating region as a differentiable loss, and a separate exact (unsmoothed) pass records whether every condition truly holds.
- **Two optimizers.** Gradient-based SGD (`optimize`) and gradient-free Nelder–Mead (`optimizeNM`) in `optimizer.py`, both annealing `beta` from 10 down to 0.05 and random-restarting until an unsmoothed run certifies satisfaction. Worked examples: a one-unknown branch (`basic_example`) and a seven-parameter thermostat controller (`therm_example`).

## Run it

```bash
# original (unpinned) stack: PyTorch, SciPy, NumPy, Lark, Hypothesis
pip install torch scipy numpy lark hypothesis

# synthesize parameters for the worked examples
python optimizer.py           # runs basic_example(); therm_example() also defined

# unit tests for the interval domain (meet / join / smooth_join)
python -m unittest testabdomain
```

The interpreter and domain (`expression.py`, `program.py`, `abdomain.py`, `optimizer.py`) are the current, expression-based core; `programtest.py` and `optimizationtest.py` target an earlier matrix-based (`Mx + C`) statement API and are kept for reference.

## How it works

Interval abstract interpretation is exact but its state transformer is piecewise and discontinuous: at a branch the input interval is `meet`-intersected with the condition and its negation, and the two sides are `join`-ed, so a small parameter change can flip a branch and make the output jump. `smooth_join` instead blends the two sides weighted by each one's `alpha` — how much of the interval survived the `meet` — under a temperature `beta`, giving a continuous, differentiable surrogate for the program. Each assertion contributes the volume of its violating region as loss; the optimizer minimizes that loss while annealing `beta → 0`, so the smoothed program converges back to the exact one and any zero-loss result is a sound witness that every boolean condition holds.

Tech: Python 3, PyTorch, SciPy, Lark.
