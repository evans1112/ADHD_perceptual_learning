# Multisensory temporal binding and perceptual learning in children with ADHD

Data and analysis code for a three-experiment study of audiovisual temporal
binding in children with ADHD and typically developing (TD) children, including
a simultaneity-judgement (SJ) training intervention analysed with a Bayesian
Causal Inference (BCI) model.

> **Status: work in progress.** The modelling results in `results/exp3/` are
> not final; the SIFI model fits are currently being re-run with more optimiser
> restarts (see *Known issues* below). Treat parameter-level numbers in this
> repository as provisional.

---

## Experiments

| | Task | Manipulation | n (ADHD / TD) |
|---|---|---|---|
| **Exp 1** | Sound-induced flash illusion (SIFI) | fixed SOA | 28 / 28 |
| **Exp 2** | SIFI | SOA varied (±50 … ±300 ms) | 30 / 30 |
| **Exp 3** | SIFI + SJ + TOJ, pre/post | multi-day SJ training | 23 / 27 |

---

## Repository layout

```
data/            raw, de-identified trial-level data
  exp1/{ADHD,TD}/visual/subNN.xlsx
  exp2/{ADHD,TD}/sobNN.xlsx
  exp3/{SIFI,SJ,TOJ}/{ADHDpre,ADHDpost,TDpre,TDpost}/

analysis/        code that turns data/ into results/
  exp1/exp1_analysis.py
  exp2/exp2_analysis.py
  exp3/behavioral/exp3_behavioral.py
  exp3/BCI/SJ-training/     BCI model for the SJ task      (MATLAB)
  exp3/BCI/SIFI/            2-D BCI model for SIFI x SOA   (MATLAB)
  exp3/BCI/figure/          modelling figures              (Python)

results/         generated figures (PDF + PNG) and summary tables (CSV)
  exp1/  exp2/  exp3/
```

---

## Data dictionary

**Exp 1 and Exp 2** — `.xlsx`, one row per trial

| column | meaning |
|---|---|
| `stimulus` | condition code, e.g. `F1B2150` = 1 flash, 2 beeps, SOA 150 ms |
| `response` | number of flashes reported (`1`, `2`; `0` = no response) |

**Exp 3 SIFI** — `.csv`, one row per trial

| column | meaning |
|---|---|
| `F` | number of flashes presented (1 or 2) |
| `B` | number of beeps presented (0, 1 or 2) |
| `SOA` | stimulus onset asynchrony, ms; positive = flash first |
| `response` | number of flashes reported (`1`, `2`; `0` = no response) |

**Exp 3 SJ and TOJ** — `.csv`, one row per trial

| column | meaning |
|---|---|
| `SOA` | stimulus onset asynchrony, ms |
| `Flag` | trial marker; `2` marks the SOA = 0 baseline trials |
| `Response` | SJ: `1` = asynchronous, `2` = simultaneous. `0` = no response |

Participants are identified only by a sequential number within each group.
The files contain no names, dates of birth or other demographic fields.

---

## The BCI model

Both models are Bayesian Causal Inference models in which the observer decides
whether the auditory and visual signals share a common cause and, if so, fuses
them.

**SJ model** (`analysis/exp3/BCI/SJ-training/`) — free parameters
`[p_common, sigma_t, delta]`, where `sigma_t` is temporal measurement noise and
`delta` is an auditory–visual latency offset (the PSS). The likelihood is
computed by **numerical quadrature rather than Monte-Carlo simulation**: for
equal temporal noise the difference and mean of the two onset measurements are
independent Gaussians and the log evidence ratio is a quadratic form, so the
integral reduces to one dimension under model selection and two under
probability matching. The quadrature was verified against a 4×10⁵-sample
Monte-Carlo simulation of the same generative model (max difference < 1e-3).

**SIFI model** (`analysis/exp3/BCI/SIFI/`) — a two-dimensional BCI model with a
numerosity channel and a temporal channel, fitted across a ladder of nested and
non-nested variants (M0–M8) that differ in which parameters are free and where
the temporal channel comes from. `run_2DBCIst.m` documents the ladder.

Both models are fitted with [BADS](https://github.com/acerbilab/bads), which
must be on the MATLAB path.

---

## Reproducing the analyses

Python (Exp 1, Exp 2, Exp 3 behavioural and modelling figures):

```bash
pip install numpy pandas scipy matplotlib openpyxl
python analysis/exp1/exp1_analysis.py
python analysis/exp2/exp2_analysis.py
python analysis/exp3/behavioral/exp3_behavioral.py
python analysis/exp3/BCI/figure/exp3_modelling_results.py
```

MATLAB (Exp 3 model fitting) — run the SJ fits first, since the SIFI models
take their temporal parameters from that output:

```matlab
addpath(genpath('/path/to/bads'));
run('analysis/exp3/BCI/SJ-training/run_SJfitting.m');
run('analysis/exp3/BCI/SIFI/run_2DBCIst.m');
```

Both scripts contain absolute paths at the top that need to be pointed at your
copy of the repository.

---

## Known issues

- **SIFI model fits need re-running.** In the current fits the multi-start
  diagnostic reports a median of 1 of 5 restarts reaching the optimum, and
  `p_common` sits at its upper bound in a substantial fraction of fits. The
  parameter estimates in `results/exp3/Exp3_modelling_parameter_tests.csv`
  should not be interpreted until this is resolved.
- **Absolute paths** are hard-coded at the top of the MATLAB scripts.
- **No untrained control group**, so pre/post changes cannot be separated from
  practice effects or regression to the mean.

---

## License

Not yet specified. Until a license file is added, default copyright applies and
the material cannot be reused. A common choice for this kind of repository is
MIT or BSD-3-Clause for the code in `analysis/` and CC-BY-4.0 for the contents
of `data/`.

## Citation

Manuscript in preparation. Please contact the authors before reusing the data.
