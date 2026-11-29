# GS-DCR 15-Minute Presentation Script (Revised & Aligned)

**Target duration:** 15 minutes at a measured pace (~1,950 words, ~130 wpm).  
**Presentation cues:** At Slide 9, switch to `results/GS-DCR-实验图谱.html` (or `results/experiment_report.html` for full extension tables); return to Slide 10 for the summary.  
**Revision notes:** Corrected Slide 7 so Cholesky-whitened joint diffusion (G1) and t-copula rank recoupling for per-asset marginals (G2 / Kronos) match `gs_dcr/diffusion.py`, `gs_dcr/crypto.py`, and `gs_dcr/extension.py`; updated Part 3 and Slide 11 with the complete 237-entry extension matrix (`AssetDiT`, `SelectiveSSM`, 271-day daily Kronos & LoRA, Oct–Nov 2025 crypto bars, 24–28 cross-asset panels, and 2,990-day dynamic CVaR allocation).

---

## 00:00–00:45 | Slide 1 — Opening

Good afternoon. Today I’ll present **GS-DCR**, a research prototype for generating joint market scenarios and calibrating portfolio tail-risk forecasts as new losses arrive. The central idea is straightforward: generate one coherent multi-asset scenario bank, project and reuse it across multiple portfolios, and let realized outcomes update each portfolio’s quantile ladder online. I’ll first explain the forecasting problem, then walk through the generative engines and calibration design, and finally use the interactive experiment map to show what the evidence does—and does not—support.

---

## 00:45–01:15 | Slide 2 — Roadmap

The talk has three parts. First, why portfolio tail risk is difficult to forecast. Second, how our joint scenario models and online calibration loop work. Third, the empirical results across our main 12-ETF study, hypothesis tests, and extended cross-asset matrix. Let’s begin with the risk problem.

---

## 01:15–01:30 | Slide 3 — Section 01: The Risk Problem

Let me begin by framing the forecasting challenge.

---

## 01:30–03:05 | Slide 4 — Three Coupled Challenges

Portfolio tail-risk forecasting has to solve three related problems simultaneously. First, asset returns co-move, especially in market shocks; modeling assets in isolation misses joint tail events. Second, portfolios change or coexist: the same market scenario distribution needs to support multiple weight vectors without retraining a separate generator for each allocation. Third, even a well-fit generator can drift or under-disperse in stress regimes, so static quantiles calibrated yesterday may understate risk tomorrow.

This motivates two primary hypotheses. **H1** asks whether a conditional diffusion generator paired with gated online calibration outperforms strong baselines on stress-period Expected Shortfall. **H2** asks whether one shared scenario bank can be reused across portfolios without materially degrading VaR coverage. Throughout, we evaluate scenario quality and quantile calibration separately: realistic cross-asset correlations alone do not guarantee calibrated tails, and calibrated hit rates alone do not prove the underlying scenarios are realistic.

---

## 03:05–04:25 | Slide 5 — Backtest Design

Our main daily study covers **12 U.S. ETFs** over **2,990 out-of-sample trading days** from January 2015 through November 2026, following a **2,517-day** training prefix. At every forecast origin $t$, models see only information available up to $t-1$, refit on an expanding window every 252 days, generate **1,000 scenarios**, and output **VaR and ES** across **five portfolios**—equal-weight, 60/40, fixed Dirichlet, equal risk contribution, and 63-day momentum long-short—at **95%, 97.5%, and 99%** confidence.

We also isolate **six pre-defined stress windows** totaling **565 days**—from the 2015–16 oil/FX shock and 2020 COVID crash to 2022 rate hikes and April 2025 tariffs—and extend the matrix across **237 verified runs** covering DiT and Mamba backbones, 1994–2004 index pretraining, ALFRED macro vintages, Kronos-mini, 24–28 asset panels, intraday crypto, and dynamic CVaR allocation. Comparisons use dependence-aware inference—circular block bootstraps, Holm adjustments, HAC Diebold–Mariano tests, Model Confidence Sets, and anytime-valid e-backtests—because daily market days are not independent regimes.

---

## 04:25–04:40 | Slide 6 — Section 02: Architecture & Calibration

Now I’ll turn from the evaluation protocol to the model architecture itself.

---

## 04:40–06:25 | Slide 7 — Generative Engines (G1, G2 & G3)

We evaluate three classes of scenario generators under the exact same causal timeline.

Our primary **G1** engine is a conditional velocity diffusion model. It filters per-asset volatility with EWMA, whitens standardized residuals using a **Cholesky factor** to capture cross-asset dependence jointly, and conditions on lagged log-volatility and lagged log-VIX. A neural backbone—by default a compact residual MLP, and in extensions an **AssetDiT** attention block or **SelectiveSSM** (Mamba-style) scan—trains on a cosine-angle velocity objective with **1.5× weight on the worst 10% left-tail days**, then generates scenarios via **six deterministic DDIM steps**.

For **G2**, we benchmark a frozen external time-series foundation model, **Kronos-mini** (both zero-shot and rank-4 LoRA). Because Kronos samples each asset marginally, we warm up 32 probability integral transforms and apply **t-copula rank recoupling** over trailing PITs to restore cross-asset dependence while preserving every empirical marginal draw. **G3** provides classical benchmarks: Historical Simulation, Filtered Historical Simulation with GARCH(1,1) and a **GPD extreme-value tail (FHS-POT)**, plus **DCC-t(6)**. From the shared 1,000-scenario bank, we project onto all five portfolios simultaneously to obtain raw seven-point quantile ladders.

---

## 06:25–07:45 | Slide 8 — Online Gated Calibration

The calibration layer compares each portfolio’s realized loss against yesterday’s forecast. We test several feedback rules alongside uncalibrated `raw` forecasts: a fixed-step adaptive conformal tracker (`aci`, step `0.08`), our **drift-gated rule (`gate`)**, a three-rate FACI-style expert mixture (`experts`), plus residual-ACI and PID controls.

Specifically, the `gate` rule accumulates a one-sided Bernoulli CUSUM likelihood-ratio signal on VaR exceedances; once evidence crosses $\ln 4$ (pointing toward a doubled breach rate), the learning rate steps up from `0.08` to `0.32` to react faster during regime shifts, and drops back when the signal clears. We adjust a **seven-quantile grid from 95% to 99.9%**, enforce **monotone projection** to prevent quantile crossings, and compute Expected Shortfall via **trapezoidal integration** anchored to the scenario tail spread. A `var_only` ablation confirms that calibrating the full quantile ladder—rather than shifting VaR alone—is essential for ES accuracy. Let’s look at what the data show.

---

## 07:45–07:55 | Slide 9 — Results Handoff

Let’s switch to the interactive experiment map (`GS-DCR-实验图谱.html`) to inspect the main backtest, hypothesis checks, and extensions.

---

## 07:55–09:20 | Experiment Map — Main Daily Results

On the main overview for the **equal-weight portfolio at 97.5% VaR** (`seed 11`, 2,990 days, nominal `2.50%`), the uncalibrated diffusion model (`g1/raw`) records **118 breaches, or 3.95%**. Enabling gated calibration (`g1/gate`) cuts breaches to **70, or 2.34%** (`Kupiec p = 0.574`, full-period `Z2 = -0.002`), bringing average coverage right in line with target.

Now filter to the **565 stress days**: raw diffusion breaches spike to **8.67%** (`49` hits, `Z2 = -3.186`), and `g1/gate` roughly halves that to **4.42%** (`25` hits, `Z2 = -1.070`). While that is a major improvement—and speeds up post-2022 recovery from **607 days to 5 days**—stress coverage remains above 2.5%, and full-period exceedances still cluster (`Christoffersen independence p = 0.0011`). By comparison, **FHS-POT** achieves **3.89%** in stress (`22` hits, `Z2 = -0.689`), and direct sequence predictors like `transformer/raw` achieve the lowest full-period joint score (`FZ0 = -4.009`). No single model dominates everywhere.

---

## 09:20–10:35 | Experiment Map — Hypothesis Checks (H1 & H2)

Next, open the **H1 and H2** panels. For **H1**, our pre-specified criterion required `g1/gate` to beat both `fhs/pot` and `g1/experts` simultaneously in stress periods. Against `g1/experts`, `g1/gate` wins clearly (`|Z2|` difference `-0.626`, Holm `p = 0.003`). However, against **FHS-POT**, `g1/gate` trails (`|Z2|` difference `+0.381`, 95% block CI `[+0.044, +0.720]`, Holm `p = 0.990`), and the 90% Model Confidence Set keeps the FHS and Transformer variants while excluding `g1/gate`. Thus, H1 is **not supported**. Notably, in a controlled heavy-tailed synthetic simulator where shocks follow clean regime switches, `g1/gate` beats FHS-POT by `2.705` in `|Z2|`—highlighting the gap between stylized drift and real market complexity.

For **H2**, we test whether reusing one 1,000-scenario bank across five portfolios stays within a **0.50 percentage-point** simultaneous upper bound in absolute breach-rate error relative to independent draws. On the 2,990-day main run, **four of five portfolios pass** (`equal`, `60/40`, `dirichlet`, `erc`), while **momentum long-short fails** at `0.702` percentage points. Across all three seeds, `14/15` seed-portfolio pairs pass for MLP (`10/15` for DiT), whereas on short 271-day windows almost none pass due to wide rare-event intervals. Reuse works in practice, with an explicit boundary on long-short factor books.

---

## 10:35–12:15 | Experiment Map — Extensions, Kronos & Allocation

Let’s inspect the extension tabs, which verify **237 matrix entries across 236 forecast files** with zero missing runs.

First, **scenario budgets and architectures**: moving from 500 to 2,000 paths nudges MLP stress `Z2` only slightly (`-1.034` to `-0.996`). Across the full 2,990 days, cold-start **AssetDiT** reduces equal-weight breaches to `1.81%` (`3.54%` in stress, seed 11), and **SelectiveSSM (Mamba)** achieves `2.31%` (`4.07%` in stress), while 1994–2004 index pretraining, ALFRED macro vintages (where high-yield spread `BAMLH0A0HYM2` covers `748` days from Nov 2023), forward HMM, and 45-day-lagged FF5 factors yield mixed or seed-dependent shifts without overturning FHS-POT.

Second, **Kronos vs. diffusion—correlation versus tail magnitude**: on the matched **271-day daily ETF** window (`500` paths, post-release), `Kronos-mini + t-copula` beats MLP on cross-asset correlation RMSE (`0.183` vs. `0.350`), yet its marginal tails are severely under-dispersed (`99%` loss quantile `1.10%` vs. `2.00%` observed), resulting in `5.54%–5.90%` gated breaches (`15–16` vs. `~6.8` nominal). Rank-4 LoRA slightly improves `FZ0` across all three seeds, though all paired intervals cross zero. In **intraday BTC/ETH** over full Oct–Nov 2025, `g1/gate` reaches `2.65%–2.89%` on 15-minute bars (`5,856` bars) versus `2.51%` for `fhs/pot`, `2.85%` for `Realized-GARCH`, and conservative `1.67%–1.74%` for `kronos/gate`—contrasting sharply with the single-day 96-bar diagnostic where `g1` breached `12/96` (`12.5%`). Scaling to **24–28 cross-asset universes** (`USO`, `BTCUSDT`, `DXY`, `WTI`) further exposes low-width MLP instability in extreme mixed-asset tails.

Third, in our **2,990-day dynamic 1.5% CVaR-budget allocation replay** (allowing zero-return cash, 30% asset cap, zero budget breaches), `g1/gate` at 5 bp cost lowers daily turnover (`15.51%–16.12%` vs. `24.30%–24.64%` for `fhs/gate`) and max drawdown (`17.20%–18.32%` vs. `19.46%–20.90%`), while cutting the legacy Basel 10-day VaR+sVaR capital proxy mean from `0.567–0.578` (`g1/raw`) to `0.414`.

---

## 12:15–12:30 | Return to Slide 10 — What We Learned

Returning to the slides, three core takeaways summarize the evidence.

---

## 12:30–14:25 | Slide 11 — Takeaways and Boundaries

First, **online gated calibration is a first-order fix for marginal coverage, not a cure-all for tail clustering**. It brings full-period diffusion breaches from `3.95%` to `2.34%`, halves stress breaches from `8.67%` to `4.42%`, and cuts dynamic allocation turnover—yet stress exceedances remain above target and serially dependent.

Second, **shared scenario reuse is feasible within measured tolerances**. Four of five portfolios meet the 0.50-point non-inferiority margin over 2,990 days, while momentum long-short strategies and short horizons still warrant portfolio-specific checks.

Third, **generator quality splits across correlation structure and tail amplitude**, and added architectural complexity does not automatically outperform `FHS-POT` or direct quantile predictors. Key limits remain: survivorship-biased ETF snapshots, ex-post stress labels, incomplete pre-2023 high-yield spread vintages, no market impact or bid-ask execution modeling, and research-only capital proxies lacking FRTB desk positions, liquidity horizons, and P&L attribution.

---

## 14:25–15:00 | Slide 12 — Closing

To close, **GS-DCR** unifies conditional joint-scenario generation, multi-portfolio projection, and online quantile-ladder calibration in a strictly causal loop. Its central empirical lesson is clear: dynamic feedback reliably repairs light-tailed coverage and improves portfolio turnover, while extreme crisis clustering and strong classical benchmarks define the frontier for better generative tail modeling. Thank you—I’m happy to take your questions.
