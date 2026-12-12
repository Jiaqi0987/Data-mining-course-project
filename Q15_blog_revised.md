# When Smart Experiments Mislead: Active Learning Bias under a Wrong Model

*Huiying Zhang, Jiaqi Wu and Lan Zeng* · Data Mining, Fall 2026 · Research Question 15 · 7 December 2026

**Abstract.** A Bayesian learner that chooses each experiment by maximal expected information gain (EIG) can end up predicting worse on its target population than the best member of its own model class, however much data it collects, when the model class is wrong. Research Question 15 asks when this *active learning bias* occurs and how it depends on the degree of misspecification and on the noise level the model assumes. We study it on a ladder of models. For linear-Gaussian polynomial regression, where the EIG designs do not depend on the responses, we derive the limit of the excess log loss. For a one-parameter logistic threshold model, where the designs do depend on the responses, we prove that on a declared class of instances the designs and the posterior converge to the point where the truth is 50/50, and that the bias persists if and only if the model centred at that point misjudges the population-average response probability. On the same class the long-run gap is not monotone in the assumed noise in general. Richer models are studied by simulation only. The work was carried out with AI assistants, and we describe how their output was checked and what remains unverified.

---

## 1. Problem and motivation

### 1.1 A first example: informative is not representative

Take inputs $x \in [-1, 1]$ and a target population $g = \mathrm{Unif}[-1, 1]$: we want to predict well for inputs spread evenly over the interval. The truth is

$$y = x^2 + e, \qquad e \sim N(0, \sigma^2).$$

The learner uses a linear-Gaussian model with a fixed assumed variance $s > 0$ and a Gaussian prior,

$$y \mid x, a, b \sim N(a + bx,\ s), \qquad (a, b) \sim N(0, \Sigma_0), \quad \Sigma_0 \text{ positive definite}.$$

It is misspecified: no member has mean $x^2$. The learner chooses each new $x$ to maximize the expected information gain about $(a, b)$. In this model the EIG at $x$ is $\tfrac12 \log\bigl(1 + \varphi(x)^\top \Sigma_n \varphi(x)/s\bigr)$ with $\varphi(x) = (1, x)^\top$ and $\Sigma_n$ the posterior covariance, which does not depend on the observed $y$'s. So the whole design sequence is fixed before any data arrive. With $\Sigma_0 = I$ it alternates $+1, -1, +1, -1, \dots$ (ties are broken towards the larger $x$).

At both endpoints the true mean is $1$, so the posterior mean line converges to $y = 1$. The member of the model that predicts best on $g$ under log loss is the least-squares line for the population, $y = 1/3$. Random sampling from $g$ finds it; EIG sampling never does. The excess log loss of the EIG learner converges to

$$\Delta_\infty = \frac{\lVert 1 - \tfrac13 \rVert^2_{L^2(g)}}{2s} = \frac{2}{9s},$$

which is $8/9 \approx 0.889$ nats at $s = 0.25$ (with $\sigma^2 = s = 0.25$ and $\Sigma_0 = I$, the exact values are $\Delta_{10} = 0.7845$, $\Delta_{100} = 0.8769$ and $\Delta_{1000} = 0.8877$). In this instance, after the first observation each additional observation makes $\Delta_n$ larger: more data only make the wrong line more confident.

![EIG samples only the two ends of the interval and learns y = 1, not the population-optimal y = 1/3](figures/fig1_linear_toy_picture.png)

*Figure 1. Linear-Gaussian model with fixed assumed variance $s$ and a Gaussian prior, truth $x^2$, target uniform on $[-1, 1]$. EIG places all observations at $x = \pm 1$.*

### 1.2 Learning parameters is not the same as predicting a population

EIG measures how much an observation is expected to reduce uncertainty about the model's parameter $\theta$. If the model is correct and identifiable, there is a true $\theta$; it is the best parameter for every input distribution, so learning it precisely also gives the best predictions on any target population.

Under misspecification there is no true $\theta$. Data collected under a design distribution $\xi$ pull the posterior towards the member that fits best *under $\xi$*,

$$\theta(\xi) = \arg\min_\theta \int \mathrm{KL}\bigl(f(\cdot \mid x)\,\Vert\, m(\cdot \mid x, \theta)\bigr)\,\xi(dx),$$

while prediction on the target needs the member that fits best under $g$. EIG chooses $\xi$ to make the posterior concentrated, not to make $\xi$ resemble $g$, and it does not know $g$ at all. The two objectives coincide only when the model is right or when the chosen designs happen to lead to the same best member as $g$ does. Active learning bias is the gap between them.

### 1.3 Setting and definitions

We follow the setting of Question 15. The design space is $\mathcal X$, the target population is a probability distribution $g$ on $\mathcal X$, the true conditional density of a response is $f(y \mid x)$, and the learner's model class is $\{m(y \mid x, \theta) : \theta \in \Theta\}$ with prior density $\pi_0$. The class is **misspecified** when no $\theta$ reproduces $f$.

- **Posterior.** After $n$ observations, $\pi_n(d\theta) \propto \pi_0(\theta) \prod_{i \le n} m(y_i \mid x_i, \theta)\,d\theta$.
- **Posterior predictive.** $q_n(y \mid x) = \int m(y \mid x, \theta)\,\pi_n(d\theta)$. This is the trained model whose predictions are scored.
- **Exact EIG.** The mutual information between $\theta \sim \pi_n$ and the next response at $x$:
  $$U_n(x) = H\bigl[q_n(\cdot \mid x)\bigr] - \int H\bigl[m(\cdot \mid x, \theta)\bigr]\,\pi_n(d\theta),$$
  where $H$ is the entropy. The next design is $x_{n+1} \in \arg\max_x U_n(x)$, with a fixed tie-breaking rule.
- **Target risk.** $R_g(q) = \int \int -\log q(y \mid x)\, f(y \mid x)\,dy\, g(dx)$, the expected log loss on the target.
- **Within-class benchmark.** $R_* = \min_{\theta \in \Theta} R_g\bigl(m(\cdot \mid \cdot, \theta)\bigr)$, attained at $\theta^*$.
- **Excess risk.** $\Delta_n = \mathbb E\bigl[R_g(q_n)\bigr] - R_*$, where the expectation is over the training history: the observed responses and, through them, the designs.
- **Active learning bias** occurs when $\liminf_{n\to\infty} \Delta_n > 0$.
- **Misspecification measure.** With $D_g(\theta) = \int \mathrm{KL}\bigl(f(\cdot \mid x)\,\Vert\, m(\cdot \mid x, \theta)\bigr)\,g(dx)$, the measure used by Sloman et al. [1] is $D_{\mathrm{model}} = \min_\theta D_g(\theta) = D_g(\theta^*)$. Since $R_g(m_\theta)$ equals the conditional entropy of the truth plus $D_g(\theta)$, we have $R_* = H_g(f) + D_{\mathrm{model}}$.

**The binary threshold model.** Most of our results concern binary responses. Let $\sigma(z) = 1/(1 + e^{-z})$ be the logistic sigmoid and $h(u) = -u \log u - (1 - u)\log(1 - u)$ the binary entropy. Then:

- the **true response probability** is $r(x) = P(y = 1 \mid x) = \sigma(\eta(x))$ for a true logit $\eta$;
- the **model** is $p_\theta(x) = \sigma\bigl(\varepsilon(x - \theta)\bigr)$, with the slope $\varepsilon > 0$ fixed and only the threshold $\theta \in \Theta = [-A, A]$ learned;
- the posterior predictive is $q_n(x) = \int p_\theta(x)\,\pi_n(d\theta)$ and the exact EIG is $U_n(x) = h\bigl(q_n(x)\bigr) - \int h\bigl(p_\theta(x)\bigr)\,\pi_n(d\theta)$;
- the target risk is $R_g(q) = \int \bigl[-r \log q - (1 - r)\log(1 - q)\bigr]\,dg$.

**Assumed noise.** The question writes $\tau$ for the noise level the model assumes. In the linear-Gaussian example $\tau = s$, a *variance*. In the threshold model $\tau = 1/\varepsilon$, a *scale*: a flatter sigmoid (small $\varepsilon$) treats responses as noisier. The two are not the same kind of quantity, and results about one do not transfer automatically to the other.

### 1.4 The question

Question 15 asks which properties of the truth, the model and the target population decide whether active learning bias occurs, and how it depends on misspecification and on the assumed noise. Its precise reading has two parts, posed on a declared class $\mathcal K$ of instances:

- **(i) Presence.** Find a condition $\mathsf C$ on the instance, stated through its primitives and not through $\Delta_n$, the realized data or an assumed limit of the designs, such that $\liminf_n \Delta_n > 0 \iff \mathsf C$ for every instance in $\mathcal K$.
- **(ii) Misspecification and noise.** For families in $\mathcal K$ that differ only in $\tau$, determine conditions under which $\lim_n \Delta_n$ is nonincreasing in $\tau$, and express this limit, or an upper bound on it, through $D_{\mathrm{model}}$ and declared instance-level quantities.

The class must be defined by regularity conditions on the primitives and must (a) contain misspecified instances whose EIG designs depend on the responses, (b) be open under perturbations of the truth within a declared, injectively parameterized family, and (c) be open under changes of $\tau$. The behaviour of the designs must be derived from the exact EIG rule. The question allows an answer to another precise reading of the authors' general question, provided it states its reading.

**Our reading.** We answer for one learned threshold with a fixed slope, exact EIG maximization over a continuous design interval, log loss on a target population, and the class $\mathcal C$ declared in Section 4.3.

### 1.5 Background and why the problem is open

Sloman, Oppenheimer, Broomell and Shalizi [1] studied active learning bias in Bayesian adaptive experimental design. They analysed a linear-Gaussian model, where the posterior is available in closed form and the design sequence is fixed in advance [1, §6.1], and ran simulations for linear regression, a logistic classification task [1, Appendix B] and a preference-learning task [1, §7]. In their experiments the bias appeared only under misspecification, tended to grow with $D_{\mathrm{model}}$, and tended to shrink when the model assumed more noise. Because their conclusions rest on simulations, they asked for theory delineating when the bias should be expected [1, §8.2]. In their classification and preference-learning examples the EIG designs depend on past responses.

Related work covers neighbouring situations. The statistical bias that active learning introduces, because the training data no longer follow the population distribution, and corrective weights for it are studied by Farquhar, Gal and Rainforth [2]. Active learning under misspecification is analysed for approximately linear regression with importance-weighted least squares [3] and for generalized linear models [4]. Tang, Sloman and Kaski [5] decompose squared generalization error under misspecification into misspecification, estimation and amplification terms; their Theorem 1 assumes a finite model class and a training distribution that is positive on every design [5, pp. 4–5], which EIG designs need not satisfy. Classical sequential design covers the linear case: the sequential D-optimal algorithm of Wynn [6] and the equivalence theorem of Kiefer and Wolfowitz [7], with the D-optimal nodes for polynomial regression due to Guest [8] and Hoel [9]. For nonlinear models, Ying and Wu [10] study sequential designs driven by maximum-likelihood recursions and show robustness to misspecification for a truncated version, and Freise, Gaffke and Schwabe [11] prove consistency of least squares in the adaptive Wynn algorithm. As far as the question bank's literature search found, none of these gives a criterion for persistent excess log loss when the designs are chosen by exact EIG and depend on the responses.

Three features make the problem hard:

- **Adaptive feedback.** The current posterior decides where to sample, and the collected data decide how the posterior is updated.
- **Misspecification.** The best-fitting parameter depends on the design distribution, which keeps changing during learning.
- **Joint convergence.** Whether and where the model and the design distribution converge is not known in advance; both must be derived together from the EIG rule. Standard concentration results assume inputs drawn independently of the responses and do not apply directly.

---

## 2. Methodology

### 2.1 A ladder of models

| Rung | Model | Do the designs depend on the responses? | Kind of result |
| --- | --- | --- | --- |
| 1 | Linear-Gaussian polynomial regression of degree $d$ | No | Proof |
| 2 | Logistic threshold model: slope $\varepsilon$ fixed, threshold $\theta$ learned | Yes | Proofs on a declared class; simulations |
| 3 | Two-parameter logistic model; a setting modelled on Appendix B of [1] | Yes | Simulation only |

Each claim in the project carries one of three labels: **proved**, **simulated** (a finite-horizon observation), or **open**.

### 2.2 Three settings that must not be confused

| Setting | Parameters and designs | EIG maximization | What we have |
| --- | --- | --- | --- |
| S1 | Continuous: $\Theta$ an interval, designs in $[-1, 1]$ | Exact | All convergence theorems |
| S2 | Finite grids | Exact | Propositions C and D |
| S3 | Finite grids | Numerical, with an absolute tie tolerance of $10^{-12}$ | The main grid simulations |

The main grid experiments reported in Section 4.7 run in S3, and no theorem covers S3. The project also contains near-continuous simulations (log posterior on a $10^{-4}$ grid, EIG maximized numerically over the continuous design interval) and recomputations that target exact grid maximization without a tolerance. Both are numerical approximations of S1 and S2, not exact maximization in the mathematical sense. A theorem in S1 says nothing by itself about the infinite-horizon behaviour of S3; Proposition E (Section 4.6) shows that a tolerance can change the limit.

### 2.3 The central idea: a self-consistent point

In the threshold model, two heuristic facts interlock.

1. **Where EIG samples, given the posterior.** When the posterior is concentrated near $m$, the EIG at $x$ is approximately one half of the posterior variance times the Fisher information of one observation, $\tfrac12 s_n^2\,\varepsilon^2 \sigma'\bigl(\varepsilon(x - m)\bigr)$. This is largest where the model predicts $\tfrac12$, at $x = m$ (projected onto $[-1, 1]$).
2. **What is learned, given the designs.** If the data are collected at a single $x$, the posterior moves to the threshold at which the model reproduces the true response probability there:
   $$p_\theta(x) = r(x) \iff \theta = T(x) := x - \frac{\eta(x)}{\varepsilon}.$$

A limit, if one exists, must satisfy $x = T(x)$, that is $\eta(x) = 0$: the point $x^*$ where the truth is 50/50. In the main example, $\eta(x) = 4x + 3x^2$ and $\varepsilon = 4$, so

$$T(x) = x - \frac{4x + 3x^2}{4} = -\tfrac34 x^2,$$

and the only self-consistent point in $[-1, 1]$ is $x^* = 0$.

This calculation identifies a **candidate** limit only. It assumes that the posterior concentrates, that EIG then samples near the posterior mean, that the designs converge and that the data drive the estimate to $T(x)$. It does not exclude non-convergence, cycling or sticking at the boundary. The proofs replace each of these assumptions.

### 2.4 Proof strategy for the threshold model

The convergence proofs (Theorem 1 for the main example, Theorem 1′ as a general criterion, Theorem A on the class) have three steps and never assume that the designs converge.

1. **Posterior concentration for arbitrary histories.** On $\mathcal X \times \Theta$ the log-likelihood has curvature at most $-c_0 n$ for *every* data sequence, where $c_0 > 0$ depends only on $\varepsilon$ and $A$. This gives deterministic bounds: the posterior puts mass at most $\frac{4}{\mu t^2} e^{-3\mu t^2/8}$ (with $\mu = c_0 n$) outside $[\hat\theta_n - t, \hat\theta_n + t]$, and the posterior mean is within $\sqrt{5/\mu}$ of the maximum-likelihood estimate $\hat\theta_n$. No independence of the inputs is needed.
2. **Rigorous localization of the EIG maximizer.** A two-sided bound shows that the exact EIG equals $\tfrac12 s_n^2$ times the Fisher information $\varepsilon^2\sigma'\bigl(\varepsilon(x - m_n)\bigr)$, up to factors that do not depend on the design. Hence every exact maximizer lies within a deterministic distance $\rho_n \to 0$ of the projected estimate $\Pi(\hat\theta_n)$.
3. **Convergence of the estimate by bracketing.** The score $S_n(\theta) = \varepsilon \sum_{i \le n}\bigl(p_\theta(x_i) - y_i\bigr)$ is monotone in $\theta$. Its random part $\sum_i \bigl(y_i - r(x_i)\bigr)$ is a martingale with bounded increments, controlled by the Azuma–Hoeffding inequality [12, 13, 14] and the Borel–Cantelli lemma. Because the designs sit near $\Pi(\hat\theta_n)$, sign bounds on $r - p_\theta$ squeeze $\hat\theta_n$ into the intervals
   $$I_0 = \Theta, \qquad I_{k+1} = \operatorname{conv} T\bigl(\Pi(I_k)\bigr).$$
   If $T([-1, 1]) \subset (-A, A)$ (the *range assumption*) and $\bigcap_k I_k = \{\theta_\infty\}$, then $\hat\theta_n \to \theta_\infty$, the posterior converges weakly to the point mass at $\theta_\infty$, and $x_n \to \Pi(\theta_\infty)$ almost surely. This is Theorem 1′.

The risk statement then follows by bounded convergence: the predictions $q_n$ converge uniformly to $p_{\theta_\infty}$ and stay in a range where the log loss is bounded and Lipschitz. The manuscript uses no stochastic-approximation theorem; the bracketing argument needs only the monotonicity of the score and the sign bounds. The martingale dichotomy in [15, Theorem 4.3.1] is used only for Proposition D.

### 2.5 Simulation designs

| Experiment | Truth and model | Prior, parameter range and grids | Target | Design rule | Repetitions × steps | Reported quantity |
| --- | --- | --- | --- | --- | --- | --- |
| Linear example (Section 1.1) | $y = x^2 + e$, $e \sim N(0, 0.25)$; model $N(a + bx, s)$, $s = 0.25$ | $(a, b) \sim N(0, I)$ | $\mathrm{Unif}[-1, 1]$ | exact EIG; ties to the larger $x$ | exact computation; 4,000 Monte Carlo runs as a check | $\Delta_n$ |
| Main threshold experiment (S3) | $\eta = 4x + 3x^2$; model $\sigma(4(x - \theta))$ | $\theta$ on 401 equally spaced points in $[-2, 2]$, uniform prior; designs on 201 points in $[-1, 1]$ (mesh $0.01$) | $\mathrm{Unif}[-1, 1]$ (Gauss–Legendre quadrature) | EIG computed exactly on the grids; the largest $x$ within $10^{-12}$ of the maximum | $1{,}000 \times 2{,}000$ | $\Delta_n$ with the posterior predictive; benchmark $R_*$ over the parameter grid; $\pm$ one Monte Carlo standard error across repetitions |
| Response-dependence check (S3) | as above | as above | — | as above | 500 histories, 12 checkpoints | direction of the change in the next design |
| Two-parameter model (S3) | $\sigma(6x + 5x^2)$; model $\sigma(\beta_0 + \beta_1 x)$ | $\beta_0$ on 121 points in $[-3, 3]$, $\beta_1$ on 161 points in $[0, 8]$, uniform prior; designs on 201 points | $\mathrm{Unif}[-1, 1]$ | as above | $200 \times 2{,}000$ | lower sampling location over the final 500 steps; $\Delta_n$ per group |
| Appendix-B-style experiment | $\sigma(b_0 + b_1 x + b_2 x^2)$; model $\sigma(\varepsilon(\beta_0 + \beta_1 x))$, $\varepsilon \in \{1, 0.1, 0.01\}$ | about $8 \times 10^4$ prior atoms from $\beta_0 \sim N(0, 100^2)$, $\beta_1 \sim N(0, 10^2)$; designs the integers $0, \dots, 100$ | $\mathrm{Unif}(0, 100)$ | as above | $1{,}000$ per cell $\times 100$ | absolute population log loss |

For the Appendix-B-style experiment the generating parameters were drawn with a fixed seed from $N(0, \operatorname{diag}(100^2, 10^2, 0.1^2))$, and one draw was selected by the rule described in [1, footnote 15]. The paper does not give all of these choices, so this is an experiment *in the structure of* Appendix B, with settings chosen for this project, not a numerical replication of the paper.

---

## 3. AI-assisted research process

### 3.1 Tools and roles

The written records of the project (the research record and the project report) name Claude as the AI research assistant. It drafted the derivations and proofs, wrote and ran the simulation code, produced the figures and wrote the research record. Our presentation slides also list Codex (literature review, a walkthrough of the source paper, research prompts) and Gemini (review of the code and the script descriptions). The model versions are not recorded in the materials. The group chose the question, read the drafts, questioned assumptions and decided which claims to accept.

### 3.2 Workflow

The project ran in five rounds from 30 November to 2 December 2026, followed by a verification round from 3 to 5 December. Each round followed the same loop:

1. **Generate.** The assistant drafts a derivation, an experiment or a section for one precise target.
2. **Audit.** Every claim goes into a ledger with its setting (S1, S2 or S3), its kind of evidence (proved, simulated, open) and how it was checked. The ledger has about 200 entries.
3. **Feedback.** Group members comment, write an improvement plan, or write a review note on a proof.
4. **Revise.** The assistant addresses the feedback. Each change is recorded.
5. **Verify.** Proofs are re-derived, constants recomputed, and experiments rerun against stored outputs.

### 3.3 How AI output was checked

Different checks establish different things, and we keep them apart.

| Check | What it establishes | What it does not establish |
| --- | --- | --- |
| **Independent derivation.** A step is re-derived without looking at the original derivation. | The logic of that step, as far as the person or agent re-deriving it can judge | The correctness of steps that were not re-derived |
| **Constant recomputation.** Constants are recomputed with separate code; the main limit $0.0207114871$ was recomputed by two methods (adaptive quadrature with a bracketing root search, and Gauss–Legendre quadrature). | The arithmetic | The logic of the proof that uses the constant |
| **Adversarial histories.** Reviewers attacked "for every history" statements with deliberately unfavourable data sequences. | That the deterministic bounds survive those attempts | That they hold for all histories; only the proof can show that |
| **Sensitivity checks.** The grid mesh was refined from $0.01$ to $0.005$ and $0.0025$, the parameter grid refined, the tie rule replaced by a recomputation that targets exact grid maximization, and the linear-algebra kernel fixed after a processor change. | That reported numbers do not depend on these implementation choices, within the ranges tried | Behaviour beyond the horizons and settings tried |
| **Reruns.** Commands rerun in the same environment and compared with the stored outputs. | Reproducibility of the stored results | Their correctness |

Early on, the assistant also checked its own work, and that was not enough: in the first two rounds 31 checks were logged, and 15 of them overturned or corrected something the assistant had stated.

**Verification round (3–5 December).** We added three checks.

- **Blind review.** Three reviewer agents started new conversations with no project history. Each received only the proof text of its block, without the ledger or any "verified" labels, and was asked to find errors, re-derive each step, recompute each constant and attack the "for every history" claims. The reviewers were independent of the author in what they had seen, not in model family, and their reports are not third-party mathematical certification. They found no mathematical error in Theorems 1, A, A′ and L and reproduced every constant. They confirmed three issues: a false pointwise remark in Proposition N2, four wrong digits in one table row of the linear note, and an under-claim, a range our own theorem covers that we had listed as unproved. They also listed seven smaller gaps.
- **Reruns.** All 60 pending rerun commands, which correspond to the 56 experiments the report listed as not yet rerun, were completed. Every result file matched the stored output: identical, or numerically equal apart from timing fields and one added metadata key.
- **Check against the question text.** The full text of Question 15 was compared with our write-up, and three over-claims in our wording were corrected (Section 5.1).

**What was applied.** The two errors were corrected, and the under-claim became Proposition T (Section 4.4). The seven smaller gaps each have a proposed one-line fix; **none of them has been applied** to the manuscript. They concern, for example, openness in the truth (Section 4.3), a tie-breaking rule in Theorem L that must not use the responses, and an integrability assumption in Theorem L (d).

**Human check.** The archive records that on 5 December one of us (J. W.) re-derived the criterion step of Theorem A (Step 5) and the computations of Proposition T, with AI assistance, and found no error. That check did not cover the supporting lemmas (posterior concentration, EIG localization, bracketing), and it is not an independent review. Proposition T has had no independent review.

### 3.4 Three cases where a check overturned the AI

**A scope question changed a conclusion.** The assistant stated that a positive gap remains at every assumed noise level, based on a lower bound of $0.0100$ computed with thresholds in $[-40, 40]$. A group member asked over which range of thresholds this held. With the range $[-2, 2]$ actually used in the experiments, the candidate long-run gap falls to $0.0091$, $0.00136$ and $0.00014$ at $\varepsilon = 0.1$, $0.01$ and $0.001$. A simulation at $\varepsilon = 0.05$ ($300 \times 20{,}000$) gives $0.005802 \pm 0.000004$ against a candidate value of $0.00581$; with thresholds in $[-10, 10]$ it gives $0.009993 \pm 0.000008$. The learner's own population log loss is the same in both runs, about $0.6844$; only the benchmark differs (Section 4.5).

**A written review caught a proof step that numerics had passed.** In Proposition C, a step compared the EIG at the selected grid point with the EIG at the projected posterior mean, which is not a grid point. The fix compares with the nearest grid point; one constant changed from $0.22911$ to $0.22917$, and the statement was unchanged. A numerical check confirms the arithmetic of a step, not its logic.

**The implemented rule turned out to be part of the model.** In a 20,000-step run at $\varepsilon = 16$, the absolute tie tolerance of the code pushed part of the designs to $x = +1$ from step 7,243 on. Recomputed without the tolerance, $\Delta_{20000}$ is $0.06828 \pm 0.00207$ instead of $0.06994 \pm 0.00217$. A paired recomputation of the eight groups of 2,000-step runs changed the mean of $\Delta_n$ by at most $4 \times 10^{-7}$.

---

## 4. Results and findings

### 4.1 Rung 1: the linear benchmark (proved)

**Setting.** Model $y \mid x, \beta \sim N\bigl(\varphi(x)^\top\beta, s\bigr)$ with $\varphi(x) = (1, x, \dots, x^d)^\top$ and fixed $s > 0$; prior $\beta \sim N(\beta_0, \Sigma_0)$ with $\Sigma_0$ positive definite; truth $y = f(x) + e$ with bounded noise variance; designs in $[-1, 1]$ by exact EIG; any target $g$ on $[-1, 1]$.

**Theorem L.** The design sequence does not depend on the responses. Its empirical distribution converges to the D-optimal design $\xi^*$, which puts weight $1/(d + 1)$ on each zero of $(1 - x^2)P_d'(x)$, where $P_d$ is the Legendre polynomial. The posterior mean converges to the coefficients of $I_d f$, the polynomial that interpolates $f$ at these nodes, and

$$\Delta_n \to \Delta_\infty = \frac{\lVert I_d f - \Pi f \rVert^2_{L^2(g)}}{2s},$$

where $\Pi f$ is the $L^2(g)$ projection of $f$ onto polynomials of degree $d$. For $d = 1$, $f = x^2$ and uniform $g$ this gives $2/(9s)$.

The D-optimal limit design and its nodes are classical [6, 7, 8, 9]. What we derived is the resulting limit of the excess log loss under misspecification, with a self-contained convergence proof that starts from the prior precision instead of an initial design. We have not checked whether this limit formula appears in earlier literature.

**What it shows.** The size of the misspecification does not determine the bias. Two truths with the same $D_{\mathrm{model}}$ can give a positive and a zero gap; what matters is where the model error sits relative to the design nodes. Because $\Delta_\infty \propto 1/s$, in this class the limit is strictly decreasing in the assumed variance $s$ whenever it is positive. The question lists this case as a restricted version because its designs do not depend on the responses, so it is not an answer to part (i).

### 4.2 Rung 2: the main example (proved)

**Theorem 1 and Corollary 1.** Let $\eta(x) = 4x + 3x^2$, $\varepsilon = 4$, $\Theta = [-2, 2]$ with the uniform prior, designs in $[-1, 1]$, and exact EIG maximization (S1). Then almost surely $x_n \to 0$, $\hat\theta_n \to 0$, and $\pi_n$ converges weakly to the point mass $\delta_0$. For any target $g$, $\Delta_n \to R_g(p_0) - R_*$. For $g = \mathrm{Unif}[-1, 1]$ the limit is $0.0207114871$, with best threshold $\theta^* = -0.1468024$.

**In simulation (S3).** The main grid experiment gives $\Delta_{2000} = 0.02049 \pm 0.00010$ (one Monte Carlo standard error over 1,000 repetitions). The appropriate comparison value is the grid candidate $0.020702$, because the simulation takes $R_*$ over the parameter grid. The remaining difference of about 1% is accounted for by identifiable finite-$n$ terms, mainly a small residual shift of the posterior mean at $n = 2000$ and its fluctuation across repetitions. Random sampling keeps decreasing like $1/n$.

![EIG excess risk levels off near 0.0205 while random sampling keeps falling](figures/fig4_binary_delta_vs_n.png)

*Figure 2. Main threshold experiment in S3, 1,000 repetitions. The dashed line is the grid candidate value $0.0207$, not the continuous limit $0.0207114871$ of Corollary 1.*

### 4.3 The class $\mathcal C$ and the criterion (proved)

An instance consists of a target $g$ on $[-1, 1]$, a true logit $\eta$, a slope $\varepsilon > 0$ (so $\tau = 1/\varepsilon$), a parameter interval $\Theta = [-A, A]$ and a prior density $\pi_0$, with designs in $[-1, 1]$ chosen by exact EIG maximization over the continuous interval (S1). It belongs to $\mathcal C$ if:

- **(A1)** $\eta$ is continuous and has a zero $x^*$ in the open interval $(-1, 1)$;
- **(A2)** the secant slopes are positive and bounded: $0 < \lambda_- \le \eta(x)/(x - x^*) \le \lambda_+$ for all $x \ne x^*$;
- **(A3)** $\varepsilon > \lambda_+/2$;
- **(A4)** $A \ge 1 + 2\lvert x^*\rvert$;
- **(A5)** $0 < \pi_{\min} \le \pi_0(\theta) \le \pi_{\max} < \infty$ on $\Theta$.

By (A2), $x^*$ is the unique point where the true response probability is $\tfrac12$. (A2) and (A3) make $T$ a contraction towards $x^*$, and (A4) gives the range assumption.

> **Theorem A.** For every instance in $\mathcal C$ and every choice among the EIG maximizers, almost surely
> $$x_n \to x^*, \qquad \hat\theta_n \to x^*, \qquad \pi_n \Rightarrow \delta_{x^*},$$
> and $\lim_n \Delta_n = \Delta_\infty := R_g(p_{x^*}) - R_* \ge 0$, with
> $$\Delta_\infty > 0 \iff \int \sigma\bigl(\varepsilon(x - x^*)\bigr)\,g(dx) \ne \int r(x)\,g(dx).$$

Because the limit exists, $\liminf_n \Delta_n > 0$ holds exactly when the condition on the right holds. **In words:** the bias persists if and only if the model member centred at the truth's 50/50 point predicts a different population-average response probability from the true one.

**Why the criterion follows.** The map $\theta \mapsto R_g(p_\theta)$ has derivative $\varepsilon \int (r - p_\theta)\,dg$ and second derivative $\varepsilon^2 \int p_\theta(1 - p_\theta)\,dg > 0$, so it is strictly convex with a unique minimizer $\theta^*$. Since $x^*$ is interior to $\Theta$, $\Delta_\infty = 0$ exactly when the derivative vanishes at $x^*$, which is the equality of the two averages.

**Examples.**
- In the main example, $\int r\,dg = 0.5706 \ne 0.5$, so the bias persists.
- The criterion is not automatic. For $\eta(x) = kx$ with $k \ne \varepsilon$ and $\varepsilon > k/2$, the model has the wrong slope and is misspecified, yet for every symmetric $g$ both averages equal $\tfrac12$ and $\Delta_\infty = 0$.
- For the quadratic subfamily with $c \ne 0$ and any symmetric $g$ other than $\delta_0$, $\Delta_\infty > 0$ for every admissible $\varepsilon$.

**Does $\mathcal C$ meet the class requirements of the question?**

| Requirement | Status |
| --- | --- |
| Defined by regularity conditions on the primitives | Yes: (A1)–(A5) involve only $\eta$, $\varepsilon$, $A$ and $\pi_0$ |
| (a) Contains misspecified instances whose designs depend on the responses | Yes. The quadratic subfamily $\mathcal C_1$ ($\eta = kx + cx^2$, $k > \lvert c\rvert > 0$, $\varepsilon > (k + \lvert c\rvert)/2$, $A \ge 1$) is misspecified. The designs depend on the responses because, for a fixed model, Theorem A sends them to different limits under different truths; in the main example $x_2 = \mp 0.919$ after $y_1 = 1$ and $y_1 = 0$ |
| (b) Open under perturbations of the truth | **Shown for $\mathcal C_1$ only**: in the family $\{kx + cx^2\}$ indexed by $(k, c)$, the admissible set is open. For other instances of $\mathcal C$ an argument through the scaling family $(1 + t)\eta$ has been proposed (gap G-a) but not written into the manuscript |
| (c) Open under changes of $\tau$ | Yes: the admissible slopes form the open interval $(\lambda_+/2, \infty)$ |
| Design behaviour derived from the EIG rule | Yes: no limiting design law is assumed |

So on $\mathcal C$, which is defined by regularity conditions, the criterion is proved and requirements (a) and (c) hold, but requirement (b) is verified only for instances of $\mathcal C_1$. On $\mathcal C_1$ all three requirements are verified, but $\mathcal C_1$ is defined through a parametric form of the truth rather than by regularity conditions alone. Either way, the answer to part (i) is complete only up to this gap.

**Theorem A′** gives the same conclusions when $\Theta = \mathbb R$ and the prior is Gaussian, under the corresponding conditions on $\eta$ and $\varepsilon$ (project note on one-parameter extensions).

### 4.4 The main truth below the class threshold: Proposition T (proved, not independently reviewed)

For the main truth $\lambda_+ = 7$, so Theorem A covers $\varepsilon > 3.5$. Condition (A3) is sufficient but not necessary: Theorem 1′ can apply to an individual instance whenever the range assumption holds and the interval iteration contracts to a point.

**Proposition T.** Let $\eta(x) = 4x + 3x^2$, $\Theta = [-2, 2]$ with the uniform prior, designs in $[-1, 1]$, and $7/3 < \varepsilon \le 7/2$. Then the conclusions of Theorem A hold with $x^* = 0$: almost surely $x_n \to 0$, $\pi_n \Rightarrow \delta_0$, and $\Delta_n \to R_g(p_0) - R_*$ for every target $g$, which is positive if and only if $\int \sigma(\varepsilon x)\,g(dx) \ne \int r\,dg$.

**Proof idea.** Write $t = 4/\varepsilon - 1$ and $b = 3/\varepsilon$, so $T(x) = -x(t + bx)$.

1. The first interval is $I_1 = [1 - 7/\varepsilon,\ m]$ with $m = (4 - \varepsilon)^2/(12\varepsilon)$. It lies in $(-2, 2)$ exactly when $\varepsilon > 7/3$, which gives the range assumption.
2. After projection, $I_2 = [-(1 - 1/\varepsilon),\ m]$.
3. On $I_2$, $\lvert T(x)\rvert \le q\lvert x\rvert$ with $q = \max\{t + t^2/4,\ 1 - 1/\varepsilon - 3/\varepsilon^2\} \le 165/196 < 1$, so the intervals shrink to $\{0\}$.

For $g = \mathrm{Unif}[-1, 1]$ the limits are $0.014386$, $0.014726$, $0.016555$ and $0.018564$ at $\varepsilon = 2.4$, $2.5$, $3$ and $3.5$, joining $0.020711$ at $\varepsilon = 4$.

**Scope.** This extends the result for **one truth function**. It does not extend the class $\mathcal C$, and it does not extend Theorem A′ on the real line. The range $\varepsilon \le 7/3$ is not covered by the current argument. The proposition was derived by the AI assistant during the verification round and checked numerically on 237 slopes; a near-continuous simulation at $\varepsilon = 3$ and $2.5$ (six histories of 5,000 steps) gives mean risk gaps of $0.0161$ and $0.0151$ against the limits $0.0166$ and $0.0147$. It has not been independently reviewed (Section 3.3).

### 4.5 Part (ii): misspecification and assumed noise

**The limit in terms of $D_{\mathrm{model}}$ (proved on $\mathcal C$).** For every $\varepsilon > \lambda_+/2$,

$$\Delta_\infty(\varepsilon) = D_g(x^*) - D_{\mathrm{model}}, \qquad D_g(\theta) = \int \mathrm{KL}\bigl(r(x)\,\Vert\, p_\theta(x)\bigr)\,g(dx),$$

where KL is the divergence between Bernoulli distributions. The same formula holds for the main truth on $7/3 < \varepsilon \le 3.5$ by Proposition T. The formula needs one further instance-level quantity, $D_g(x^*)$, the divergence of the truth from the model member at the learned threshold. It is not a bound determined by $D_{\mathrm{model}}$ alone, and none is possible: on $\mathcal C$ there are misspecified instances with $D_{\mathrm{model}} > 0$ and $\Delta_\infty = 0$.

**High assumed noise with a fixed parameter range (Proposition N1, proved).** Let $d = \varepsilon(1 + A)/2 < 1$. For every truth, target, prior, design rule and $n$,

$$\lvert \Delta_n \rvert \le \log\frac{1 + d}{1 - d}.$$

So with $\Theta$ fixed, $\Delta_n \to 0$ as $\varepsilon \to 0$, uniformly in $n$. The reason is that every model member, and with it both the learner and the benchmark, predicts close to $\tfrac12$, and both absolute risks tend to $\log 2$. **A smaller gap here does not mean better predictions**: the model class and the benchmark degrade together. The simulation in Section 3.4 shows this directly: the learner's risk is the same under two parameter ranges, and only the benchmark changes.

**The derivative (Proposition N2, proved).** The candidate gap is differentiable in $\varepsilon$, with an explicit derivative. It is nonincreasing in $\tau$ on an interval of slopes if and only if that derivative is nonnegative at every slope of the interval. The sign at a single slope does not decide this.

**Non-monotonicity for one-sided targets (Proposition N3, proved).** Let $\eta(x) = kx + cx^2$ with $k > c > 0$, let $g$ be carried by $[0, 1]$ and not be the point mass at $0$, and let $A \ge 1$ with a prior satisfying (A5). Then there is exactly one slope $\varepsilon_0 > (k + c)/2$ with $\Delta_\infty(\varepsilon_0) = 0$, and $\Delta_\infty > 0$ at every other admissible slope. The proof is analytic: $\varepsilon \mapsto \int \sigma(\varepsilon x)\,g(dx)$ is strictly increasing, lies below $\int r\,dg$ at $\varepsilon = k$ and above it as $\varepsilon \to \infty$. Hence the long-run gap is not monotone in $\tau$, and starting from $\varepsilon_0$ an increase of the assumed noise strictly increases it.

For the main truth and $g = \mathrm{Unif}[0, 1]$, the zero-gap slope is $\varepsilon_0 \approx 5.163408$, the root of $\int \sigma(\varepsilon x)\,g(dx) = \int r\,dg = 0.866863$, found by deterministic numerical root-finding. The table gives deterministic numerical evaluations of the proved formula for $\Delta_\infty$; every slope exceeds $3.5$, so each value is a limit in the sense of Theorem A.

| Slope $\varepsilon$ | $3.51$ | $4$ | $5$ | $\varepsilon_0 \approx 5.163408$ | $6$ | $8$ | $16$ |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Assumed noise $\tau = 1/\varepsilon$ | $0.285$ | $0.250$ | $0.200$ | $0.194$ | $0.167$ | $0.125$ | $0.0625$ |
| Long-run gap $\Delta_\infty$ | $0.012576$ | $0.005544$ | $0.000088$ | $0$ | $0.001894$ | $0.015642$ | $0.098059$ |

The mechanism: the learned threshold $x^*$ does not move with $\varepsilon$, but the population-optimal threshold $\theta^*(\varepsilon)$ does, and for a one-sided target it crosses $x^*$.

**Symmetric targets.** For the main truth with $g = \mathrm{Unif}[-1, 1]$, a deterministic numerical check at 400 values of $\varepsilon$ between $0.05$ and $64$ found the candidate gap nonincreasing in $\tau$. That checks 400 points; it is not a proof of monotonicity on any interval, and below $\varepsilon = 7/3$ the values are candidate values only.

**Conclusion for part (ii).** Unconditional monotonicity in the assumed noise fails within the class, and assumptions on the target population matter. In the linear class, by contrast, the limit is decreasing in $s$ (Section 4.1). A positive sufficient condition for monotonicity in the threshold class remains open.

### 4.6 Grids and tolerances (proved, settings S2 and S1)

- **Proposition C (S2).** In the main example on the finite grids (mesh $0.01$) with exact maximization, for any rule for choosing among exact maximizers, the designs eventually lie in $[-0.33, 0.25]$ and the posterior mass concentrates on $[-0.09, 0.01]$ almost surely.
- **Proposition D (S2).** In the main example on a fixed finite design grid with exact maximization, "the design is eventually constant at $0$" has probability zero. The grid version does not inherit the continuous statement $x_n \to 0$.
- **Proposition E (S1 with a tolerance).** In the main example, if the continuous rule is replaced by "the largest $x$ whose EIG is within a fixed absolute tolerance of the maximum", then from some deterministic step on every design equals $1$, and the posterior converges to $\delta_{-3/4}$. A tolerance changes the limit.

### 4.7 What simulations show (not proved)

**Responses change the next design (S3, main experiment).** The script `q15_binary_flip.py` follows 500 simulated histories. At 12 checkpoints ($t = 1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000, 2000$) it takes the current posterior and design, replaces the current response $y_t$ once by $0$ and once by $1$, and compares the next EIG design in the two branches; the run then continues with the true response. Over the $500 \times 12 = 6{,}000$ comparisons, the branch with $y_t = 1$ chose a design farther left in 4,422 cases, the same design in 1,578, and a design farther right in none. These are not 6,000 independent trajectories: the comparisons at different checkpoints share histories, and at $t = 1$ all 500 histories coincide. "No exceptions" refers to the direction of the change, with equality allowed. Unchanged designs occur mostly after $t = 100$, where the predicted shift, about $-4/(\varepsilon t)$, is smaller than the grid mesh of $0.01$.

**Flipping the first response (a separate experiment).** Forcing the first response to $0$ or $1$, with all other random numbers equal, sends the second design to $+0.92$ or $-0.92$ in the main setting. For $c = 3$ (500 pairs) the two groups of designs merge again later. In the one-parameter setting with $c = 5$, which lies outside $\mathcal C$ because $c > k$ and has two stable solutions, forcing the first response to $1$ or $0$ (300 pairs) leads to the left solution in 65.0% and 2.3% of runs within 2,000 steps.

**Two stable branches in a two-parameter model.** With truth $\sigma(6x + 5x^2)$ and model $\sigma(\beta_0 + \beta_1 x)$ (200 repetitions, 2,000 steps), each repetition was classified by whether more than half of its lower sampling locations in the final 500 steps lie exactly at $x = -1$. By this rule 42 repetitions are pinned at the boundary and 158 sample near $x \approx -0.38$. This classification concerns the final 500 steps; it does not mean that those runs sampled only at $-1$. The two groups match the two self-consistent solutions computed by hand, with excess risks $0.0994 \pm 0.0014$ (pinned; candidate $0.1007$) and $0.0215 \pm 0.0008$ (not pinned; candidate $0.0196$, still decreasing). The grouping is visible by steps 50 to 100, and from step 500 on the pinned set is the same 42 runs. Early responses influence which branch is observed; the asymptotic probabilities of the branches have not been established.

![Mean low sampling position over the last 500 steps for k = 6, c = 5: 42 runs at x = -1, 158 near x = -0.38](figures/fig5_binary2p_two_solutions_k6_c5.png)

*Figure 3. Two-parameter model, $k = 6$, $c = 5$, 200 repetitions. Each run is counted once, at the mean of its lower sampling locations over the final 500 steps.*

**An Appendix-B-style experiment.** At step 100 the population log loss of the EIG learner is $7.82$, $5.22$ and $2.13$ nats for $\varepsilon = 1$, $0.1$ and $0.01$. Random sampling reaches $0.69$ in all three, and the within-class optimum is $R_* = 0.677$. These are **absolute log losses**, not excess risks. For $\varepsilon = 1$ and $0.1$, EIG used only the two end points $x = 0$ and $x = 100$. The direction agrees with [1]; the values are not comparable with the paper's, because several settings were chosen by us.

![Population log loss by step in the Appendix-B-style experiment](figures/fig6_appB_risk_by_step.png)

*Figure 4. Appendix-B-style experiment, 1,000 repetitions per cell, 100 steps; absolute population log loss.*

### 4.8 Unsuccessful attempts and obstacles

- **A transition-time formula** for the two-parameter model was withdrawn: the simulations were 4 to 20 times slower than it predicted.
- **Small slopes at class level.** Below $\varepsilon = \lambda_+/2$ the contraction step of the proof can fail, and a stochastic-approximation analysis would need separate control of the remainder terms. This was identified but not carried out.
- **Long transients.** In the two-parameter model at $c = 3$, the excess risk at $n = 16{,}000$ had reached only about 91% of its candidate limit. Finite-horizon runs can mistake a transient for a limit.
- **Grids versus continuum.** No theorem covers the rule the code runs (S3), and Proposition E shows that implementation details can change limits.

---

## 5. Discussion and conclusions

### 5.1 What is answered

| Part of Question 15 | Answered | Not answered |
| --- | --- | --- |
| (i) Presence | A criterion on the declared class $\mathcal C$ (Theorem A), with all class requirements verified on the quadratic subclass $\mathcal C_1$; the main truth extended to $\varepsilon > 7/3$ (Proposition T) | Models with more than one learned parameter, including the paper's own examples; slopes $\varepsilon \le \lambda_+/2$ at class level, and $\varepsilon \le 7/3$ for the main truth; openness in the truth beyond $\mathcal C_1$; the rule as coded (S3) |
| (ii) Misspecification and noise | $\Delta_\infty = D_g(x^*) - D_{\mathrm{model}}$ on $\mathcal C$; a proof that monotonicity in $\tau$ fails for one-sided targets; monotone decrease in $s$ in the linear class | A positive sufficient condition for monotonicity in the threshold class |

Three wordings were corrected after checking the question text. The linear benchmark is a restricted version, not an answer to part (i). The class of Theorem A does not contain the source paper's two-parameter example. Part (ii) is half answered.

### 5.2 What we learned

- **Where the model is wrong matters more than how wrong it is.** In both proved models, the bias is decided by how the model's error interacts with where the designs settle and with the target population, not by $D_{\mathrm{model}}$ alone.
- **More assumed noise is not a reliable remedy.** With a fixed parameter range it shrinks the gap mainly by degrading the benchmark, and for one-sided targets it can increase the long-run gap.
- **AI made exploration and computation fast**, producing a proof manuscript, a code package and a research record within days. It was weakest at judging the scope of its own claims. Each of the checks in Section 3.3 caught something the others missed; none of them, alone or together, amounts to full verification.

### 5.3 Limitations

The theorems concern one learned parameter with a fixed slope, exact EIG maximization on a continuum, and log loss. Several supporting lemmas have been checked only by AI reviewer agents of the same model family as the author. Seven smaller gaps have proposed fixes that are not yet applied. The simulations are finite-horizon, use grids and a tie tolerance, and use settings we chose.

### 5.4 Future directions

- **Small slopes.** Below the class threshold, the existence of the limit is open. Stochastic-approximation methods for adaptive designs, in the line of Lai and Robbins [16], are a natural starting point, but the remainder terms of the EIG localization would have to be controlled.
- **Several stable points.** When several self-consistent points exist, non-convergence results such as Pemantle's [17] can rule out unstable points as limits. They do not by themselves give the probability of ending at each stable point, which is what the two-parameter simulations raise.
- **The paper's own examples.** The two-parameter logistic model, where slope and threshold are learned together, is where our proof stops and where the question matters most.
- **Part (ii) and implementation.** A sufficient condition for monotonicity in the assumed noise that involves the target population; theory for grid rules with tolerances; finite-sample rates.

### 5.5 Takeaways

- **Proved:** for one learned threshold under a wrong logistic model, on the class $\mathcal C$, exact EIG design converges to the truth's 50/50 point, and the bias persists exactly when the model centred there misjudges the population-average response probability.
- **Found:** for one-sided targets, assuming more noise can increase the long-run gap; richer models show path dependence in simulation.
- **Learned:** separating the author of a proof from its reviewers caught errors that self-checks missed, but it did not replace a full human audit, which this project has not completed.

---

## References

1. S. J. Sloman, D. M. Oppenheimer, S. B. Broomell and C. R. Shalizi. Characterizing the robustness of Bayesian adaptive experimental designs to active learning bias. arXiv:2205.13698v2, 2022.
2. S. Farquhar, Y. Gal and T. Rainforth. On statistical bias in active learning: how and when to fix it. *International Conference on Learning Representations (ICLR)*, 2021. arXiv:2101.11665.
3. M. Sugiyama. Active learning in approximately linear regression based on conditional expectation of generalization error. *Journal of Machine Learning Research* 7 (2006), 141–166.
4. F. R. Bach. Active learning for misspecified generalized linear models. *Advances in Neural Information Processing Systems* 19 (2006), 65–72.
5. R. Tang, S. J. Sloman and S. Kaski. Representative, informative, and de-amplifying: requirements for robust Bayesian active learning under model misspecification. *Proceedings of AISTATS 2026*, PMLR 300, 3016–3024. arXiv:2506.07805.
6. H. P. Wynn. The sequential generation of D-optimum experimental designs. *Annals of Mathematical Statistics* 41(5) (1970), 1655–1664.
7. J. Kiefer and J. Wolfowitz. The equivalence of two extremum problems. *Canadian Journal of Mathematics* 12 (1960), 363–366.
8. P. G. Guest. The spacing of observations in polynomial regression. *Annals of Mathematical Statistics* 29(1) (1958), 294–299.
9. P. G. Hoel. Efficiency problems in polynomial estimation. *Annals of Mathematical Statistics* 29(4) (1958), 1134–1145.
10. Z. Ying and C. F. J. Wu. An asymptotic theory of sequential designs based on maximum likelihood recursions. *Statistica Sinica* 7(1) (1997), 75–91.
11. F. Freise, N. Gaffke and R. Schwabe. Convergence of least squares estimators in the adaptive Wynn algorithm for some classes of nonlinear regression models. *Metrika* 84(6) (2021), 851–874.
12. W. Hoeffding. Probability inequalities for sums of bounded random variables. *Journal of the American Statistical Association* 58 (1963), 13–30.
13. K. Azuma. Weighted sums of certain dependent random variables. *Tôhoku Mathematical Journal* 19 (1967), 357–367.
14. M. Raginsky and I. Sason. *Concentration of Measure Inequalities in Information Theory, Communications and Coding*, 2nd ed. Foundations and Trends in Communications and Information Theory, 2014. arXiv:1212.4663.
15. R. Durrett. *Probability: Theory and Examples*, 5th ed. Cambridge University Press, 2019.
16. T. L. Lai and H. Robbins. Adaptive design and stochastic approximation. *Annals of Statistics* 7(6) (1979), 1196–1221.
17. R. Pemantle. Nonconvergence to unstable points in urn models and stochastic approximations. *Annals of Probability* 18(2) (1990), 698–712.

**Project materials.** The proof manuscript (`proof/Q15_convergence_proof.pdf`), the research record, the verification ledger and the code package are in the project archive `Q15_research_project_EN`.
