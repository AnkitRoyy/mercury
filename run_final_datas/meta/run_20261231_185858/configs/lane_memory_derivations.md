# Controller-Guided Lane Memory: Mathematical Formulation & Derivations

> Working derivation for `ugv-dtu/mercury` (branch `mppi`, robot **Ashwini**).
> Replaces the earlier heuristic lifetime formula ($1 + 4 \cdot I \cdot c$) with a probabilistic state model and an exact information-theoretic influence measure over MPPI rollouts.

---

## Key Insight

Painted road markings do not vanish as time passes; what degrades is the robot's **knowledge** of (1) whether a detected marking is actually paint on the road, and (2) where that marking sits relative to the robot's drifting pose estimate.

Instead of an arbitrary countdown timer, each lane segment $j$ carries two state variables—**existence probability** $p_j$ and **lateral position uncertainty** $\sigma_j$—paired with an MPPI **counterfactual influence** measure $D$ (including hypothetical future obstacles $D_{\text{future}}$) to decide what to keep under uncertainty and compute/safety limits.

---

## 1. Existence Probability $p_j$ (Bayesian Binary Log-Odds Filter)

### Assumptions
1. For a stored lane segment $j$ at `odom`-frame location $\mathbf{x}_j$, there is a static binary latent state $E_j \in \{0, 1\}$, where $E_j = 1$ means a real painted marking exists at $\mathbf{x}_j$ and $E_j = 0$ means no marking exists (e.g., transient glare or detector false positive).
2. Given $E_j$, per-frame observations $z_1, z_2, \dots, z_t$ are conditionally independent.
3. Let $\mathcal{V}_t$ denote the camera's **clear-visibility ground mask** at frame $t$ (pixels inside the camera FOV that are not saturated by glare or occluded by obstacles).

### Derivation
By Bayes' rule, the posterior odds of $E_j = 1$ after observation $z_t$ are:
$$\frac{P(E_j = 1 \mid z_{1:t})}{P(E_j = 0 \mid z_{1:t})} = \frac{P(z_t \mid E_j = 1)}{P(z_t \mid E_j = 0)} \cdot \frac{P(E_j = 1 \mid z_{1:t-1})}{P(E_j = 0 \mid z_{1:t-1})}.$$

Defining the log-odds $\ell_{j,t} \triangleq \ln \frac{p_{j,t}}{1 - p_{j,t}}$ where $p_{j,t} = P(E_j = 1 \mid z_{1:t})$, taking the natural logarithm yields an additive update:
$$\ell_{j,t} = \ell_{j,t-1} + \ln \frac{P(z_t \mid E_j = 1)}{P(z_t \mid E_j = 0)}, \qquad p_{j,t} = \frac{1}{1 + e^{-\ell_{j,t}}}.$$

Three update cases arise at frame $t$:
- **Visible & detected ($j \in \mathcal{V}_t$, `OBSERVED`):** $P(z_t \mid E_j = 1) > P(z_t \mid E_j = 0)$, so the log-likelihood ratio is positive and $p_{j,t}$ increases.
- **Visible & not detected ($j \in \mathcal{V}_t$, clear road with no paint):** $P(z_t \mid E_j = 1) < P(z_t \mid E_j = 0)$, so the log-likelihood ratio is negative and $p_{j,t}$ decreases (clearing false positives quickly).
- **Not visible ($j \notin \mathcal{V}_t$, outside FOV, occluded, or glare-saturated):** observations carry no information about $E_j$, i.e., $P(z_t \mid E_j = 1) = P(z_t \mid E_j = 0)$, so the update term is $\ln(1) = 0$ and $p_{j,t} = p_{j,t-1}$.

### Implementation & Calibration Notes (`mercury`)
- Clamp $\ell_{j,t} \in [\ell_{\min}, \ell_{\max}]$ so segments can recover if conditions change.
- Extrapolated (`EXTRAPOLATED`) and coasted (`COASTED`) points from `lane_tracker_core.py` must **not** trigger a positive observation update.
- Because `lane_tracker_core.py` emits raw ONNX softmax scores (`res[:, :, 3]`), map raw confidence to the empirical log-likelihood ratio $\ln\frac{P(z \mid E=1)}{P(z \mid E=0)}$ using recorded hardware/simulation calibration bags rather than plugging raw softmax values directly as probabilities.

---

## 2. Position Uncertainty $\sigma_j$ (Odometry-Drift Variance)

### Assumptions
1. Segment $j$'s lateral coordinate along its outward lane normal $\hat{\mathbf{n}}_j$ (in the smooth `odom` frame) is modeled as $L_j \mid (E_j = 1) \sim \mathcal{N}(\mu_j, \sigma_j^2)$.
2. At the moment of an `OBSERVED` detection ($d = 0$), projection error (pixel discretization, pitch/roll vibration, homography) gives initial variance $\sigma_0^2$.
3. As the robot travels path length $d$ after segment $j$ leaves view, independent zero-mean odometry/EKF drift accumulates lateral variance $f(d)$ ($f(0) = 0$, monotonically non-decreasing in $d$).

### Equation
By independence of initial camera error and subsequent odometry drift:
$$\sigma_j^2(d) = \sigma_0^2 + f(d).$$

### Calibration on Ashwini
- For pure translational random-walk drift, $f(d) \approx \alpha d$; if uncalibrated heading bias dominates (especially without wheel encoders), $f(d) \approx \alpha_1 d + \alpha_2 d^2$.
- Measure $f(d)$ empirically on Ashwini (comparing `odom` against `/ground_truth/odom` in Gazebo and tape/overhead markers on the real track) at the test speed.

---

## 3. Probabilistic Crossing Risk $P_{\text{cross}}$

### Geometry
For rollout step $t$ and robot footprint edge/corner $k$ on trajectory $i$, let $e$ be the signed coordinate of the robot edge projected onto the outward normal $\hat{\mathbf{n}}_j$ of segment $j$ (measured toward/past the lane line: $e < \mu$ is inside the drivable lane; $e > \mu$ is beyond the remembered line mean $\mu$).

### Derivation
A physical lane crossing occurs at $(e, j)$ if and only if **both**:
1. The line is real ($E_j = 1$), and
2. The true line position $L_j$ lies inside/behind the robot's edge ($L_j \le e$).

Assuming $L_j \mid (E_j = 1) \sim \mathcal{N}(\mu, \sigma^2)$ and applying the definition of conditional probability:
$$P_{\text{cross}} = P(E_j = 1 \;\land\; L_j \le e) = P(E_j = 1)\, P(L_j \le e \mid E_j = 1)$$
$$P_{\text{cross}} = p \int_{-\infty}^{e} \frac{1}{\sqrt{2\pi}\,\sigma} \exp\!\left(-\frac{(x - \mu)^2}{2\sigma^2}\right) dx = p \, \Phi\!\left(\frac{e - \mu}{\sigma}\right),$$
where $\Phi(z) = \frac{1}{2}\left[1 + \operatorname{erf}\!\left(\frac{z}{\sqrt{2}}\right)\right]$ is the standard normal CDF.

### Numerical Sanity Check
Suppose the robot edge is $0.20\text{ m}$ inside the remembered lane ($e - \mu = -0.20\text{ m}$) and $p = 1$:
- Tight localization ($\sigma = 0.05\text{ m}$): $z = -4.0 \implies P_{\text{cross}} = \Phi(-4) \approx 3.17 \times 10^{-5} \approx 0\%$.
- Drifted localization ($\sigma = 0.20\text{ m}$): $z = -1.0 \implies P_{\text{cross}} = \Phi(-1) \approx 0.1587 \approx 15.9\%$.

### Rollout Penalty & Asymptotic Caveat
- MPPI penalizes trajectory $i$ by its peak crossing risk across steps and segments: $\max_{t, j} P_{\text{cross}, i}(t, j)$ (or an equivalent survival-product form).
- **Important edge case ($\sigma \to \infty$):** For any interior point $e < \mu$, $\lim_{\sigma \to \infty} \Phi((e - \mu)/\sigma) = \Phi(0) = 0.5$. Thus an unpruned old segment with $p \approx 1$ and unbounded $\sigma$ will asymptotically assign up to $0.5\,p$ crossing risk across the entire lane interior, which can block the corridor unless segments are pruned/gated by a $\sigma_{\max}$ cap or by the keep value in Section 5.

---

## 4. Counterfactual MPPI Influence ($D$) & Control-Change Bound

### Setup
MPPI samples $N$ control sequences $\{\mathbf{a}_{i, 0:T-1}\}_{i=1}^{N}$, evaluates total trajectory costs $S_i$ under the full costmap (including all remembered lane groups), and computes importance weights with temperature $\lambda > 0$:
$$w_i = \frac{\exp(-S_i / \lambda)}{Z}, \qquad Z = \sum_{n=1}^{N} \exp(-S_n / \lambda), \qquad \mathbf{u}_t = \sum_{i=1}^{N} w_i \mathbf{a}_{i,t}.$$

Now consider removing a lane group $g$ (e.g., left lane, right lane, or a 1 m block) while keeping the **same** $N$ sampled trajectories. Let $S_i^{-g}$ be trajectory $i$'s cost without group $g$, and define the per-trajectory cost difference:
$$\Delta_i \triangleq S_i - S_i^{-g} \quad (\text{cost with } g - \text{cost without } g).$$

### Derivation of $D = \mathrm{KL}(w \,\|\, w^{-g})$
With $S_i^{-g} = S_i - \Delta_i$, the counterfactual MPPI weights $w_i^{-g}$ satisfy:
$$w_i^{-g} = \frac{\exp(-S_i^{-g} / \lambda)}{Z^{-g}} = \frac{\exp(-S_i / \lambda)\exp(\Delta_i / \lambda)}{Z^{-g}} = w_i \cdot \frac{Z}{Z^{-g}} e^{\Delta_i / \lambda},$$
where $Z^{-g} = \sum_{n=1}^{N} \exp(-S_n^{-g} / \lambda)$. Since $\sum_{i=1}^{N} w_i^{-g} = 1$:
$$1 = \frac{Z}{Z^{-g}} \sum_{i=1}^{N} w_i e^{\Delta_i / \lambda} = \frac{Z}{Z^{-g}} \, \mathbb{E}_w\!\left[e^{\Delta / \lambda}\right] \implies \frac{Z^{-g}}{Z} = \mathbb{E}_w\!\left[e^{\Delta / \lambda}\right].$$

Substituting into the Kullback–Leibler divergence $\mathrm{KL}(w \,\|\, w^{-g})$:
$$D \triangleq \mathrm{KL}(w \,\|\, w^{-g}) = \sum_{i=1}^{N} w_i \ln \frac{w_i}{w_i^{-g}} = \sum_{i=1}^{N} w_i \ln \left( \frac{Z^{-g}}{Z} e^{-\Delta_i / \lambda} \right)$$
$$= \sum_{i=1}^{N} w_i \left( \ln \mathbb{E}_w\!\left[e^{\Delta / \lambda}\right] - \frac{\Delta_i}{\lambda} \right) = \ln \mathbb{E}_w\!\left[e^{\Delta / \lambda}\right] - \frac{\mathbb{E}_w[\Delta]}{\lambda}.$$

By Jensen's inequality on the convex function $x \mapsto e^x$, $\ln \mathbb{E}_w[e^{\Delta/\lambda}] \ge \mathbb{E}_w[\Delta/\lambda]$, so $D \ge 0$ always, with $D = 0$ iff $\Delta_i$ is constant across all rollouts with $w_i > 0$.

**Log-sum-exp form (for numerical stability in C++):**
Let $m = \max_{i:\, w_i > 0} (\Delta_i / \lambda)$. Then:
$$D = m + \ln\!\left(\sum_{i=1}^{N} w_i e^{(\Delta_i / \lambda) - m}\right) - \frac{1}{\lambda}\sum_{i=1}^{N} w_i \Delta_i.$$

### Derivation of the Control-Change Bound (Pinsker's Inequality)
Consider any scalar control component $a_{i,t} \in [u_{\min}, u_{\max}]$ (e.g., $v_x$ or $\omega_z$) with $u_{\text{range}} = u_{\max} - u_{\min}$ and midpoint $\bar{u} = \frac{u_{\min} + u_{\max}}{2}$, so $|a_{i,t} - \bar{u}| \le \frac{u_{\text{range}}}{2}$ for every rollout $i$.

Let $u_t = \sum_{i=1}^{N} w_i a_{i,t}$ and $u_t^{-g} = \sum_{i=1}^{N} w_i^{-g} a_{i,t}$. Because $\sum_{i=1}^{N}(w_i - w_i^{-g}) = 1 - 1 = 0$, subtracting the constant $\bar{u}$ does not change the difference:
$$|u_t - u_t^{-g}| = \left|\sum_{i=1}^{N} (w_i - w_i^{-g}) a_{i,t}\right| = \left|\sum_{i=1}^{N} (w_i - w_i^{-g})(a_{i,t} - \bar{u})\right| \le \sum_{i=1}^{N} |w_i - w_i^{-g}| \cdot |a_{i,t} - \bar{u}| \le \frac{u_{\text{range}}}{2} \|w - w^{-g}\|_1.$$

By **Pinsker's inequality**, for any two probability distributions $w, w^{-g}$:
$$\|w - w^{-g}\|_1 = 2\,\mathrm{TV}(w, w^{-g}) \le \sqrt{2\,\mathrm{KL}(w \,\|\, w^{-g})} = \sqrt{2D}.$$

Combining the two inequalities gives the exact worst-case bound at **every** prediction step $t \in \{0, \dots, T-1\}$:
$$|u_t - u_t^{-g}| \le \frac{u_{\text{range}}}{2}\sqrt{2D}.$$

### Practical MPPI Caveats (`mercury` / Nav2)
1. **Re-scoring $\Delta_i$:** Nav2's `CostCritic` short-circuits on the first lethal collision, so $\Delta_i$ cannot simply subtract a cached cell penalty; trajectories colliding with $g$ must be re-scored along their full horizon without $g$.
2. **Post-critic `gamma` term:** Nav2 MPPI adds a quadratic control-effort cost (scaled by `gamma`) in `updateControlSequence` after critics run. Inside `LaneInfluenceCritic`, either include an estimate of that term (using the batch mean of `state.cvx`, `state.cwz`) in $S_i$ or report the discrepancy against exact replay (validation check A/B).
3. **Path-dependent critics:** Critics that score alignment to the global plan (`PathAlignCritic`, `PathFollowCritic`, `PathAngleCritic`) stay fixed during counterfactual re-scoring, making $D$ an approximation over the horizon.

---

## 5. Prospective Influence ("What-If Obstacle" $D_{\text{future}}$) & Keep Value

### Motivation (Scenario T2)
On an unobstructed straight road, almost all high-weight MPPI rollouts follow the lane center far from the lane boundaries, giving $\Delta_i \approx 0$ on high-weight paths and hence $D_{\text{now}} \approx 0$. If a right-side segment exits the camera view and is discarded because $D_{\text{now}}$ is small, a subsequent obstacle appearing on the left can cause MPPI to steer right across the forgotten lane line.

### Formulation
Define a finite set of $M$ hypothetical future obstacle perturbations $\{\mathcal{O}_k\}_{k=1}^{M}$ placed along the lookahead corridor (for example, blocking the left or right portion of the drivable lane at several forward distances $s_k$).

For each hypothetical obstacle $k$, let $C_i^{\text{obs}}(k) \ge 0$ be the additional obstacle/collision cost incurred by trajectory $i$ under $\mathcal{O}_k$, giving perturbed cost and weights:
$$S_i^{(k)} = S_i + C_i^{\text{obs}}(k), \qquad w_i^{(k)} = \frac{\exp(-S_i^{(k)} / \lambda)}{\sum_{n=1}^{N} \exp(-S_n^{(k)} / \lambda)}.$$

Evaluating the counterfactual KL divergence of removing lane group $g$ *conditioned on obstacle scenario $k$* reuses the **same** $\Delta_i$ and the **same** $N$ sampled rollouts:
$$D^{(k)}(g) = \ln \mathbb{E}_{w^{(k)}}\!\left[e^{\Delta / \lambda}\right] - \frac{\mathbb{E}_{w^{(k)}}[\Delta]}{\lambda}.$$

Define the worst-case prospective influence and the segment keep value:
$$D_{\text{future}}(g) = \max_{k \in \{1, \dots, M\}} D^{(k)}(g),$$
$$\text{keep\_value}(j) = p_j \cdot \max\!\Big(D_{\text{now}}\big(g(j)\big),\; D_{\text{future}}\big(g(j)\big)\Big).$$

### Interpretation & Key Research Test
- **High $p_j$, needed now ($D_{\text{now}}$ high):** kept.
- **High $p_j$, safe now but critical under contingency $k$ ($D_{\text{future}}$ high):** kept (solves T2).
- **Low $p_j$ (camera clearly saw no paint):** $\text{keep\_value}(j)$ drops rapidly even if $D$ is high (solves T5 false-line recovery).
- **Primary ablation for the paper:** Test whether `Parts 1–3 + keep_value` (with $D_{\text{future}}$) outperforms:
  1. `Parts 1–3` alone (keeping every segment indefinitely, subject to $\sigma$ growth), and
  2. `Parts 1–3 + D_now` (without hypothetical obstacles),
  particularly under memory/compute segment caps, high-$\sigma$ corridor inflation, and scenarios T2 and T5.
