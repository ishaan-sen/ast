"""
model1_core.py
==============
The Bayesian latent (state-space) model behind Model 1.

It follows the general form

    state equation:        x_t = f(x_{t-1}, theta) + eta_t,   eta_t ~ N(0, Q_t)
    observation equation:  y_t = g(x_t, theta)     + eps_t,   eps_t ~ N(0, R_t)
    parameter prior:       theta ~ pi(theta)

where, for Model 1,

    t      = Florida's games in date order
    x_t    = Florida's strength going into game t, in points vs. an average FBS team
    y_t    = Florida's margin in game t (Florida points minus opponent points)
    theta  = (rho, tau, q, mu_F, k, h, sigma)

    f:  within a season     x_t = x_{t-1}                              Q_t = q^2
        new season          x_t = mu_F + rho * (x_{t-1} - mu_F)        Q_t = tau^2
    g:  y_t = x_t - k * (opponent's previous-season SP+) + h * site_t,  R_t = sigma^2

f and g are linear in x, so the Kalman filter gives the exact posterior of the
latent strength for any fixed theta. The parameters theta are learned by MCMC
(random-walk Metropolis), using the Kalman filter's marginal likelihood.
If a later model makes f or g nonlinear, only the functions in section 1 need
to change; the filter below is written in extended-Kalman form (it uses the
slopes df/dx and dg/dx), which reduces to the exact Kalman filter here.
"""

import math
import numpy as np

PARAM_NAMES = ["rho", "tau", "q", "mu_F", "k", "h", "sigma"]

PARAM_LABELS = {
    "rho": "rho: season-to-season carryover",
    "tau": "tau: offseason change (points)",
    "q": "q: game-to-game drift (points)",
    "mu_F": "mu_F: Florida long-run level (points)",
    "k": "k: weight on opponent's prior SP+",
    "h": "h: home edge (points)",
    "sigma": "sigma: game noise (points)",
}

# ---------------------------------------------------------------------------
# 0. Prior pi(theta)  -- edit these to change the hyperpriors
# ---------------------------------------------------------------------------
# Values come from the checks on all FBS teams' SP+ ratings (1992-2025):
# year-to-year correlation about 0.78, offseason change about 8.7 points,
# opponent previous-season SP+ shrinks by about 0.78, Vegas home edge about 2.8.
PRIORS = {
    "rho":   ("beta", 12.0, 4.0),        # mean 0.75, sd 0.10
    "tau":   ("normal+", 8.7, 3.0),      # truncated at 0
    "q":     ("halfnormal", 3.0),        # small drift during a season
    "mu_F":  ("normal", 10.0, 10.0),     # wide: Florida's long-run level
    "k":     ("normal", 0.78, 0.10),
    "h":     ("normal", 2.8, 1.0),
    "sigma": ("halfnormal", 20.0),
}

# How each parameter maps to an unconstrained value for the sampler
TRANSFORM = {"rho": "logit", "tau": "log", "q": "log", "sigma": "log",
             "mu_F": "none", "k": "none", "h": "none"}

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)


def norm_cdf(z):
    """Standard normal CDF for numbers or numpy arrays."""
    z = np.asarray(z, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(z / math.sqrt(2.0)))


def log_prior_one(value, spec):
    kind = spec[0]
    if kind == "normal":
        m, s = spec[1], spec[2]
        return -0.5 * ((value - m) / s) ** 2 - math.log(s) - LOG_SQRT_2PI
    if kind == "halfnormal":
        if value <= 0:
            return -math.inf
        s = spec[1]
        return math.log(2.0) - 0.5 * (value / s) ** 2 - math.log(s) - LOG_SQRT_2PI
    if kind == "normal+":
        if value <= 0:
            return -math.inf
        m, s = spec[1], spec[2]
        mass = 1.0 - 0.5 * (1.0 + math.erf((-m / s) / math.sqrt(2.0)))
        return -0.5 * ((value - m) / s) ** 2 - math.log(s) - LOG_SQRT_2PI - math.log(mass)
    if kind == "beta":
        if not 0 < value < 1:
            return -math.inf
        a, b = spec[1], spec[2]
        log_beta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
        return (a - 1) * math.log(value) + (b - 1) * math.log(1 - value) - log_beta
    raise ValueError(f"unknown prior type {kind}")


def log_prior(theta: dict) -> float:
    return sum(log_prior_one(theta[p], PRIORS[p]) for p in PARAM_NAMES)


def prior_pdf(name, grid):
    """Prior density on a grid (for plotting)."""
    return np.exp([log_prior_one(v, PRIORS[name]) for v in grid])


# ---------------------------------------------------------------------------
# 1. The state-space functions f, Q, g, R
# ---------------------------------------------------------------------------
def state_transition_f(x, theta, new_season):
    """Mean of x_t given x_{t-1}, and the slope df/dx."""
    if new_season:
        return theta["mu_F"] + theta["rho"] * (x - theta["mu_F"]), theta["rho"]
    return x, 1.0


def process_noise_Q(theta, new_season):
    """Variance of eta_t."""
    return theta["tau"] ** 2 if new_season else theta["q"] ** 2


def observation_g(x, theta, opp_sp, site):
    """Expected margin given Florida's strength x, and the slope dg/dx."""
    return x - theta["k"] * opp_sp + theta["h"] * site, 1.0


def observation_noise_R(theta):
    """Variance of eps_t."""
    return theta["sigma"] ** 2


# ---------------------------------------------------------------------------
# 2. Kalman filter: exact posterior of x for a fixed theta
# ---------------------------------------------------------------------------
def kalman_filter(theta, data, collect=False):
    """Run the filter over every completed game.

    Returns the log likelihood of the games marked data["fit"], and (if
    collect=True) the one-step-ahead predictions and filtered states for
    every game. The last filtered state is the starting point for forecasts.
    """
    x, P = data["start_strength"], 0.0
    loglik = 0.0
    n = len(data["margin"])
    if collect:
        out = {k: np.empty(n) for k in ("pred_mean", "pred_var", "x_prior", "P_prior", "x_post", "P_post")}

    for t in range(n):
        new = data["new_season"][t]
        # predict the state (state equation)
        fx, Fx = state_transition_f(x, theta, new)
        x_prior, P_prior = fx, Fx * Fx * P + process_noise_Q(theta, new)
        # predict the observation (observation equation)
        gx, Gx = observation_g(x_prior, theta, data["opp_sp"][t], data["site"][t])
        S = Gx * Gx * P_prior + observation_noise_R(theta)
        resid = data["margin"][t] - gx
        if data["fit"][t]:
            loglik += -0.5 * (math.log(2 * math.pi * S) + resid * resid / S)
        # update with the observed margin
        K = P_prior * Gx / S
        x, P = x_prior + K * resid, (1 - K * Gx) * P_prior
        if collect:
            out["pred_mean"][t], out["pred_var"][t] = gx, S
            out["x_prior"][t], out["P_prior"][t] = x_prior, P_prior
            out["x_post"][t], out["P_post"][t] = x, P

    if collect:
        out["x_last"], out["P_last"] = x, P
        return loglik, out
    return loglik


# ---------------------------------------------------------------------------
# 3. Posterior of theta: p(theta | y) proportional to p(y | theta) * pi(theta)
# ---------------------------------------------------------------------------
def to_theta(u):
    theta = {}
    for i, p in enumerate(PARAM_NAMES):
        tr = TRANSFORM[p]
        theta[p] = 1 / (1 + math.exp(-u[i])) if tr == "logit" else math.exp(u[i]) if tr == "log" else u[i]
    return theta


def to_unconstrained(theta):
    u = []
    for p in PARAM_NAMES:
        tr, v = TRANSFORM[p], theta[p]
        u.append(math.log(v / (1 - v)) if tr == "logit" else math.log(v) if tr == "log" else v)
    return np.array(u)


def log_jacobian(u, theta):
    total = 0.0
    for i, p in enumerate(PARAM_NAMES):
        if TRANSFORM[p] == "logit":
            total += math.log(theta[p] * (1 - theta[p]))
        elif TRANSFORM[p] == "log":
            total += u[i]
    return total


def log_posterior(u, data):
    try:
        theta = to_theta(u)
    except OverflowError:
        return -math.inf
    lp = log_prior(theta)
    if not math.isfinite(lp):
        return -math.inf
    return kalman_filter(theta, data) + lp + log_jacobian(u, theta)


def prior_center():
    """A sensible starting point: the center of each prior."""
    start = {}
    for p, spec in PRIORS.items():
        kind = spec[0]
        start[p] = (spec[1] / (spec[1] + spec[2]) if kind == "beta"
                    else spec[1] * 0.8 if kind == "halfnormal" else spec[1])
    return start


# Starting proposal step sizes on the unconstrained scale (adapted during burn-in)
INIT_STEP = {"rho": 0.3, "tau": 0.3, "q": 0.5, "mu_F": 3.0, "k": 0.05, "h": 0.7, "sigma": 0.05}


def _random_start(base, data, rng):
    """Jitter the starting point until the posterior is finite."""
    while True:
        u = base + rng.normal(0, 0.1, len(base))
        lp = log_posterior(u, data)
        if math.isfinite(lp):
            return u, lp


def run_mcmc(data, n_chains=4, n_burn=3000, n_keep=3000, thin=3, seed=1, progress=print):
    """Adaptive random-walk Metropolis on the unconstrained parameters.

    During burn-in, the proposal covariance is learned from the chain's own
    history and its scale is tuned toward a 23% acceptance rate (adaptive
    Metropolis, Haario et al. 2001). Nothing adapts after burn-in.
    Returns draws with shape (n_chains, n_keep // thin, n_params) and the
    acceptance rate of each chain after burn-in.
    """
    rng = np.random.default_rng(seed)
    d = len(PARAM_NAMES)
    base = to_unconstrained(prior_center())
    n_save = n_keep // thin
    draws = np.empty((n_chains, n_save, d))
    accept_rates = []

    for c in range(n_chains):
        u, lp = _random_start(base, data, rng)
        cov = np.diag([INIT_STEP[p] ** 2 for p in PARAM_NAMES])
        scale = 1.0
        history, recent, accepted, kept = [], [], 0, 0
        for it in range(n_burn + n_keep):
            prop = rng.multivariate_normal(u, scale * cov)
            lp_prop = log_posterior(prop, data)
            ok = math.log(rng.random()) < lp_prop - lp
            if ok:
                u, lp = prop, lp_prop
            if it < n_burn:                                   # adapt during burn-in only
                history.append(u.copy())
                recent.append(ok)
                if len(recent) == 100:
                    scale *= math.exp(np.mean(recent) - 0.234)
                    recent = []
                if it >= 500 and (it + 1) % 250 == 0:
                    emp = np.cov(np.array(history[len(history) // 2:]).T)
                    cov = (2.38 ** 2 / d) * emp + np.eye(d) * 1e-8
                    scale = 1.0
            else:
                accepted += ok
                if (it - n_burn) % thin == 0 and kept < n_save:
                    th = to_theta(u)
                    draws[c, kept] = [th[p] for p in PARAM_NAMES]
                    kept += 1
        accept_rates.append(accepted / n_keep)
        progress(f"    chain {c + 1}/{n_chains} done (acceptance {accepted / n_keep:.0%})")
    return draws, accept_rates


def split_rhat(chains):
    """Split R-hat for one parameter; chains has shape (n_chains, n_draws).
    Values near 1.00 (below about 1.01-1.05) mean the chains agree."""
    n = chains.shape[1] // 2
    seqs = np.concatenate([chains[:, :n], chains[:, n:2 * n]])
    W = seqs.var(axis=1, ddof=1).mean()
    B = n * seqs.mean(axis=1).var(ddof=1)
    var_hat = (n - 1) / n * W + B / n
    return float(np.sqrt(var_hat / W))


def draws_to_thetas(draws, n_max, seed=1):
    """Pool the chains and pick up to n_max evenly spaced draws as dicts."""
    flat = draws.reshape(-1, draws.shape[-1])
    idx = np.linspace(0, len(flat) - 1, min(n_max, len(flat))).astype(int)
    return [dict(zip(PARAM_NAMES, flat[i])) for i in idx]


# ---------------------------------------------------------------------------
# 4. Predictions
# ---------------------------------------------------------------------------
def filter_all_draws(thetas, data):
    """Run the Kalman filter for each parameter draw.

    Gives, for every completed game, the one-step-ahead predicted margin
    (mean and variance) made BEFORE the game was played, plus the filtered
    strength after it. Step 1 of the win-probability calculation.
    """
    S, n = len(thetas), len(data["margin"])
    res = {k: np.empty((S, n)) for k in ("pred_mean", "pred_var", "x_post", "P_post")}
    res["x_last"], res["P_last"] = np.empty(S), np.empty(S)
    for s, th in enumerate(thetas):
        _, out = kalman_filter(th, data, collect=True)
        for k in ("pred_mean", "pred_var", "x_post", "P_post"):
            res[k][s] = out[k]
        res["x_last"][s], res["P_last"][s] = out["x_last"], out["P_last"]
    return res


def forecast_upcoming(thetas, filtered, upcoming):
    """Win probability for games not yet played.

    For each parameter draw s:
      step 1  start from the filtered strength after the last completed game
      step 2  push the state forward:   x_{T+1} = f(x_T, theta) + eta
      step 3  predict the margin:       y_{T+1} = g(x_{T+1}, theta) + eps
      step 4  P_s(win) = Phi( mean / sd ) of that predicted margin
    The final win probability averages P_s over all draws. Games further
    ahead carry more uncertainty because their earlier results are unknown.
    """
    S, m = len(thetas), len(upcoming["opp_sp"])
    mean, var = np.empty((S, m)), np.empty((S, m))
    for s, th in enumerate(thetas):
        x, P = filtered["x_last"][s], filtered["P_last"][s]
        for j in range(m):
            new = upcoming["new_season"][j]
            fx, Fx = state_transition_f(x, th, new)                           # step 2
            x, P = fx, Fx * Fx * P + process_noise_Q(th, new)
            gx, Gx = observation_g(x, th, upcoming["opp_sp"][j], upcoming["site"][j])  # step 3
            mean[s, j], var[s, j] = gx, Gx * Gx * P + observation_noise_R(th)
    p_win = norm_cdf(mean / np.sqrt(var))                                     # step 4
    return {"mean": mean, "var": var, "p_win_draws": p_win, "p_win": p_win.mean(axis=0)}
