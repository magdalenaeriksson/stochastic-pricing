"""
Parameter calibration routines for stochastic price models.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp
from src.utils import realized_variance

def calibrate_gbm(prices:np.ndarray, dt:float):
    prices      = np.asarray(prices)
    log_returns = np.diff(np.log(prices))

    sigma_hat   = np.std(log_returns, ddof=1) / np.sqrt(dt)
    mu_hat      = np.mean(log_returns) / dt + 0.5 * sigma_hat**2

    return mu_hat, sigma_hat

def calibrate_ou(X:np.ndarray, dt:float):
    X = np.asarray(X)
    X_t, X_next = X[:-1], X[1:]

    # estimate alpha and beta using OLS
    # bias=True/ddof=0 means division by 1/N
    # bias=False/ddof=1 means division by 1/(N-1) 
    beta  = np.cov(X_t, X_next, ddof=0)[0,1] / np.var(X_t)
    alpha = np.mean(X_next) - beta * np.mean(X_t)

    # compute residuals (errors)
    res = X_next - (alpha + beta * X_t)

    # convert discrete OLS parameters into continuous model parameters theta, mu and sigma
    theta_hat = (1 - beta) / dt
    mu_hat    = alpha / (theta_hat * dt)
    sigma_hat = np.std(res, ddof=1) / np.sqrt(dt)

    return theta_hat, mu_hat, sigma_hat

def fit_variance_to_ou(v_t:np.ndarray, dt:float):
    v_t = np.asarray(v_t)
    v_t_prev, v_next = v_t[:-1], v_t[1:]

    # linear regression: v_next = alpha + beta * v_t_prev + residual
    beta  = np.cov(v_t_prev, v_next, bias=True)[0,1] / np.var(v_t_prev)
    alpha = np.mean(v_next) - beta * np.mean(v_t_prev)

    # residual
    res = v_next - (alpha + beta * v_t_prev) # shocks to the variance process, used to compute correlation
    # Var(res) = xi^2 * mean(v) * dt, see section 4.3.4 in the PDF
    xi_hat = np.std(res, ddof=1) / np.sqrt(np.mean(v_t_prev) * dt)

    # continous-time parameters
    kappa_hat = (1 - beta) / dt
    theta_hat = alpha / (kappa_hat * dt)

    return kappa_hat, theta_hat, xi_hat, res

def estimate_rho(log_returns:np.ndarray, res:np.ndarray):
    r = log_returns[-len(res):] # returns on the same days as v_next
    rho_hat = np.corrcoef(r, res)[0,1]
    return rho_hat

def calibrate_heston(S:np.ndarray, dt:float, window:int=21):
    """ regression on realized variance. The windows overlap, so kappa and xi depend
        strongly on the window length, even for data with constant volatility """
    v_t, log_returns = realized_variance(S, dt, window)
    kappa, theta, xi, res = fit_variance_to_ou(v_t, dt)
    rho = estimate_rho(log_returns, res)
    v0 = v_t[-1]
    return kappa, theta, xi, rho, v0

def forecast_variance(v_t:np.ndarray, kappa:float, theta:float, dt:float):
    """ next-day Heston variance: move one step from v_t towards the long-run level theta """
    return np.maximum(v_t + kappa * (theta - v_t) * dt, 0)

def calibrate_merton_moments(prices:np.ndarray, dt:float):
    """ rule-of-thumb calibration with fixed jump sizes, used as starting point for calibrate_merton """
    r = np.diff(np.log(prices))

    mean_r  = np.mean(r)
    var_r   = np.var(r, ddof=1)
    std_r   = np.std(r, ddof=1)
    skew_r  = np.mean((r - mean_r)**3) / std_r**3
    kurt_r  = np.mean((r - mean_r)**4) / std_r**4

    # drift (ignore jump contributions in the mean)
    mu = mean_r / dt

    # jump intensity inferred from excess kurtosis
    # excess kurtosis reflects fat tails induced by jumps
    excess_kurt = max(kurt_r - 3.0, 0.0) 
    lambda_j = 0.1 * excess_kurt         # heuristic scaling
    lambda_j = min(lambda_j, 1.0 / dt)   # cap at ~1 jump per time step

    # use only sign of skewness to determine jump asymmetry
    if abs(skew_r) > 0.1:
        mu_j = np.sign(skew_r) * 0.02    # ±2% jumps in log-price
    else:
        mu_j = 0.0                       # approximately symmetric jumps

    # jump volatility fixed by heutristic choice
    sigma_j = 0.05                       # 5% jump dispersion in log-space

    # subtract jump-induced variance from total variance
    jump_var_per_dt = lambda_j * (mu_j**2 + sigma_j**2)
    sigma_sq = var_r / dt - jump_var_per_dt
    sigma_sq = max(sigma_sq, 1e-8)       # clip to avoid negative from noise
    sigma = np.sqrt(sigma_sq)

    return mu, sigma, lambda_j, mu_j, sigma_j

def gbm_loglik(log_returns:np.ndarray, mu:float, sigma:float, dt:float):
    """ log-likelihood of log-returns under GBM """
    mean, var = (mu - 0.5 * sigma**2) * dt, sigma**2 * dt
    return np.sum(-0.5 * (np.log(2 * np.pi * var) + (log_returns - mean)**2 / var))

def merton_loglik(log_returns:np.ndarray, mu:float, sigma:float, lambda_j:float, mu_j:float, sigma_j:float,
                  dt:float, max_jumps:int=20):
    """ log-likelihood of log-returns under Merton: given n jumps in a day the return is normal,
        so the density is a sum of normals weighted by the Poisson probability of n jumps """
    r = np.asarray(log_returns)[:, None]
    n = np.arange(max_jumps + 1)

    log_weight = -lambda_j * dt + n * np.log(lambda_j * dt) - gammaln(n + 1)
    mean = (mu - 0.5 * sigma**2) * dt + n * mu_j
    var  = sigma**2 * dt + n * sigma_j**2

    log_normal = -0.5 * (np.log(2 * np.pi * var) + (r - mean)**2 / var)
    return np.sum(logsumexp(log_weight + log_normal, axis=1))

def calibrate_merton(prices:np.ndarray, dt:float, sigma_j_min:float=0.005, start=None):
    """ maximum likelihood calibration, starting from calibrate_merton_moments (unless start is given).

    sigma has a lower bound: the likelihood grows without limit if sigma -> 0 while the
    distribution without jumps is centred on a single observed return.
    sigma_j_min is an extra limit that rules out jumps of almost identical size. """
    prices = np.asarray(prices)
    r = np.diff(np.log(prices))

    # parameter bounds; lambda_j is capped at one jump per time step
    bounds = [(-5, 5), (1e-3, 5), (1e-4, 1/dt), (-0.5, 0.5), (sigma_j_min, 0.5)]
    # typical parameter sizes, so that the optimizer works with numbers of similar magnitude
    scale = np.array([0.1, 0.1, 10, 0.01, 0.01])

    if start is None:
        start = calibrate_merton_moments(prices, dt)
    start = np.clip(start, *np.transpose(bounds))

    fit = minimize(lambda x: -merton_loglik(r, *(x * scale), dt), start / scale,
                   bounds=[(lo/s, hi/s) for (lo, hi), s in zip(bounds, scale)],
                   method="L-BFGS-B", options={"maxiter": 1000, "maxfun": 20000})
    params = fit.x * scale

    # GBM is Merton without jumps, so a lower likelihood means that the optimizer failed
    if merton_loglik(r, *params, dt) < gbm_loglik(r, *calibrate_gbm(prices, dt), dt):
        raise RuntimeError(f"Merton calibration failed: {fit.message}")

    return tuple(float(p) for p in params)
