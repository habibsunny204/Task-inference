"""Crossed logistic random intercepts for the restricted study. Laplace likelihood."""
import numpy as np
import pandas as pd
from scipy.optimize import minimize, brentq
from scipy.special import expit
from scipy.stats import chi2


def fit(items, correct):
    n, k = correct.shape
    X = np.tile(np.column_stack([np.ones(k), items.framing == "consequence",
                                 items.ambiguity_type == "EPISTEMIC",
                                 items.ambiguity_type == "REPRESENTATIONAL"]), (n, 1))
    y = correct.ravel().astype(float)
    people = np.repeat(np.eye(n), k, axis=0)
    questions = np.tile(np.eye(k), (n, 1))

    def likelihood(theta):
        # Parameterise the random effects by standard normals, allowing variance zero.
        z = np.column_stack([people * theta[4], questions * theta[5]])
        offset = X @ theta[:4]

        def value(u):
            eta = offset + z @ u
            return np.logaddexp(0, eta).sum() - y @ eta + 0.5 * (u @ u)

        u = np.zeros(n + k)
        for _ in range(80):
            p = expit(offset + z @ u)
            gradient = z.T @ (p - y) + u
            hessian = np.eye(n + k) + (z.T * (p * (1 - p))) @ z
            if np.max(abs(gradient)) < 1e-8:
                return value(u) + 0.5 * np.linalg.slogdet(hessian)[1]
            step = np.linalg.solve(hessian, gradient)
            # Require sufficient decrease, including for remote profile points.
            for _ in range(40):
                if value(u - step) <= value(u) - 1e-4 * gradient.dot(step) + 1e-11:
                    break
                step *= 0.5
            else:
                raise RuntimeError("Conditional line search failed")
            u -= step
        raise RuntimeError(f"Conditional mode failed to converge at {theta}, gradient {max(abs(gradient))}")

    bounds = [(None, None)] * 4 + [(0, 10)] * 2

    def optimize(fn, start, limits):
        result = minimize(fn, start, bounds=limits, method="L-BFGS-B",
                          options={"ftol": 1e-12, "gtol": 1e-6, "maxls": 50})
        if not result.success:
            raise RuntimeError(result.message)
        return result

    full = optimize(likelihood, [0., 0., 0., 0., 1., .25], bounds)
    print("Participant and item standard deviations", full.x[4:])
    out = []
    for j, term in enumerate(["consequence", "epistemic", "representational"], 1):
        def deviance(x):
            constrained = optimize(lambda b: likelihood(np.insert(b, j, x)), np.delete(full.x, j),
                                   bounds[:j] + bounds[j+1:])
            return 2 * (constrained.fun - full.fun)

        def cutoff(x):
            return deviance(x) - chi2.ppf(.95, 1)

        b = full.x[j]
        lo = brentq(cutoff, b - 1.5, b, xtol=1e-5)
        hi = brentq(cutoff, b, b + 1.5, xtol=1e-5)
        out.append(dict(term=term, odds_ratio=np.exp(b), low95=np.exp(lo), high95=np.exp(hi),
                        likelihood_ratio_p=chi2.sf(deviance(0), 1)))
    return pd.DataFrame(out)
