import numpy as np

from src.curves.nss_curve import compute_forward, compute_forward_derivative


def compute_theta(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, a: float, vol: float, t: np.ndarray) -> np.ndarray:
    """
    Hull-White drift fitting the initial NSS curve, for any a and vol:
    theta(t) = df(0, t)/dt + a f(0, t) + vol^2 / (2a) (1 - e^{-2at}).
    """

    if a <= 0:
        raise ValueError(f"a must be strictly positive, got a={a}")
    forward = compute_forward(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
    forward_derivative = compute_forward_derivative(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=t)
    return forward_derivative + a * forward + vol**2 / (2 * a) * (1 - np.exp(-2 * a * t))


def simulate_hull_white(beta1: float, beta2: float, beta3: float, beta4: float | None, lambda1: float, lambda2: float | None, a: float, vol: float, T: float, n_steps: int, n_paths: int, seed: int) -> np.ndarray:
    """
    Euler simulation of dr = (theta(t) - a r) dt + vol dW, starting at r0 = f(0, 0).
    Returns an array of shape (n_paths, n_steps + 1).
    """

    dt = T / n_steps
    t = np.linspace(0, T, n_steps + 1)
    theta = compute_theta(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, a=a, vol=vol, t=t)
    r = np.zeros((n_paths, n_steps + 1))
    r[:, 0] = compute_forward(beta1=beta1, beta2=beta2, beta3=beta3, beta4=beta4, lambda1=lambda1, lambda2=lambda2, t=0.0)
    rng = np.random.default_rng(seed)
    for k in range(1, n_steps + 1):
        z = rng.standard_normal(n_paths)
        r[:, k] = r[:, k-1] + (theta[k-1] - a * r[:, k-1]) * dt + vol * np.sqrt(dt) * z
    return r