import numpy as np

def kalman_filter(T, d_x, A_t, B_t, Sigma_t, R_t, y):
    """
    Kalman filter for
        X_0 ~ N(0, Sigma_0),
        X_t = A_t X_{t-1} + U_t,  U_t ~ N(0, Sigma_t),
        Y_t = B_t X_t + V_t,      V_t ~ N(0, R_t),  t = 1..T  (no y_0).

    Shapes (time on the last axis, index 0 corresponds to t = 0):
        A_t, Sigma_t : (d_x, d_x, T+1)
        B_t          : (d_y, d_x, T+1)  (index 0 unused)
        R_t          : (d_y, d_y, T+1)  (index 0 unused)
        y            : (d_y, T+1)       (index 0 unused)

    Returns:
        m_t : (d_x, T+1),        m_t[:, t]    = E[X_t | y_{1:t}]
        Q_t : (d_x, d_x, T+1),   Q_t[:, :, t] = Var[X_t | y_{1:t}]
    """
    m_t = np.zeros((d_x, T + 1))
    Q_t = np.zeros((d_x, d_x, T + 1))
    Q_t[:, :, 0] = Sigma_t[:, :, 0]  # no y_0: posterior of X_0 = prior

    for t in range(1, T + 1):
        A = A_t[:, :, t]
        B = B_t[:, :, t]
        Sigma = Sigma_t[:, :, t]
        R = R_t[:, :, t]

        m_prior = A @ m_t[:, t - 1]
        E = A @ Q_t[:, :, t - 1] @ A.T + Sigma

        S = B @ E @ B.T + R
        # K = E B^T S^{-1}  (S symmetric, so solve S K^T = B E)
        K = np.linalg.solve(S, B @ E).T

        m_t[:, t] = m_prior - K @ B @ m_prior + K @ y[:, t]
        Q_t[:, :, t] = E - K @ B @ E

    return m_t, Q_t
