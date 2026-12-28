import os
import pickle
import time
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.interpolate import SmoothBivariateSpline
from scipy.stats import truncnorm


torch.set_default_dtype(torch.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device:", device)

mpl.rcParams["figure.figsize"] = (4, 3)
mpl.rcParams["figure.dpi"] = 150


# NOISE

def get_truncated_normal(mean, std, lower_bound, upper_bound, size, rng=None):
    # Convert the truncation bounds to standard normal coordinates.
    a = (lower_bound - mean) / std
    b = (upper_bound - mean) / std
    return truncnorm.rvs(
        a, b, loc=mean, scale=std, size=size, random_state=rng,
    )


def add_truncated_relative_noise(u_clean, noise_level, rng):
    # Draw a separate relative perturbation for each observed value.
    samples = get_truncated_normal(
        mean=0, std=1, lower_bound=-0.3, upper_bound=0.3,
        size=u_clean.shape, rng=rng,
    )
    return u_clean * (1 + noise_level * samples)


def load_displacement_data(csv_path, expected_rows=None):
    # Read two position columns and the measured displacement fields.
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path.resolve()}")

    df = pd.read_csv(csv_path)
    if df.shape[1] < 3:
        raise ValueError(f"{csv_path.name}: expected columns (x, y, w), got {df.shape}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"{csv_path.name}: expected {expected_rows} rows, got {len(df)}")

    X = df.iloc[:, :2].to_numpy(dtype=np.float32)
    W = df.iloc[:, 2].to_numpy(dtype=np.float32).reshape(-1, 1)
    if not all(np.isfinite(values).all() for values in (X, W)):
        raise ValueError(f"Non-finite values in {csv_path.name}")
    return X, W


# EVALUATION GRID

def make_eval_grid(lb, rb, Nx=50, Ny=50):

    x = np.linspace(lb[0], rb[0], Nx)
    y = np.linspace(lb[1], rb[1], Ny)

    X, Y = np.meshgrid(x, y)

    return np.column_stack([
        X.ravel(),
        Y.ravel()
    ])


# RELATIVE L2

def rel_L2(a, b):

    # Detach tensors before converting them to NumPy arrays.
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()
    if torch.is_tensor(b):
        b = b.detach().cpu().numpy()

    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)

    num = np.linalg.norm(a - b, 2)
    den = np.linalg.norm(b, 2) + 1e-12

    return num / den


# DISPLACEMENT ERROR

def eval_w_error(model, X_full, W_full):

    W_pred = model.predict_w(X_full)

    return float(rel_L2(W_pred, W_full))


# MODULUS ERROR

def eval_E_error_L2(
    model,
    lb,
    rb,
    E_true,
    X_test=None,
    return_stats=False
):

    if X_test is None:
        X_test = make_eval_grid(lb, rb, Nx=50, Ny=50)

    E_pred = np.asarray(
        model.predict_E(X_test)
    ).reshape(-1)

    if E_pred.size != len(X_test):
        raise ValueError(
            f"E_pred size mismatch: {E_pred.size} "
            f"vs {len(X_test)}"
        )

    if not np.all(np.isfinite(E_pred)):
        if return_stats:
            return np.nan, np.nan, np.nan, np.nan, np.nan

        return np.nan, np.nan

    E_true_field = np.full_like(
        E_pred,
        float(E_true)
    )

    err_L2 = rel_L2(
        E_pred,
        E_true_field
    )

    E_mean = float(np.mean(E_pred))
    E_std = float(np.std(E_pred))
    E_min = float(np.min(E_pred))
    E_max = float(np.max(E_pred))

    if return_stats:

        return (
            E_mean,
            float(err_L2),
            E_std,
            E_min,
            E_max
        )

    return E_mean, float(err_L2)


# COMPUTE E_ref

def compute_E_ref(X, W, q0, h, v, L, sigma, N):

    X = np.asarray(X)
    W = np.asarray(W).flatten()

    x, y = X[:, 0], X[:, 1]

    # FIT SMOOTHING SPLINE
    rms_w = np.sqrt(np.mean(W**2)) + 1e-12

    sig = max(float(sigma), 1e-12)

    s_fit = N * (sig * rms_w)**2

    s_fit = np.clip(
        s_fit,
        1e-10 * N,
        1e-2 * N
    )

    spl = SmoothBivariateSpline(
        x, y, W,
        s=s_fit,
        kx=5,
        ky=5
    )

    # EVALUATION GRID
    xi = np.linspace(0.05 * L, 0.95 * L, 80)

    Xg, Yg = np.meshgrid(xi, xi)

    px = Xg.ravel()
    py = Yg.ravel()

    w_fit = spl.ev(px, py)

    q_vals = (
        q0
        * np.sin(np.pi * px / L)
        * np.sin(np.pi * py / L)
    )

    # FILTER
    thr_w = 0.05 * np.max(np.abs(w_fit))

    mask = (
        np.isfinite(w_fit)
        & np.isfinite(q_vals)
        & (np.abs(w_fit) > thr_w)
        & (w_fit * q_vals > 0)
    )

    if not np.any(mask):
        raise ValueError("compute_E_ref: no valid points")

    w_m = w_fit[mask]
    q_m = q_vals[mask]

    #  ESTIMATE E
    k = np.pi / L

    ratio = q_m / w_m

    D_est = ratio / (4 * k**4)

    E_vals = 12 * (1 - v**2) * D_est / h**3

    E_vals = E_vals[np.isfinite(E_vals)]

    if len(E_vals) == 0:
        raise ValueError("compute_E_ref: no finite E values")

    # ROBUST MEDIAN + MAD
    med = np.median(E_vals)

    mad = np.median(
        np.abs(E_vals - med)
    )

    if mad > 0:
        good = np.abs(E_vals - med) <= 3 * mad
    else:
        good = np.isclose(E_vals, med, rtol=1e-8, atol=0)

    if not np.any(good):
        good = np.ones(len(E_vals), dtype=bool)

    E_ref = float(np.median(E_vals[good]))

    print(f"  s_fit   = {s_fit:.3e}")
    print(f"  n_valid = {mask.sum()} -> {good.sum()}")
    print(f"  E_ref   = {E_ref / 1e9:.4f} GPa")

    E_ref = float(np.clip(abs(E_ref), 15e9, 27e9))

    print(f"  E_ref clipped = {E_ref / 1e9:.4f} GPa")

    return E_ref


# INVERSE SSPLATE NNET

class InversePINN(nn.Module):

    def __init__(
        self,
        lb,
        rb,
        q0,
        E_ref,
        w_data,
        x_data,
        v,
        h,
        N_f,
        layers=[2, 80, 80, 1],
        device="cpu"
    ):

        super().__init__()

        self.device = device

        # DOMAIN
        self.lb = torch.tensor(
            lb,
            dtype=torch.float32,
            device=device
        )

        self.rb = torch.tensor(
            rb,
            dtype=torch.float32,
            device=device
        )

        self.Lx = self.rb[0] - self.lb[0]
        self.Ly = self.rb[1] - self.lb[1]

        # PHYSICAL PARAMETERS
        self.q0 = float(q0)
        self.E_ref = float(E_ref)
        self.v = float(v)
        self.h = float(h)
        self.N_f = int(N_f)

        D_ref = E_ref * h**3 / (12 * (1 - v**2))

        self.U0 = q0 * self.Lx**4 / D_ref

        # E NETWORK
        self.E_net = nn.Sequential(
            nn.Linear(2, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh(),
            nn.Linear(64, 1),
            nn.Softplus()
        ).to(device).float()

        # DISPLACEMENT NETWORK
        net = []

        for i in range(len(layers) - 2):

            net.append(
                nn.Linear(layers[i], layers[i + 1])
            )

            net.append(nn.Tanh())

        net.append(
            nn.Linear(layers[-2], layers[-1])
        )

        self.nn = nn.Sequential(*net).to(device).float()

        # TRAINING DATA

        self.X_data = torch.tensor(
            x_data,
            dtype=torch.float32,
            device=device
        )

        self.w_data = torch.tensor(
            w_data,
            dtype=torch.float32,
            device=device
        ).reshape(-1, 1)

        # COLLOCATION

        self.resample_collocation()

    # RESAMPLE COLLOCATION
    def resample_collocation(self):

        X_data_np = self.X_data.detach().cpu().numpy()

        accepted = []
        n_accepted = 0

        while n_accepted < self.N_f:

            n_sample = max(
                2 * (self.N_f - n_accepted),
                100
            )

            x = np.random.uniform(
                self.lb[0].item(),
                self.rb[0].item(),
                n_sample
            )

            y = np.random.uniform(
                self.lb[1].item(),
                self.rb[1].item(),
                n_sample
            )

            X_candidate = np.column_stack([x, y])

            dist = np.linalg.norm(
                X_candidate[:, None, :] - X_data_np[None, :, :],
                axis=2
            )

            mask = np.all(dist >= 1e-3, axis=1)

            X_valid = X_candidate[mask]

            if len(X_valid) == 0:
                continue

            n_take = min(
                len(X_valid),
                self.N_f - n_accepted
            )

            accepted.append(X_valid[:n_take])
            n_accepted += n_take

        X_f = np.vstack(accepted)

        self.X_f = torch.tensor(
            X_f,
            dtype=torch.float32,
            device=self.device
        ).requires_grad_(True)

    # FORWARD DISPLACEMENT
    def forward(self, X):

        X = torch.as_tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )

        Xn = (X - self.lb) / (self.rb - self.lb)

        wn = self.nn(Xn)

        return Xn, wn

    # FORWARD E
    def forward_E(self, X):

        X = torch.as_tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )

        Xn = (X - self.lb) / (self.rb - self.lb)

        Enn = self.E_net(Xn)

        return Xn, Enn

    # PDE RESIDUAL
    def compute_residual(self, X):

        Xn, w = self.forward(X)

        # First derivatives

        grad1 = torch.autograd.grad(
            w,
            Xn,
            torch.ones_like(w),
            create_graph=True
        )[0]

        w_x = grad1[:, 0:1]
        w_y = grad1[:, 1:2]

        # Second derivatives

        grad_x = torch.autograd.grad(
            w_x,
            Xn,
            torch.ones_like(w_x),
            create_graph=True
        )[0]

        grad_y = torch.autograd.grad(
            w_y,
            Xn,
            torch.ones_like(w_y),
            create_graph=True
        )[0]

        w_xx = grad_x[:, 0:1]
        w_yy = grad_y[:, 1:2]

        # Third derivatives

        grad_xx = torch.autograd.grad(
            w_xx,
            Xn,
            torch.ones_like(w_xx),
            create_graph=True
        )[0]

        grad_yy = torch.autograd.grad(
            w_yy,
            Xn,
            torch.ones_like(w_yy),
            create_graph=True
        )[0]

        w_xxx = grad_xx[:, 0:1]
        w_xxy = grad_xx[:, 1:2]
        w_yyy = grad_yy[:, 1:2]

        # Fourth derivatives

        grad_xxx = torch.autograd.grad(
            w_xxx,
            Xn,
            torch.ones_like(w_xxx),
            create_graph=True
        )[0]

        grad_xxy = torch.autograd.grad(
            w_xxy,
            Xn,
            torch.ones_like(w_xxy),
            create_graph=True
        )[0]

        grad_yyy = torch.autograd.grad(
            w_yyy,
            Xn,
            torch.ones_like(w_yyy),
            create_graph=True
        )[0]

        w_xxxx = grad_xxx[:, 0:1]
        w_xxyy = grad_xxy[:, 1:2]
        w_yyyy = grad_yyy[:, 1:2]

        # Biharmonic operator

        biharm = w_xxxx + 2.0 * w_xxyy + w_yyyy

        x = Xn[:, 0:1]
        y = Xn[:, 1:2]

        q_tilde = (
            torch.sin(torch.pi * x)
            * torch.sin(torch.pi * y)
        )

        # Spatially varying E

        _, E_nn = self.forward_E(X)

        R = E_nn * biharm - q_tilde

        return R

    # BOUNDARY CONDITION

    def compute_bc(self, N_b=50):

        xs = torch.linspace(
            self.lb[0].item(),
            self.rb[0].item(),
            N_b,
            dtype=torch.float32,
            device=self.device
        )

        ys = torch.linspace(
            self.lb[1].item(),
            self.rb[1].item(),
            N_b,
            dtype=torch.float32,
            device=self.device
        )

        # Four boundaries

        Xb_bottom = torch.stack([
            xs,
            torch.full_like(xs, self.lb[1].item())
        ], dim=1).requires_grad_(True)

        Xb_top = torch.stack([
            xs,
            torch.full_like(xs, self.rb[1].item())
        ], dim=1).requires_grad_(True)

        Xb_left = torch.stack([
            torch.full_like(ys, self.lb[0].item()),
            ys
        ], dim=1).requires_grad_(True)

        Xb_right = torch.stack([
            torch.full_like(ys, self.rb[0].item()),
            ys
        ], dim=1).requires_grad_(True)

        # Derivatives
        def get_derivatives(Xb):

            Xn, w = self.forward(Xb)

            grad1 = torch.autograd.grad(
                w,
                Xn,
                torch.ones_like(w),
                create_graph=True
            )[0]

            w_x = grad1[:, 0:1]
            w_y = grad1[:, 1:2]

            grad_x = torch.autograd.grad(
                w_x,
                Xn,
                torch.ones_like(w_x),
                create_graph=True
            )[0]

            grad_y = torch.autograd.grad(
                w_y,
                Xn,
                torch.ones_like(w_y),
                create_graph=True
            )[0]

            w_xx = grad_x[:, 0:1]
            w_yy = grad_y[:, 1:2]

            w_xx = self.Lx**2 * w_xx
            w_yy = self.Ly**2 * w_yy

            return w, w_xx, w_yy

        # Bottom and top
        w_b, w_xx_b, w_yy_b = get_derivatives(Xb_bottom)
        w_t, w_xx_t, w_yy_t = get_derivatives(Xb_top)

        L_w_tb = (
            torch.mean(w_b**2)
            + torch.mean(w_t**2)
        )

        L_My_tb = (
            torch.mean((self.v * w_xx_b + w_yy_b)**2)
            + torch.mean((self.v * w_xx_t + w_yy_t)**2)
        )

        # Left and right
        w_l, w_xx_l, w_yy_l = get_derivatives(Xb_left)
        w_r, w_xx_r, w_yy_r = get_derivatives(Xb_right)

        L_w_lr = (
            torch.mean(w_l**2)
            + torch.mean(w_r**2)
        )

        L_Mx_lr = (
            torch.mean((w_xx_l + self.v * w_yy_l)**2)
            + torch.mean((w_xx_r + self.v * w_yy_r)**2)
        )

        return L_w_tb + L_My_tb + L_w_lr + L_Mx_lr

    # LOSS
    def loss(self):
        R = self.compute_residual(self.X_f)
        L_phys = torch.mean(R**2)
        _, bar_w = self.forward(self.X_data)
        _, E_nn = self.forward_E(self.X_data)
        w_pred = (self.U0 / E_nn) * bar_w
        L_data = torch.mean(torch.abs(w_pred - self.w_data)**3)
        L_bc = self.compute_bc()
        L_total = L_phys + L_data + L_bc

        return L_total, L_phys, L_data, L_bc, w_pred

    # PREDICT DISPLACEMENT
    def predict_w(self, X):

        X = torch.as_tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )

        with torch.no_grad():

            _, bar_w = self.forward(X)

            _, E_nn = self.forward_E(X)

            # Use pointwise E, consistent with data loss
            w = (self.U0 / E_nn) * bar_w

        return w.cpu().numpy()

    # PREDICT MODULUS

    @torch.no_grad()
    def predict_E(self, X):

        X = torch.as_tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )
        _, E_nn = self.forward_E(X)
        E = E_nn * self.E_ref

        return E.cpu().numpy()

    # PRETRAIN E_NET TO 1.0

    def _init_E_net_to_one(self, n_iter=500):

        opt = torch.optim.Adam(
            self.E_net.parameters(),
            lr=1e-3
        )

        x = np.linspace(
            self.lb[0].item(),
            self.rb[0].item(),
            30
        )

        y = np.linspace(
            self.lb[1].item(),
            self.rb[1].item(),
            30
        )

        X, Y = np.meshgrid(x, y)

        X_grid = np.column_stack([
            X.ravel(),
            Y.ravel()
        ])

        X_grid = torch.tensor(
            X_grid,
            dtype=torch.float32,
            device=self.device
        )

        print("\n=== PRE-TRAIN E_net -> 1.0 ===")

        for it in range(n_iter):

            opt.zero_grad()

            Xn = (X_grid - self.lb) / (self.rb - self.lb)

            E_out = self.E_net(Xn)

            loss = torch.mean(
                (E_out - 1.0)**2
            )

            loss.backward()

            opt.step()

            if it % 100 == 0:

                print(
                    f"Pretrain {it:4d} | "
                    f"Loss={loss.item():.4e} | "
                    f"E_mean={E_out.mean().item():.6f}"
                )

        print("E_net initialized to 1.0\n")

    # TRAIN

    def fit(
        self,
        n_iter=10000,
        warmup=1500,
        lr1=1e-3,
        lr2=5e-4,
        pretrain_iter=500,
        X_eval=None,
        W_eval=None,
        E_true=None,
        X_E_eval=None
    ):

        # Optimize the model while preserving the standard PyTorch mode API.
        self.train()

        if warmup > n_iter:
            raise ValueError("warmup cannot exceed n_iter")

        if E_true is None:
            raise ValueError("E_true must be provided")

        if X_eval is None:
            X_eval = self.X_data.detach().cpu().numpy()

        if W_eval is None:
            W_eval = self.w_data.detach().cpu().numpy()

        if X_E_eval is None:
            X_E_eval = make_eval_grid(
                self.lb.cpu().numpy(),
                self.rb.cpu().numpy(),
                Nx=50,
                Ny=50
            )

        # PRETRAIN

        self._init_E_net_to_one(
            n_iter=pretrain_iter
        )

        # HISTORIES

        losses = []

        L_phys_hist = []
        L_data_hist = []
        L_bc_hist = []

        Enn_hist = []

        E_hist = []
        E_std_hist = []
        E_min_hist = []
        E_max_hist = []

        err_w_hist = []
        err_E_hist = []

        # STAGE 1
        # FREEZE E_NET

        print("\n=== STAGE 1: WARMUP - E_net FROZEN ===")

        for p in self.E_net.parameters():
            p.requires_grad_(False)

        opt1 = torch.optim.Adam(
            filter(
                lambda p: p.requires_grad,
                self.parameters()
            ),
            lr=lr1
        )

        for it in range(warmup):

            opt1.zero_grad()

            L_total, L_phys, L_data, L_bc, _ = self.loss()

            L_total.backward()

            torch.nn.utils.clip_grad_norm_(
                self.parameters(),
                max_norm=1.0
            )

            opt1.step()

            # E NETWORK MONITOR

            with torch.no_grad():

                _, Enn = self.forward_E(self.X_data)

                Enn_mean = float(Enn.mean().item())

            # EVALUATE W ERROR

            err_w = eval_w_error(
                self,
                X_eval,
                W_eval
            )

            # EVALUATE E ERROR

            (
                E_mean,
                err_E,
                E_std,
                E_min,
                E_max
            ) = eval_E_error_L2(
                self,
                self.lb.cpu().numpy(),
                self.rb.cpu().numpy(),
                E_true,
                X_test=X_E_eval,
                return_stats=True
            )

            # SAVE HISTORIES

            losses.append(float(L_total.item()))

            L_phys_hist.append(float(L_phys.item()))
            L_data_hist.append(float(L_data.item()))
            L_bc_hist.append(float(L_bc.item()))

            Enn_hist.append(Enn_mean)

            E_hist.append(E_mean)
            E_std_hist.append(E_std)
            E_min_hist.append(E_min)
            E_max_hist.append(E_max)

            err_w_hist.append(err_w)
            err_E_hist.append(err_E)

            # LOG
            if it % 200 == 0:

                print(
                    f"[S1] Iter {it:5d} | "
                    f"L_total={L_total.item():.4e} | "
                    f"L_phys={L_phys.item():.4e} | "
                    f"L_data={L_data.item():.4e} | "
                    f"L_bc={L_bc.item():.4e} | "
                    f"Enn_mean={Enn_mean:.4f} | "
                    f"E_mean={E_mean / 1e9:.4f} GPa | "
                    f"Err-w={err_w:.3e} | "
                    f"Err-E={err_E:.3e}"
                )

        # STAGE 2
        # UNFREEZE E_NET

        print("\n=== STAGE 2: FINE-TUNE - E_net UNFROZEN ===")

        for p in self.E_net.parameters():
            p.requires_grad_(True)

        opt2 = torch.optim.Adam([
            {
                "params": self.nn.parameters(),
                "lr": lr2
            },
            {
                "params": self.E_net.parameters(),
                "lr": lr2 * 0.5
            }
        ])

        for it in range(n_iter - warmup):

            opt2.zero_grad()

            L_total, L_phys, L_data, L_bc, _ = self.loss()

            L_total.backward()

            torch.nn.utils.clip_grad_norm_(
                self.parameters(),
                max_norm=1.0
            )

            opt2.step()

            global_it = warmup + it

            # E NETWORK MONITOR

            with torch.no_grad():

                _, Enn = self.forward_E(self.X_data)

                Enn_mean = float(Enn.mean().item())

            # EVALUATE W ERROR

            err_w = eval_w_error(
                self,
                X_eval,
                W_eval
            )

            # EVALUATE E ERROR

            (
                E_mean,
                err_E,
                E_std,
                E_min,
                E_max
            ) = eval_E_error_L2(
                self,
                self.lb.cpu().numpy(),
                self.rb.cpu().numpy(),
                E_true,
                X_test=X_E_eval,
                return_stats=True
            )

            # SAVE HISTORIES

            losses.append(float(L_total.item()))

            L_phys_hist.append(float(L_phys.item()))
            L_data_hist.append(float(L_data.item()))
            L_bc_hist.append(float(L_bc.item()))

            Enn_hist.append(Enn_mean)

            E_hist.append(E_mean)
            E_std_hist.append(E_std)
            E_min_hist.append(E_min)
            E_max_hist.append(E_max)

            err_w_hist.append(err_w)
            err_E_hist.append(err_E)

            # LOG

            if it % 200 == 0:
                print(
                    f"[S2] Iter {global_it:5d} | "
                    f"L_total={L_total.item():.4e} | "
                    f"L_phys={L_phys.item():.4e} | "
                    f"L_data={L_data.item():.4e} | "
                    f"L_bc={L_bc.item():.4e} | "
                    f"Enn_mean={Enn_mean:.4f} | "
                    f"E_mean={E_mean / 1e9:.4f} GPa | "
                    f"E_std={E_std / 1e9:.4f} GPa | "
                    f"Err-w={err_w:.3e} | "
                    f"Err-E={err_E:.3e}"
                )

        # RETURN

        return (
            losses,
            Enn_hist,
            L_phys_hist,
            L_data_hist,
            L_bc_hist,
            E_hist,
            E_std_hist,
            E_min_hist,
            E_max_hist,
            err_w_hist,
            err_E_hist
        )


# CHECK COMPLETED RUN

def run_completed(run, n_iter):

    if not isinstance(run, dict):
        return False

    required_histories = [
        "loss_total",
        "loss_phys",
        "loss_data",
        "loss_bc",
        "Enn_history",
        "E_history",
        "E_std_history",
        "E_min_history",
        "E_max_history",
        "err_w_hist",
        "err_E_hist"
    ]

    for name in required_histories:

        if name not in run or len(run[name]) != n_iter:
            return False

    required_metrics = [
        "err_u",
        "err_E",
        "E_est",
        "E_ref",
        "time"
    ]

    return all(name in run for name in required_metrics)


# REBUILD AGGREGATE RESULTS

def rebuild_aggregate(full_results, noise_list, sizes, seed_list, n_iter):

    results = {}

    for noise in noise_list:

        results[noise] = {
            "N": [],
            "err_u_mean": [],
            "err_u_std": [],
            "err_E_mean": [],
            "err_E_std": [],
            "time_mean": [],
            "E_ref_mean": [],
            "E_ref_std": [],
            "n_runs": []
        }

        for N in sizes:

            records = [
                full_results["runs"][(noise, N, seed)]
                for seed in seed_list
                if run_completed(
                    full_results["runs"].get((noise, N, seed)),
                    n_iter
                )
            ]

            if not records:
                continue

            err_u_runs = np.array([
                r["err_u"] for r in records
            ])

            err_E_runs = np.array([
                r["err_E"] for r in records
            ])

            E_ref_runs = np.array([
                r["E_ref"] for r in records
            ])

            time_runs = np.array([
                r["time"] for r in records
            ])

            results[noise]["N"].append(N)

            results[noise]["err_u_mean"].append(
                float(np.mean(err_u_runs))
            )

            results[noise]["err_u_std"].append(
                float(np.std(err_u_runs))
            )

            results[noise]["err_E_mean"].append(
                float(np.mean(err_E_runs))
            )

            results[noise]["err_E_std"].append(
                float(np.std(err_E_runs))
            )

            results[noise]["time_mean"].append(
                float(np.mean(time_runs))
            )

            results[noise]["E_ref_mean"].append(
                float(np.mean(E_ref_runs))
            )

            results[noise]["E_ref_std"].append(
                float(np.std(E_ref_runs))
            )

            results[noise]["n_runs"].append(len(records))

    return results


# SAVE CHECKPOINT

def save_checkpoint(full_results, output_path):

    temp_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    with open(temp_path, "wb") as f:

        pickle.dump(
            full_results,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    os.replace(temp_path, output_path)




if __name__ == "__main__":

    # DEVICE

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # SEEDS

    seed_list = [0, 1, 2, 3, 4]

    # GEOMETRY

    v = 0.3
    h = 0.01

    Lx = 1.0
    Ly = 1.0

    lb = np.array([0.0, 0.0])
    rb = np.array([Lx, Ly])

    q0 = 1000.0
    E_true = 21e9

    # SETTINGS

    sizes = [50, 100, 150, 200]

    noise_list = [0, 0.1, 0.15, 0.2]

    N_f = 1001

    n_iter = 1500
    warmup = 1000
    pretrain_iter = 500

    lr1 = 1e-3
    lr2 = 5e-4

    layers_state = [2, 50, 50, 1]

    # DATA DIRECTORY

    script_dir = (
        Path(__file__).resolve().parent
        if "__file__" in globals()
        else Path.cwd()
    )

    roots = [
        script_dir,
        *script_dir.parents,
        Path.cwd(),
        *Path.cwd().parents
    ]

    data_dir = None

    for root in roots:

        candidate = root / "data" / "SSPlate_inverse_data"

        if candidate.is_dir():
            data_dir = candidate
            break

    if data_dir is None:

        raise FileNotFoundError(
            "Cannot find data/SSPlate_inverse_data"
        )

    print("Data directory:", data_dir.resolve())

    # OUTPUT PATH

    output_path = script_dir / "full_results_ennssplate.pkl"

    # EVALUATION GRID FOR E(x,y)

    X_E_eval = make_eval_grid(
        lb,
        rb,
        Nx=50,
        Ny=50
    )

    # CONFIGURATION

    config = {
        "sizes": sizes,
        "noise_list": noise_list,
        "seed_list": seed_list,
        "noise_rng": "numpy.default_rng",
        "layers_state": layers_state,
        "N_f": N_f,
        "n_iter": n_iter,
        "warmup": warmup,
        "pretrain_iter": pretrain_iter,
        "lr1": lr1,
        "lr2": lr2,
        "v": v,
        "h": h,
        "Lx": Lx,
        "Ly": Ly,
        "q0": q0,
        "E_true": E_true,
        "data_source": "SSPlate_inverse_data/csv_by_N"
    }

    # INITIALIZE / RESUME
    if output_path.exists():

        print("[RESUME] Loading:", output_path.resolve())

        with open(output_path, "rb") as f:
            full_results = pickle.load(f)

        if full_results.get("config") != config:

            raise ValueError(
                "Checkpoint configuration mismatch. "
                "Use another output filename for a new experiment."
            )

        full_results.setdefault("runs", {})
        full_results.setdefault("aggregate_results", {})

        print(
            "[RESUME] Stored runs:",
            len(full_results["runs"])
        )

    else:

        full_results = {
            "config": config,
            "aggregate_results": {},
            "runs": {}
        }

        print("[NEW] Starting experiment")

    total_runs = (
        len(noise_list)
        * len(sizes)
        * len(seed_list)
    )

    print("Total runs:", total_runs)

    # MAIN EXPERIMENT LOOP

    for noise in noise_list:

        for N in sizes:

            # LOAD CSV CORRESPONDING TO N

            csv_path = (
                data_dir / f"inverse_input_ssplate_exact_{N}.csv"
            )

            X_full, W_full = load_displacement_data(csv_path, expected_rows=N)

            print(
                f"\nLoading: {csv_path.resolve()} | "
                f"X={X_full.shape}, W={W_full.shape}"
            )

            # SEED LOOP

            for seed in seed_list:

                key = (noise, N, seed)

                # SKIP COMPLETED RUN

                existing_run = full_results["runs"].get(key)

                if run_completed(existing_run, n_iter):

                    print(
                        f"[SKIP] noise={noise:.2f} | "
                        f"N={N} | seed={seed}"
                    )

                    continue

                print(
                    "\n" + "=" * 65
                )

                print(
                    f"[RUN] noise={noise:.2f} | "
                    f"N={N} | seed={seed}"
                )

                print("=" * 65)

                # RANDOM SEED

                np.random.seed(seed)
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)

                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                # TRAIN DATA FROM CSV

                X_train = X_full.copy()
                W_clean = W_full.copy()

                # ADD NOISE

                W_train = add_truncated_relative_noise(W_clean, noise, rng)

                # COMPUTE E_ref

                rms_u = (np.sqrt(np.mean(W_clean**2)) + 1e-12)

                sigma = noise * rms_u

                E_ref = compute_E_ref(
                    X_train,
                    W_train,
                    q0,
                    h,
                    v,
                    Lx,
                    sigma,
                    N
                )

                print(f"[INFO] E_ref={E_ref:.6e}")

                # CREATE MODEL

                model = InversePINN(
                    lb=lb,
                    rb=rb,
                    q0=q0,
                    E_ref=E_ref,
                    w_data=W_train,
                    x_data=X_train,
                    v=v,
                    h=h,
                    N_f=N_f,
                    layers=layers_state,
                    device=device
                ).to(device)

                # TRAIN

                t0 = time.time()

                (
                    losses,
                    Enn_hist,
                    L_phys_hist,
                    L_data_hist,
                    L_bc_hist,
                    E_hist,
                    E_std_hist,
                    E_min_hist,
                    E_max_hist,
                    err_w_hist,
                    err_E_hist
                ) = model.fit(
                    n_iter=n_iter,
                    warmup=warmup,
                    lr1=lr1,
                    lr2=lr2,
                    pretrain_iter=pretrain_iter,
                    X_eval=X_full,
                    W_eval=W_full,
                    E_true=E_true,
                    X_E_eval=X_E_eval
                )

                t_elapsed = time.time() - t0

                # VERIFY HISTORIES

                histories = {
                    "loss_total": losses,
                    "loss_phys": L_phys_hist,
                    "loss_data": L_data_hist,
                    "loss_bc": L_bc_hist,
                    "Enn_history": Enn_hist,
                    "E_history": E_hist,
                    "E_std_history": E_std_hist,
                    "E_min_history": E_min_hist,
                    "E_max_history": E_max_hist,
                    "err_w_hist": err_w_hist,
                    "err_E_hist": err_E_hist
                }

                for name, values in histories.items():

                    if len(values) != n_iter:

                        raise ValueError(
                            f"{name}: got {len(values)}, "
                            f"expected {n_iter}"
                        )

                # PREDICTION GRID

                X_plot = make_eval_grid(
                    lb,
                    rb,
                    Nx=100,
                    Ny=100
                )

                # FINAL PREDICTIONS

                w_pred = model.predict_w(X_plot)

                E_pred = model.predict_E(X_plot)

                # PDE RESIDUAL

                R_batches = []

                for start in range(0, len(X_plot), 200):

                    with torch.enable_grad():

                        X_batch = torch.tensor(
                            X_plot[start:start + 200],
                            dtype=torch.float32,
                            device=device
                        ).detach().requires_grad_(True)

                        R_batch = model.compute_residual(
                            X_batch
                        )

                    R_batches.append(
                        R_batch.detach().cpu().numpy()
                    )

                R_pred = np.vstack(R_batches)

                print(
                    "[INFO] PDE residual computed:",
                    R_pred.shape
                )

                # FINAL ERRORS

                err_u = float(
                    eval_w_error(
                        model,
                        X_full,
                        W_full
                    )
                )

                (
                    E_est,
                    err_E,
                    E_std,
                    E_min,
                    E_max
                ) = eval_E_error_L2(
                    model,
                    lb,
                    rb,
                    E_true,
                    X_test=X_E_eval,
                    return_stats=True
                )

                print(
                    f"[RESULT] "
                    f"E_ref={E_ref:.3e} | "
                    f"E_est={E_est:.3e} | "
                    f"E_std={E_std:.3e} | "
                    f"err_w={err_u:.3e} | "
                    f"err_E={err_E:.3e} | "
                    f"time={t_elapsed:.1f}s"
                )

                # STORE RUN

                run = {

                    # SETUP
                    "noise": noise,
                    "N": N,
                    "seed": seed,
                    "layers": layers_state,
                    "N_f": N_f,
                    "n_iter": n_iter,
                    "warmup": warmup,
                    "pretrain_iter": pretrain_iter,
                    "lr1": lr1,
                    "lr2": lr2,
                    "device": str(device),

                    # PHYSICAL PARAMETERS
                    "E_true": float(E_true),
                    "E_ref": float(E_ref),
                    "v": v,
                    "h": h,
                    "q0": q0,
                    "Lx": Lx,
                    "Ly": Ly,

                    # FINAL METRICS
                    "err_u": err_u,
                    "err_w": err_u,
                    "err_E": float(err_E),
                    "E_est": float(E_est),
                    "E_std": float(E_std),
                    "E_min": float(E_min),
                    "E_max": float(E_max),
                    "time": float(t_elapsed),

                    # EPOCH
                    "epoch": np.arange(1, n_iter + 1),

                    # HISTORIES
                    **{
                        name: np.asarray(values)
                        for name, values in histories.items()
                    },

                    # DATASETS
                    "X_train": X_train,
                    "W_clean": W_clean,
                    "W_train": W_train,
                    "X_full": X_full,
                    "W_full": W_full,

                    # EVALUATION
                    "X_E_eval": X_E_eval,

                    # COLLOCATION
                    "X_f": model.X_f.detach().cpu().numpy(),

                    # PREDICTION GRID
                    "X_plot": X_plot,

                    # PREDICTIONS
                    "w_pred": w_pred,
                    "E_pred": E_pred,
                    "R_pred": R_pred,

                    # MODEL WEIGHTS
                    "state_dict": {
                        name: param.detach().cpu().clone()
                        for name, param in model.state_dict().items()
                    },

                    "model_class": model.__class__.__name__
                }

                full_results["runs"][key] = run

                # UPDATE AGGREGATE

                full_results["aggregate_results"] = rebuild_aggregate(
                    full_results,
                    noise_list,
                    sizes,
                    seed_list,
                    n_iter
                )

                # SAVE CHECKPOINT AFTER EACH RUN

                save_checkpoint(
                    full_results,
                    output_path
                )

                n_completed = sum(
                    run_completed(r, n_iter)
                    for r in full_results["runs"].values()
                )

                print(
                    f"[CHECKPOINT] "
                    f"{n_completed}/{total_runs} runs saved: {key}"
                )

            # SUMMARY

            records = [
                full_results["runs"][(noise, N, seed)]
                for seed in seed_list
                if run_completed(
                    full_results["runs"].get((noise, N, seed)),
                    n_iter
                )
            ]

            if records:

                err_w_runs = np.array([
                    r["err_u"] for r in records
                ])

                err_E_runs = np.array([
                    r["err_E"] for r in records
                ])

                print(
                    f"[SUMMARY] "
                    f"noise={noise:.2f} | "
                    f"N={N} | "
                    f"runs={len(records)}/{len(seed_list)} | "
                    f"err_w={err_w_runs.mean():.3e} ± "
                    f"{err_w_runs.std():.2e} | "
                    f"err_E={err_E_runs.mean():.3e} ± "
                    f"{err_E_runs.std():.2e}"
                )

    # FINAL AGGREGATE

    full_results["aggregate_results"] = rebuild_aggregate(
        full_results,
        noise_list,
        sizes,
        seed_list,
        n_iter
    )

    # FINAL SAVE

    save_checkpoint(
        full_results,
        output_path
    )

    print("\nSaved:", output_path.resolve())
