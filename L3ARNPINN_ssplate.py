import os
import pickle
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.interpolate import SmoothBivariateSpline
from scipy.stats import truncnorm


torch.set_default_dtype(torch.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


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


# EVALUATION ERRORS

def rel_L2(a, b):
    # Detach tensors before converting them to NumPy arrays.
    if torch.is_tensor(a):
        a = a.detach().cpu().numpy()
    if torch.is_tensor(b):
        b = b.detach().cpu().numpy()

    a = np.asarray(a).reshape(-1)
    b = np.asarray(b).reshape(-1)

    return np.linalg.norm(a - b, 2) / (
        np.linalg.norm(b, 2) + 1e-12
    )


def eval_w_error(model, X_full, W_full):
    W_pred = model.predict_w(X_full)
    return float(rel_L2(W_pred, W_full))


def eval_E_error_L2(model, E_true):
    # Return the estimated Young's modulus and its relative error.
    E_est = float(model.predict_E())
    err_E = abs(E_est - E_true) / (abs(E_true) + 1e-12)
    return E_est, float(err_E)


# COMPUTE E_ref
def compute_E_ref(X, W, q0, h, v, L, sigma, N):
    X = np.asarray(X, dtype=np.float32)
    W = np.asarray(W, dtype=np.float32).reshape(-1)
    x, y = X[:, 0], X[:, 1]

    # FIT SMOOTHING SPLINE
    rms_w = np.sqrt(np.mean(W**2)) + 1e-12
    sig = max(float(sigma), 1e-12)

    # Retain original smoothing rule
    s_fit = N * (sig * rms_w)**2
    s_fit = np.clip(s_fit, 1e-10 * N, 1e-2 * N)

    spl = SmoothBivariateSpline(x, y, W, s=s_fit, kx=5, ky=5)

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
        & (np.abs(w_fit) > thr_w)
        & (w_fit * q_vals > 0)
    )
    if not np.any(mask):
        raise ValueError("compute_E_ref: no valid spline points")
    w_m = w_fit[mask]
    q_m = q_vals[mask]

    # ESTIMATE E
    k = np.pi / L
    ratio = q_m / w_m
    D_est = ratio / (4 * k**4)
    E_vals = 12 * (1 - v**2) * D_est / h**3
    E_vals = E_vals[np.isfinite(E_vals)]

    if len(E_vals) == 0:
        raise ValueError("compute_E_ref: no finite E estimates")

    # ROBUST MEDIAN + MAD
    med = np.median(E_vals)
    mad = np.median(np.abs(E_vals - med))
    if mad > 0:
        good = np.abs(E_vals - med) <= 3 * mad
    else:
        good = np.isclose(E_vals, med, rtol=1e-8, atol=0)
    if not np.any(good):
        good = np.ones(len(E_vals), dtype=bool)
    E_ref = float(np.median(E_vals[good]))

    if not np.isfinite(E_ref):
        raise ValueError("compute_E_ref: invalid E_ref")

    print(f"  s_fit   = {s_fit:.3e}")
    print(f"  n_valid = {mask.sum()} -> {good.sum()}")
    print(f"  E_ref_raw = {E_ref:.6e}")

    # Original E_ref bounds
    E_ref = float(np.clip(abs(E_ref), 15e9, 27e9))
    print(f"  E_ref = {E_ref:.6e}")
    return E_ref


# INVERSE SSPLATE PINN

class InversePINN(nn.Module):

    def __init__(
        self, lb, rb, q0, E_ref, w_data, x_data, v, h,
        N_f, layers=[2, 80, 80, 1], device="cpu"
    ):

        super().__init__()

        self.device = device

        # DOMAIN

        self.lb = torch.tensor(lb, dtype=torch.float32, device=device)

        self.rb = torch.tensor(rb, dtype=torch.float32, device=device)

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

        # LEARNABLE E
        self.hat_E = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

        # NETWORK
        net = []
        for i in range(len(layers) - 2):
            net.append(nn.Linear(layers[i], layers[i + 1]))
            net.append(nn.Tanh())

        net.append(nn.Linear(layers[-2], layers[-1]))
        self.nn = nn.Sequential(*net).to(device)

        # DATA
        self.X_data = torch.tensor(x_data, dtype=torch.float32, device=device)

        self.w_data = torch.tensor(w_data, dtype=torch.float32, device=device).reshape(-1, 1)

        self.resample_collocation()

    # COLLOCATION

    def resample_collocation(self):
        X_data_np = self.X_data.detach().cpu().numpy()
        accepted = []
        while sum(len(z) for z in accepted) < self.N_f:
            n_sample = max(2 * self.N_f, 100)
            x = np.random.uniform(self.lb[0].item(), self.rb[0].item(), n_sample)
            y = np.random.uniform(self.lb[1].item(), self.rb[1].item(), n_sample)
            X_candidate = np.column_stack([x, y])
            dist = np.linalg.norm(
                X_candidate[:, None, :] - X_data_np[None, :, :],
                axis=2
            )
            mask = np.all(dist >= 1e-3, axis=1)
            accepted.append(X_candidate[mask])
        X_f = np.vstack(accepted)[:self.N_f]
        self.X_f = torch.tensor(
            X_f, dtype=torch.float32, device=self.device
        ).requires_grad_(True)

    # FORWARD
    def forward(self, X):
        Xn = (X - self.lb) / (self.rb - self.lb)
        w_raw = self.nn(Xn)
        x = Xn[:, 0:1]
        y = Xn[:, 1:2]
        bc = x * (1 - x) * y * (1 - y)
        w = bc * w_raw
        return Xn, w

    # PDE RESIDUAL
    def compute_residual(self, X):
        X = X.clone().detach().requires_grad_(True)
        Xn, w = self.forward(X)
        
        # First derivatives
        grad1 = torch.autograd.grad(
            w, Xn,
            torch.ones_like(w),
            create_graph=True
        )[0]
        w_x = grad1[:, 0:1]
        w_y = grad1[:, 1:2]
        
        # Second derivatives
        grad_x = torch.autograd.grad(
            w_x, Xn,
            torch.ones_like(w_x),
            create_graph=True
        )[0]

        grad_y = torch.autograd.grad(
            w_y, Xn,
            torch.ones_like(w_y),
            create_graph=True
        )[0]

        w_xx = grad_x[:, 0:1]
        w_yy = grad_y[:, 1:2]

        # Third derivatives
        grad_xx = torch.autograd.grad(
            w_xx, Xn,
            torch.ones_like(w_xx),
            create_graph=True
        )[0]

        grad_yy = torch.autograd.grad(
            w_yy, Xn,
            torch.ones_like(w_yy),
            create_graph=True
        )[0]

        w_xxx = grad_xx[:, 0:1]
        w_xxy = grad_xx[:, 1:2]
        w_yyy = grad_yy[:, 1:2]

        # Fourth derivatives
        grad_xxx = torch.autograd.grad(
            w_xxx, Xn,
            torch.ones_like(w_xxx),
            create_graph=True
        )[0]

        grad_xxy = torch.autograd.grad(
            w_xxy, Xn,
            torch.ones_like(w_xxy),
            create_graph=True
        )[0]

        grad_yyy = torch.autograd.grad(
            w_yyy, Xn,
            torch.ones_like(w_yyy),
            create_graph=True
        )[0]

        w_xxxx = grad_xxx[:, 0:1]
        w_xxyy = grad_xxy[:, 1:2]
        w_yyyy = grad_yyy[:, 1:2]

        biharm = w_xxxx + 2.0 * w_xxyy + w_yyyy

        x = Xn[:, 0:1]
        y = Xn[:, 1:2]

        q_tilde = (
            torch.sin(torch.pi * x)
            * torch.sin(torch.pi * y)
        )

        R = self.hat_E * biharm - q_tilde
        return R

    # BOUNDARY LOSS
    def compute_bc(self, N_b=400):

        xs = torch.linspace(
            self.lb[0].item(),
            self.rb[0].item(),
            N_b,
            device=self.device
        )

        ys = torch.linspace(
            self.lb[1].item(),
            self.rb[1].item(),
            N_b,
            device=self.device
        )

        # Bottom
        Xb_bottom = torch.stack([
            xs,
            torch.full_like(xs, self.lb[1].item())
        ], dim=1).requires_grad_(True)

        # Top
        Xb_top = torch.stack([
            xs,
            torch.full_like(xs, self.rb[1].item())
        ], dim=1).requires_grad_(True)

        # Left
        Xb_left = torch.stack([
            torch.full_like(ys, self.lb[0].item()),
            ys
        ], dim=1).requires_grad_(True)

        # Right
        Xb_right = torch.stack([
            torch.full_like(ys, self.rb[0].item()),
            ys
        ], dim=1).requires_grad_(True)

        # SECOND DERIVATIVES

        def second_derivatives(Xb):
            _, w = self.forward(Xb)

            grad1 = torch.autograd.grad(
                w, Xb,
                grad_outputs=torch.ones_like(w),
                create_graph=True
            )[0]

            w_x = grad1[:, 0:1]
            w_y = grad1[:, 1:2]

            grad_x = torch.autograd.grad(
                w_x, Xb,
                grad_outputs=torch.ones_like(w_x),
                create_graph=True
            )[0]

            grad_y = torch.autograd.grad(
                w_y, Xb,
                grad_outputs=torch.ones_like(w_y),
                create_graph=True
            )[0]

            return grad_x[:, 0:1], grad_y[:, 1:2]

        # TOP / BOTTOM
        w_xx_b, w_yy_b = second_derivatives(Xb_bottom)
        w_xx_t, w_yy_t = second_derivatives(Xb_top)

        My_bottom = self.v * w_xx_b + w_yy_b
        My_top = self.v * w_xx_t + w_yy_t

        L_My = torch.mean(My_bottom**2) + torch.mean(My_top**2)

        # LEFT / RIGHT
        w_xx_l, w_yy_l = second_derivatives(Xb_left)
        w_xx_r, w_yy_r = second_derivatives(Xb_right)

        Mx_left = w_xx_l + self.v * w_yy_l
        Mx_right = w_xx_r + self.v * w_yy_r

        L_Mx = torch.mean(Mx_left**2) + torch.mean(Mx_right**2)
        return L_Mx + L_My

    # LOSS

    def loss(self):
        R = self.compute_residual(self.X_f)
        L_phys = torch.mean(R**2)
        _, bar_w = self.forward(self.X_data)
        w_pred =  bar_w
        L_data = torch.mean(torch.abs(w_pred - self.w_data/(self.U0 / self.hat_E))**3)
        L_bc = self.compute_bc()
        L_total = L_phys + L_data + L_bc
        return L_total, L_phys, L_data, L_bc, w_pred

    # PREDICT W
    def predict_w(self, X):
        X = torch.as_tensor(X, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            _, bar_w = self.forward(X)
            w = (self.U0 / self.hat_E) * bar_w
        return w.detach().cpu().numpy()

    # PREDICT E

    def predict_E(self, X=None):
        E_est = float(self.hat_E.detach().item() * self.E_ref)
        if X is None:
            return E_est
        return np.full(
            (len(X), 1),
            E_est,
            dtype=np.float32
        )

    # TRAINING

    def fit(
        self,
        n_iter=2000,
        X_eval=None,
        W_eval=None,
        E_true=None
    ):

        # Optimize the model while preserving the standard PyTorch mode API.
        self.train()

        optimizer = torch.optim.Adam([
            {"params": self.nn.parameters(), "lr": 1e-3},
            {"params": [self.hat_E], "lr": 1e-3}
        ])

        # HISTORIES
        losses = []
        L_phys_hist = []
        L_data_hist = []
        L_bc_hist = []

        hat_E_hist = []
        E_hist = []

        err_w_hist = []
        err_E_hist = []

        # TRAIN LOOP
        for it in range(n_iter):
            optimizer.zero_grad()
            L_total, L_phys, L_data, L_bc, _ = self.loss()
            L_total.backward()
            optimizer.step()

            # SAVE LOSSES
            losses.append(float(L_total.item()))
            L_phys_hist.append(float(L_phys.item()))
            L_data_hist.append(float(L_data.item()))
            L_bc_hist.append(float(L_bc.item()))

            # SAVE PARAMETERS
            hat_E_hist.append(float(self.hat_E.detach().item()))

            # SAVE ERRORS AT EACH EPOCH
            err_w = eval_w_error( self, X_eval, W_eval)
            E_est, err_E = eval_E_error_L2(self, E_true,)
            err_w_hist.append(float(err_w))
            err_E_hist.append(float(err_E))
            E_hist.append(float(E_est))

            # LOG
            if it % 200 == 0:
                print(
                    f"Iter {it:5d} | "
                    f"L_total={L_total.item():.4e} | "
                    f"L_phys={L_phys.item():.4e} | "
                    f"L_data={L_data.item():.4e} | "
                    f"L_bc={L_bc.item():.4e} | "
                    f"hat_E={self.hat_E.item():.6f} | "
                    f"Err-w={err_w:.3e} | "
                    f"Err-E={err_E:.3e} | "
                    f"E={E_est:.4e}"
                )

        return (
            losses,
            hat_E_hist,
            L_phys_hist,
            L_data_hist,
            L_bc_hist,
            err_w_hist,
            err_E_hist,
            E_hist,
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
        "hat_E_history",
        "err_w_hist",
        "err_E_hist",
        "E_hist",
    ]

    for name in required_histories:

        if name not in run or len(run[name]) != n_iter:
            return False

    required_metrics = [
        "err_u",
        "err_E",
        "E_est",
        "E_ref",
        "time",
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

            err_u_runs = np.array(
                [r["err_u"] for r in records]
            )

            err_E_runs = np.array(
                [r["err_E"] for r in records]
            )

            E_ref_runs = np.array(
                [r["E_ref"] for r in records]
            )

            time_runs = np.array(
                [r["time"] for r in records]
            )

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

            results[noise]["E_ref_mean"].append(
                float(np.mean(E_ref_runs))
            )

            results[noise]["E_ref_std"].append(
                float(np.std(E_ref_runs))
            )

            results[noise]["time_mean"].append(
                float(np.mean(time_runs))
            )

    return results


# CHECKPOINT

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


# MAIN
if __name__ == "__main__":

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
    n_iter = 2000
    layers_state = [2, 50, 50, 1]
    output_path = Path("full_results_ssplate.pkl")

    # FIND DATA DIRECTORY
    data_dir = None
    for root in (Path.cwd(), *Path.cwd().parents):

        candidate = root / "data" / "SSPlate_inverse_data"

        if candidate.is_dir():
            data_dir = candidate
            break

    if data_dir is None:
        raise FileNotFoundError(
            "Cannot find data/SSPlate_inverse_data"
        )

    print("Data directory:", data_dir.resolve())

    # CONFIG
    config = {
        "sizes": sizes,
        "noise_list": noise_list,
        "seed_list": seed_list,
        "noise_rng": "numpy.default_rng",
        "layers": layers_state,
        "N_f": N_f,
        "n_iter": n_iter,
        "v": v,
        "h": h,
        "Lx": Lx,
        "Ly": Ly,
        "q0": q0,
        "E_true": E_true,
    }

    # INITIALIZE / RESUME
    if output_path.exists():

        print("[RESUME] Loading:", output_path.resolve())

        with open(output_path, "rb") as f:
            full_results = pickle.load(f)

        checkpoint_config = dict(full_results.get("config", {}))
        # Legacy SSPlate checkpoints already used the same seeded generator.
        checkpoint_config.setdefault("noise_rng", "numpy.default_rng")

        if checkpoint_config != config:
            raise ValueError(
                "Checkpoint configuration mismatch. "
                "Use another output filename for a new experiment."
            )

        full_results["config"] = config

        n_completed = sum(
            run_completed(run, n_iter)
            for run in full_results["runs"].values()
        )

        print(f"[RESUME] Completed: {n_completed} runs")

    else:

        full_results = {
            "config": config,
            "aggregate_results": {},
            "runs": {},
        }

        print("[NEW] Starting experiment")

    total_runs = len(noise_list) * len(sizes) * len(seed_list)

    print(f"[INFO] Total runs: {total_runs}")

    # MAIN LOOP

    for noise in noise_list:
        for N in sizes:

            # LOAD DATA FOR CURRENT N
            csv_path = (data_dir / f"inverse_input_ssplate_exact_{N}.csv")
            print("Loading:", csv_path.resolve())
            X_full, W_full = load_displacement_data(csv_path, expected_rows=N)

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
                    "\n"
                    + "=" * 70
                    + f"\n[RUN] noise={noise:.2f} | N={N} | seed={seed}\n"
                    + "=" * 70
                )

                # RANDOM SEED
                np.random.seed(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                rng = np.random.default_rng(seed)

                # TRAIN DATA
                X_train = X_full.copy()
                W_clean = W_full.copy()
                
                # ADD NOISE
                W_train = add_truncated_relative_noise(W_clean, noise, rng)
                
                # COMPUTE E_ref
                rms_u = np.sqrt(np.mean(W_clean**2)) + 1e-12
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

                print(f"[INFO] E_ref = {E_ref:.6e}")

                # MODEL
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
                    hat_E_hist,
                    L_phys_hist,
                    L_data_hist,
                    L_bc_hist,
                    err_w_hist,
                    err_E_hist,
                    E_hist,
                ) = model.fit(
                    n_iter=n_iter,
                    X_eval=X_full,
                    W_eval=W_full,
                    E_true=E_true,
                )

                t_elapsed = time.time() - t0

                # PREDICTION GRID
                nx = 100
                ny = 100
                xx = np.linspace(lb[0], rb[0], nx)
                yy = np.linspace(lb[1], rb[1], ny)
                XX, YY = np.meshgrid(xx, yy)
                X_plot = np.column_stack([XX.ravel(), YY.ravel()])

                # FINAL PREDICTIONS
                w_pred = model.predict_w(X_plot)
                E_pred = model.predict_E(X_plot)

                # PDE RESIDUAL - BATCH EVALUATION
                r_batches = []

                for start in range(0, len(X_plot), 200):

                    X_batch = torch.tensor(
                        X_plot[start:start + 200],
                        dtype=torch.float32,
                        device=device
                    )

                    r_batch = model.compute_residual(
                        X_batch
                    ).detach().cpu().numpy()

                    r_batches.append(r_batch)

                r_pred = np.vstack(r_batches)

                # FINAL ERRORS
                err_w = eval_w_error(
                    model,
                    X_full,
                    W_full
                )

                E_est, err_E = eval_E_error_L2(
                    model,
                    E_true,
                )

                print(
                    f"[RESULT] "
                    f"E_ref={E_ref:.3e} | "
                    f"E_est={E_est:.3e} | "
                    f"err_w={err_w:.3e} | "
                    f"err_E={err_E:.3e} | "
                    f"time={t_elapsed:.1f}s"
                )

                # VERIFY HISTORIES
                histories = {
                    "loss_total": losses,
                    "loss_phys": L_phys_hist,
                    "loss_data": L_data_hist,
                    "loss_bc": L_bc_hist,
                    "hat_E_history": hat_E_hist,
                    "err_w_hist": err_w_hist,
                    "err_E_hist": err_E_hist,
                    "E_hist": E_hist,
                }

                for name, values in histories.items():

                    if len(values) != n_iter:
                        raise ValueError(
                            f"{name}: expected {n_iter}, got {len(values)}"
                        )

                # STORE RUN
                full_results["runs"][key] = {

                    # SETUP
                    "noise": noise,
                    "N": N,
                    "seed": seed,
                    "layers": layers_state,
                    "n_iter": n_iter,
                    "device": str(device),
                    "optimizer": "Adam",

                    # PHYSICAL PARAMETERS
                    "E_ref": float(E_ref),
                    "E_true": float(E_true),
                    "q0": q0,
                    "v": v,
                    "h": h,
                    "Lx": Lx,
                    "Ly": Ly,

                    # FINAL METRICS
                    "err_u": float(err_w),
                    "err_w": float(err_w),
                    "err_E": float(err_E),
                    "E_est": float(E_est),
                    "time": float(t_elapsed),

                    # HISTORIES
                    "epoch": np.arange(1, n_iter + 1),

                    "loss_total": np.asarray(losses),
                    "loss_phys": np.asarray(L_phys_hist),
                    "loss_data": np.asarray(L_data_hist),
                    "loss_bc": np.asarray(L_bc_hist),

                    "hat_E_history": np.asarray(hat_E_hist),

                    "E_hist": np.asarray(E_hist),
                    "E_history": np.asarray(E_hist),

                    "err_w_hist": np.asarray(err_w_hist),
                    "err_E_hist": np.asarray(err_E_hist),
                    "err_E_history": np.asarray(err_E_hist),

                    # DATASETS
                    "X_train": X_train,
                    "W_clean": W_clean,
                    "W_train": W_train,

                    "X_full": X_full,
                    "W_full": W_full,

                    # COLLOCATION
                    "X_f": model.X_f.detach().cpu().numpy(),

                    # PREDICTION GRID
                    "X_plot": X_plot,

                    # PREDICTIONS
                    "w_pred": w_pred,
                    "E_pred": E_pred,
                    "r_pred": r_pred,

                    # MODEL WEIGHTS
                    "state_dict": {
                        name: param.detach().cpu().clone()
                        for name, param in model.state_dict().items()
                    },

                    "model_class": model.__class__.__name__,
                }

                # UPDATE AGGREGATE
                full_results["aggregate_results"] = rebuild_aggregate(
                    full_results,
                    noise_list,
                    sizes,
                    seed_list,
                    n_iter
                )

                # SAVE CHECKPOINT AFTER EACH RUN
                save_checkpoint(full_results, output_path)

                n_completed = sum(
                    run_completed(run, n_iter)
                    for run in full_results["runs"].values()
                )

                print(
                    f"[CHECKPOINT] Saved: "
                    f"noise={noise:.2f} | N={N} | seed={seed}"
                )

                print(
                    f"[PROGRESS] {n_completed}/{total_runs} runs"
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
                err_w_runs = [r["err_w"] for r in records]
                err_E_runs = [r["err_E"] for r in records]

                print(
                    f"[SUMMARY] "
                    f"noise={noise:.2f} | "
                    f"N={N} | "
                    f"runs={len(records)}/{len(seed_list)} | "
                    f"err_w={np.mean(err_w_runs):.3e} ± "
                    f"{np.std(err_w_runs):.2e} | "
                    f"err_E={np.mean(err_E_runs):.3e} ± "
                    f"{np.std(err_E_runs):.2e}"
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
    save_checkpoint(full_results, output_path)
    print("Saved:", output_path.resolve())

    # QUICK PLOT
    # results = full_results["aggregate_results"]
    # plt.figure(figsize=(8, 5))
    # for noise in noise_list:
    #     if not results[noise]["N"]:
    #         continue
    #     plt.errorbar(
    #         results[noise]["N"],
    #         results[noise]["err_E_mean"],
    #         yerr=results[noise]["err_E_std"],
    #         marker="o",
    #         capsize=4,
    #         label=f"noise={noise}"
    #     )
    # plt.xscale("log")
    # plt.yscale("log")
    # plt.xlabel("N")
    # plt.ylabel("Relative error of E")
    # plt.legend()
    # plt.grid(True, alpha=0.3)
    # plt.tight_layout()
    # plt.show()
