# %%
import os
import pickle
import time
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from numpy.polynomial import Chebyshev
from scipy.interpolate import UnivariateSpline
from scipy.stats import truncnorm


# set torch device
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
# %%
# matplotlib settings 
mpl.rcParams['figure.figsize'] = (4, 3)  
mpl.rcParams['figure.dpi'] = 150          
# plt.rcParams["font.family"] = "times new roman"

# %%
# seeds 
np.random.seed(0)
torch.manual_seed(0)
torch.set_default_dtype(torch.float32)

# %%
def get_truncated_normal(mean, std, lower_bound, upper_bound, size, rng=None):
    a = (lower_bound - mean) / std
    b = (upper_bound - mean) / std

    samples = truncnorm.rvs(
        a, b,
        loc=mean,
        scale=std,
        size=size,
        random_state=rng
    )
    return samples


def add_truncated_relative_noise(u_clean, noise_level, rng):
    # Preserve this experiment's distribution and truncation parameters.
    samples = get_truncated_normal(
        mean=0,
        std=1,
        lower_bound=-0.3,
        upper_bound=0.3,
        size=u_clean.shape,
        rng=rng,
    )
    return u_clean * (1 + noise_level * samples)

# %%
def load_displacement_data(csv_path, expected_rows=None):
    # Read coordinates and measured fields as float32 column vectors.
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path.resolve()}")
    df = pd.read_csv(csv_path)
    if df.shape[1] < 3:
        raise ValueError(f"{csv_path.name}: expected columns (x, w, psi), got {df.shape}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"{csv_path.name}: expected {expected_rows} rows, got {len(df)}")
    x = df.iloc[:, 0].to_numpy(dtype=np.float32).reshape(-1, 1)
    w = df.iloc[:, 1].to_numpy(dtype=np.float32).reshape(-1, 1)
    psi = df.iloc[:, 2].to_numpy(dtype=np.float32).reshape(-1, 1)
    if not all(np.isfinite(values).all() for values in (x, w, psi)):
        raise ValueError(f"Non-finite values in {csv_path.name}")
    return x, w, psi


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
    return float(num / den)
    
def eval_w_psi_errors(model, X_full, W_full, Psi_full):
    # Reuse one prediction for both deflection and rotation errors.
    W_pred, Psi_pred = model.predict(X_full)
    return rel_L2(W_pred, W_full), rel_L2(Psi_pred, Psi_full)


# %%
def eval_q_error_L2(model, q_true):
    # Evaluate the spatially constant parameter without a coordinate grid.
    estimate = float(model.predict_q())
    error = abs(estimate - q_true) / (abs(q_true) + 1e-12)
    return estimate, float(error)

def compute_q_ref(X_train, w_noisy, psi_noisy, Ks, G, A):

    # CONVERT TO 1D
    x = np.asarray(X_train, dtype=np.float32).reshape(-1)
    w = np.asarray(w_noisy, dtype=np.float32).reshape(-1)
    psi = np.asarray(psi_noisy, dtype=np.float32).reshape(-1)

    # VALIDATE INPUT
    if not (len(x) == len(w) == len(psi)):
        raise ValueError(
            f"Shape mismatch: "
            f"x={x.shape}, w={w.shape}, psi={psi.shape}"
        )
    if len(x) < 4:
        raise ValueError("Need at least 4 data points")

    if not (
        np.isfinite(x).all()
        and np.isfinite(w).all()
        and np.isfinite(psi).all()
    ):
        raise ValueError("Input data contains NaN or Inf")

    # SORT DATA
    idx = np.argsort(x)
    x = x[idx]
    w = w[idx]
    psi = psi[idx]

    # HANDLE DUPLICATE X
    x_unique, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    if len(x_unique) < 4:
        raise ValueError("Too few unique x points for cubic spline")
    w = np.bincount(inverse, weights=w) / counts
    psi = np.bincount(inverse, weights=psi) / counts
    x = x_unique

    # NORMALIZE COORDINATES
    L = x.max() - x.min()
    if L <= 0:
        raise ValueError("Invalid x domain")
    xn = (x - x.min()) / L

    # NORMALIZE W AND PSI
    w_scale = max(float(np.max(np.abs(w))), 1e-20)
    psi_scale = max(float(np.max(np.abs(psi))), 1e-20)
    wn = w / w_scale
    psin = psi / psi_scale

    # SPLINE SMOOTHING
    s_w = max(len(xn) * np.var(wn), 1e-12)
    s_psi = max(len(xn) * np.var(psin), 1e-12)
    try:
        spl_w = UnivariateSpline(xn, wn, s=s_w, k=3)
        spl_psi = UnivariateSpline(xn, psin, s=s_psi, k=3)

        # DERIVATIVES IN PHYSICAL COORDINATES
        w_xx = (w_scale * spl_w.derivative(2)(xn) / L**2)
        psi_x = (psi_scale * spl_psi.derivative(1)(xn) / L)
        if not (
            np.isfinite(w_xx).all()
            and np.isfinite(psi_x).all()
        ):
            raise FloatingPointError(
                "Spline derivatives contain NaN/Inf"
            )

    except Exception as e:
        print(
            "[WARNING] Spline failed. "
            "Using polynomial regression:",
            e
        )

        # FALLBACK: CHEBYSHEV POLYNOMIAL
        degree = min(5, len(xn) - 1)
        poly_w = Chebyshev.fit(xn, wn, deg=degree)
        poly_psi = Chebyshev.fit(xn, psin, deg=degree)
        w_xx = (w_scale * poly_w.deriv(2)(xn) / L**2)
        psi_x = (psi_scale * poly_psi.deriv(1)(xn) / L)

    # POINTWISE Q
    q_point = -Ks * G * A * (psi_x + w_xx)
    
    # REMOVE NaN / INF
    q_valid = np.asarray(q_point, dtype=np.float32).reshape(-1)
    q_valid = q_valid[np.isfinite(q_valid)]

    if q_valid.size == 0:
        raise ValueError(
            "All q estimates are non-finite, "
            "including polynomial fallback."
        )

    # REMOVE OUTLIERS WITH IQR
    q1, q3 = np.percentile(q_valid,[25, 75])
    iqr = q3 - q1
    if iqr > 0:
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        q_filtered = q_valid[
            (q_valid >= lower)
            & (q_valid <= upper)
        ]
        if q_filtered.size == 0:
            q_filtered = q_valid.copy()
    else:
        q_filtered = q_valid.copy()

    # ROBUST Q REFERENCE
    q_ref = float(abs(np.median(q_filtered)))
    if not np.isfinite(q_ref) or q_ref <= 1e-12:
        raise ValueError(f"Invalid q_ref={q_ref:.6e}")
    return q_ref

# %%
class InverseTimoshenkoPINN(nn.Module):
    def __init__(self, L, E, q_ref, I, A, Ks, G,
                 w_data, x_data, psi_data,
                 N_f=5000,
                 layers=[1, 80, 80, 80, 2],
                 device="cpu"):

        super().__init__()
        self.device = device

        # Domain
        self.L = float(L)
        self.lb = torch.tensor([0.0], dtype=torch.float32).to(device)
        self.rb = torch.tensor([self.L], dtype=torch.float32).to(device)

        # Physical parameters
        self.E = float(E)
        self.q_ref = float(q_ref)
        self.I = float(I)
        self.A = float(A)
        self.Ks = float(Ks)
        # self.nu = float(nu)
        self.G = G          # G = E / 2(1+ν) # Corrected line: self.G = G
        self.C_ref = self.G * self.A * self.Ks             # C = G A Ks

        # Primary scalers (theo hnPINN)
        self.w0 = (self.L**2 * self.q_ref)/ self.C_ref
        self.psi0 = (self.L **2 ) / (self.E * self.I)

        # Learnable parameter: hat_q = q / q_ref
        self.hat_q = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

        # Neural network (1 input, 2 outputs: w_bar, psi_bar)
        net = []
        for i in range(len(layers) - 2):
            net.append(nn.Linear(layers[i], layers[i + 1]))
            net.append(nn.Tanh())
        net.append(nn.Linear(layers[-2], layers[-1]))
        self.nn = nn.Sequential(*net).to(device).float()

        # Data
        self.x_data = torch.tensor(x_data, dtype=torch.float32).reshape(-1, 1).to(device)
        self.w_data = torch.tensor(w_data, dtype=torch.float32).reshape(-1, 1).to(device)
        self.psi_data = torch.tensor(psi_data, dtype=torch.float32).reshape(-1, 1).to(device)

        # Collocation points
        self.N_f = N_f
        self.resample_collocation()


    def resample_collocation(self):
        x_f = np.random.uniform(0.0, self.L, self.N_f)    
        self.x_f = torch.tensor(
            x_f, dtype=torch.float32
        ).reshape(-1, 1).to(self.device)    
        self.x_f.requires_grad_(True)

    def forward(self, x):
        return self.nn(x)

    def compute_residual(self, x):
        x_norm = (x - self.lb) / (self.rb - self.lb)
        x_norm.requires_grad_(True)
        out = self.forward(x_norm)
        w_bar = out[:, 0:1]
        psi_bar = out[:, 1:2]

        # Derivative
        w_bar_x = torch.autograd.grad(w_bar, x_norm, torch.ones_like(w_bar), create_graph=True)[0]
        w_bar_xx = torch.autograd.grad(w_bar_x, x_norm, torch.ones_like(w_bar_x), create_graph=True)[0]

        psi_bar_x = torch.autograd.grad(psi_bar, x_norm, torch.ones_like(psi_bar), create_graph=True)[0]
        psi_bar_xx = torch.autograd.grad(psi_bar_x, x_norm, torch.ones_like(psi_bar_x), create_graph=True)[0]

        res1 = ((self.C_ref*self.L) / ((self.E)*self.I*self.q_ref*self.hat_q))*psi_bar_x + w_bar_xx + 1
        res2 = - psi_bar_xx + (self.C_ref*self.L**2)/( self.E*self.I)*psi_bar + self.L*self.q_ref*self.hat_q*w_bar_x

        return res1, res2

    def compute_bc(self):
        x0 = torch.zeros((50,1), dtype=torch.float32, device=self.device, requires_grad=True)
        xL = torch.full((50,1), self.L, dtype=torch.float32, device=self.device, requires_grad=True)

        # normalize
        x0_norm = (x0 - self.lb) / (self.rb - self.lb)
        xL_norm = (xL - self.lb) / (self.rb - self.lb)

        # forward
        out0 = self.forward(x0_norm)
        outL = self.forward(xL_norm)

        w_bar0, psi_bar0 = out0[:,0:1], out0[:,1:2]
        w_barL, psi_barL = outL[:,0:1], outL[:,1:2]

        # w = 0
        L_w = torch.mean(w_bar0**2) + torch.mean(w_barL**2)

        # ψ' = 0
        psi_bar0_x = torch.autograd.grad(psi_bar0, x0_norm, torch.ones_like(psi_bar0), create_graph=True)[0]
        psi_barL_x = torch.autograd.grad(psi_barL, xL_norm, torch.ones_like(psi_barL), create_graph=True)[0]

        L_psi = torch.mean(psi_bar0_x**2) + torch.mean(psi_barL_x**2)

        return L_w + L_psi

    def loss(self):
        # Physics residual
        res1, res2 = self.compute_residual(self.x_f)
        L_phys = torch.mean(res1**2) + torch.mean(res2**2)

        # Data loss
        x_data_norm = (self.x_data - self.lb) / (self.rb - self.lb)
        out_data = self.forward(x_data_norm)
        w_bar_data = out_data[:, 0:1]
        psi_bar_data = out_data[:, 1:2]
        w_pred = (self.w0 * self.hat_q) * w_bar_data
        psi_pred = self.psi0 * psi_bar_data
        L_w = torch.mean(torch.abs((w_pred - self.w_data))**3)
        L_psi = torch.mean(torch.abs((psi_pred - self.psi_data))**3)
        L_data = L_w + L_psi

        # BC loss
        L_bc = self.compute_bc()

        L_total = L_phys + L_data + L_bc
        return L_total, L_phys, L_data, L_bc

    def predict(self, x):
        x = torch.tensor(x, dtype=torch.float32).reshape(-1, 1).to(self.device)

        x_norm = (x - self.lb) / (self.rb - self.lb)

        with torch.no_grad():
            out = self.forward(x_norm)
            w_bar = out[:, 0:1]
            psi_bar = out[:, 1:2]
            w = (self.w0 * self.hat_q) * w_bar
            psi = (self.psi0 ) * psi_bar
        return w.cpu().numpy(), psi.cpu().numpy()

    def predict_q(self):
        # Return the spatially constant physical parameter.
        return self.hat_q.item() * self.q_ref
    
    def fit(
        self,
        n_iter=5000,
        lr=1e-3,
        X_eval=None,
        W_eval=None,
        Psi_eval=None,
        q_true=None
    ):

        # VALIDATE EVALUATION DATA

        # Optimize the model while preserving the standard PyTorch mode API.
        self.train()

        if (
            X_eval is None
            or W_eval is None
            or Psi_eval is None
            or q_true is None
        ):
            raise ValueError(
                "Provide X_eval, W_eval, Psi_eval and q_true"
            )

        # OPTIMIZER
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        # HISTORIES
        losses = []
        hat_q_hist = []
        L_phys_hist = []
        L_data_hist = []
        L_bc_hist = []
        err_w_hist = []
        err_psi_hist = []
        err_q_hist = []
        q_hist = []

        # TRAIN LOOP

        for it in range(n_iter):
            optimizer.zero_grad()
            # COMPUTE LOSS
            L_total, L_phys, L_data, L_bc = self.loss()

            # BACKPROPAGATION
            L_total.backward()
            optimizer.step()

            # SAVE LOSSES
            losses.append(float(L_total.item()))
            L_phys_hist.append(float(L_phys.item()))
            L_data_hist.append( float(L_data.item()))
            L_bc_hist.append(float(L_bc.item()))

            # SAVE hat_q AND q_est
            with torch.no_grad():
                hat_q = float(self.hat_q.detach().item())
                q_est = float(hat_q * self.q_ref)
                err_q = abs(q_est - q_true) / (abs(q_true) + 1e-12)

            hat_q_hist.append(hat_q)
            q_hist.append(q_est)
            err_q_hist.append(float(err_q))

            # EVALUATE W AND PSI ERRORS - EXACT DATA
            err_w, err_psi = eval_w_psi_errors(self, X_eval, W_eval, Psi_eval)

            # SAVE ERRORS AT EVERY EPOCH
            err_w_hist.append(float(err_w))
            err_psi_hist.append(float(err_psi))

            # LOG
            if it % 200 == 0 or it == n_iter - 1:
                print(
                    f"Iter {it:5d} | "
                    f"L_total={L_total.item():.4e} | "
                    f"L_phys={L_phys.item():.4e} | "
                    f"L_data={L_data.item():.4e} | "
                    f"L_bc={L_bc.item():.4e} | "
                    f"err_w={err_w:.4e} | "
                    f"err_psi={err_psi:.4e} | "
                    f"err_q={err_q:.4e} | "
                    f"hat_q={hat_q:.6f} | "
                    f"q_est={q_est:.6e}"
                )

        return (
            losses,
            hat_q_hist,
            L_phys_hist,
            L_data_hist,
            L_bc_hist,
            err_w_hist,
            err_psi_hist,
            err_q_hist,
            q_hist
        )

# CHECK COMPLETED RUN
def is_completed_run(run, n_iter):
    if not isinstance(run, dict):
        return False
    required_histories = [
        "loss_total",
        "loss_phys",
        "loss_data",
        "loss_bc",
        "hat_q_hist",
        "err_w_hist",
        "err_psi_hist",
        "err_q_hist",
        "q_hist",
    ]

    for name in required_histories:
        if name not in run:
            return False
        if len(run[name]) != n_iter:
            return False
    required_metrics = [
        "err_w",
        "err_psi",
        "err_q",
        "q_est",
        "q_ref",
        "time",
        "state_dict",
    ]

    if not all(name in run for name in required_metrics):
        return False

    for name in required_metrics:
        if name == "state_dict":
            continue
        if not np.isfinite(float(run[name])):
            return False
    return True


# ============================================================
# REBUILD AGGREGATE RESULTS
# ============================================================

def rebuild_aggregate(
    full_results,
    noise_list,
    sizes,
    seed_list,
    n_iter
):

    results = {}

    for noise in noise_list:
        results[noise] = {
            "N": [],
            "n_runs": [],

            "err_w_mean": [],
            "err_w_std": [],

            "err_psi_mean": [],
            "err_psi_std": [],

            "err_q_mean": [],
            "err_q_std": [],

            "q_ref_mean": [],
            "q_ref_std": [],

            "time_mean": [],
        }

        for N in sizes:
            records = [
                full_results["runs"][(noise, N, seed)]
                for seed in seed_list
                if is_completed_run(
                    full_results["runs"].get((noise, N, seed)),
                    n_iter
                )
            ]

            if not records:
                continue

            results[noise]["N"].append(N)
            results[noise]["n_runs"].append(len(records))

            for name in (
                "err_w",
                "err_psi",
                "err_q",
                "q_ref",
            ):

                values = np.asarray([run[name] for run in records], dtype=np.float32)
                results[noise][f"{name}_mean"].append(float(np.mean(values)))
                results[noise][f"{name}_std"].append(float(np.std(values)))

            results[noise]["time_mean"].append(
                float(
                    np.mean([
                        run["time"] for run in records
                    ])
                )
            )

    return results


# REBUILD CONVERGENCE DATA

def rebuild_convergence(
    full_results,
    noise_list,
    sizes,
    seed_list,
    n_iter
):

    key = (
        max(noise_list),
        100 if 100 in sizes else sizes[0],
        seed_list[0]
    )

    run = full_results["runs"].get(key)

    if not is_completed_run(run, n_iter):
        return

    full_results["convergence"] = {

        "epoch": run["epoch"],

        "loss_total": run["loss_total"],
        "loss_phys": run["loss_phys"],
        "loss_data": run["loss_data"],
        "loss_bc": run["loss_bc"],

        "hat_q": run["hat_q_hist"],

        "q_ref": run["q_ref"],

        "q_pred": run["q_hist"],

        "err_w": run["err_w_hist"],
        "err_psi": run["err_psi_hist"],
        "err_q": run["err_q_hist"],
    }


# SAVE CHECKPOINT

def save_checkpoint(full_results, output_path):

    temp_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    with open(temp_path, "wb") as f:

        pickle.dump(full_results, f, protocol=pickle.HIGHEST_PROTOCOL)

    os.replace(temp_path, output_path)


# MAIN

if __name__ == "__main__":
    # DEVICE
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    # SEEDS

    seed_list = [0, 1, 2, 3, 4]

    # GEOMETRY / PHYSICS
    v = 0.25
    L = 1.0
    q_true = 1.0
    E = 1e6
    Ks = 5 / 6
    b = 1.0
    h = 1.0
    I = (b * h**3) / 12.0
    A = b * h
    G = E / (2 * (1 + v))
    lb = 0.0
    rb = L

    # SETTINGS
    sizes = [50, 100, 150, 200]
    noise_list = [0, 0.1, 0.15, 0.2]
    N_f = 1001
    n_iter = 2000
    lr = 1e-3
    layers_state = [1, 50, 50, 2]

    # SCRIPT DIRECTORY

    script_dir = (
        Path(__file__).resolve().parent
        if "__file__" in globals()
        else Path.cwd()
    )

    # DATA DIRECTORY
    roots = [
        script_dir,
        *script_dir.parents,
        Path.cwd(),
        *Path.cwd().parents,
    ]

    data_dir = None

    for root in roots:
        candidate = ( root / "data" / "Timoshenko_inverse_data")
        if candidate.is_dir():
            data_dir = candidate
            break

    if data_dir is None:
        raise FileNotFoundError("Cannot find data/Timoshenko_inverse_data")

    print("Data directory:", data_dir.resolve())

    # CHECKPOINT PATH

    output_path = (script_dir / "full_results_qtimoshenko.pkl")

    print("Checkpoint:", output_path.resolve())

    # CONFIG
    config = {

        "sizes": sizes,
        "noise_list": noise_list,
        "seed_list": seed_list,

        "layers": layers_state,

        "N_f": N_f,
        "n_iter": n_iter,

        "L": L,
        "q_true": q_true,

        "E": E,
        "Ks": Ks,

        "b": b,
        "h": h,

        "I": I,
        "A": A,
        "G": G,
        "v": v,
    }

    # INITIALIZE / RESUME

    if output_path.exists():
        print(
            "[RESUME] Loading:",
            output_path.resolve()
        )

        with open(output_path, "rb") as f:

            full_results = pickle.load(f)

        if full_results.get("config") != config:

            raise ValueError(
                "Checkpoint configuration differs. "
                "Use another output filename for a new experiment."
            )

        full_results.setdefault("runs", {})
        full_results.setdefault("aggregate_results", {})
        full_results.setdefault("convergence", None)

        print(
            "[RESUME] Saved runs:",
            len(full_results["runs"])
        )

    else:
        full_results = {
            "config": config,
            "aggregate_results": {},
            "runs": {},
            "convergence": None,
        }

        print("[NEW] Starting experiment")

    total_runs = (
        len(noise_list)
        * len(sizes)
        * len(seed_list)
    )

    print("Total runs:", total_runs)

    # MAIN LOOP

    for noise in noise_list:
        for N in sizes:
            
            # LOAD CSV
            csv_path = (data_dir/ f"inverse_input_timoshenko_exact_{N}.csv")
            X_full, W_full, Psi_full = load_displacement_data(csv_path, expected_rows=N)

            # SORT DATA
            idx = np.argsort(X_full[:, 0])
            X_train_base = X_full[idx]
            W_clean_base = W_full[idx]
            Psi_clean_base = Psi_full[idx]

            print(f"\nLoading: {csv_path.resolve()} | N={N}")

            # SEED LOOP
            for seed in seed_list:
                key = (noise, N, seed)
                
                # SKIP COMPLETED RUN
                existing_run = (full_results["runs"].get(key))

                if is_completed_run(existing_run, n_iter):

                    print(
                        f"[SKIP] noise={noise:.2f} | "
                        f"N={N} | seed={seed}"
                    )

                    continue

                print("\n" + "=" * 70)

                print(
                    f"[RUN] noise={noise:.2f} | "
                    f"N={N} | seed={seed}"
                )

                print("=" * 70)

                # RANDOM SEED
                np.random.seed(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                rng = np.random.default_rng(seed)

                # TRAIN DATA
                X_train = X_train_base.copy()
                W_clean = W_clean_base.copy()
                Psi_clean = Psi_clean_base.copy()

                # ADD NOISE
                # Advance one generator so the two fields receive separate samples.
                W_train = add_truncated_relative_noise(W_clean, noise, rng)
                Psi_train = add_truncated_relative_noise(Psi_clean, noise, rng)

                # CHECK SHAPES
                assert W_train.shape == (N, 1)
                assert Psi_train.shape == (N, 1)

                # COMPUTE q_ref
                q_ref = compute_q_ref(
                    X_train,
                    W_train,
                    Psi_train,
                    Ks,
                    G,
                    A
                )
                q_ref = float(q_ref)
                print(f"[INFO] q_ref = {q_ref:.6e}")

                if (
                    not np.isfinite(q_ref)
                    or abs(q_ref) < 1e-12
                ):

                    raise ValueError(
                        f"Invalid q_ref at run {key}: {q_ref}"
                    )

                # MODEL
                model = InverseTimoshenkoPINN(
                    L=L,
                    E=E,
                    q_ref=q_ref,
                    I=I,
                    A=A,
                    Ks=Ks,
                    G=G,
                    w_data=W_train,
                    x_data=X_train,
                    psi_data=Psi_train,
                    N_f=N_f,
                    layers=layers_state,
                    device=device
                ).to(device)

                # TRAIN

                t0 = time.time()

                (
                    losses,
                    hat_q_hist,
                    L_phys_hist,
                    L_data_hist,
                    L_bc_hist,
                    err_w_hist,
                    err_psi_hist,
                    err_q_hist,
                    q_hist
                ) = model.fit(
                    n_iter=n_iter,
                    lr=lr,
                    X_eval=X_full,
                    W_eval=W_full,
                    Psi_eval=Psi_full,
                    q_true=q_true
                )

                t_elapsed = time.time() - t0

                # VERIFY HISTORIES

                histories = {
                    "loss_total": np.asarray(losses),
                    "hat_q_hist": np.asarray(hat_q_hist),
                    "loss_phys": np.asarray(L_phys_hist),
                    "loss_data": np.asarray(L_data_hist),
                    "loss_bc": np.asarray(L_bc_hist),
                    "err_w_hist": np.asarray(err_w_hist),
                    "err_psi_hist": np.asarray(err_psi_hist),
                    "err_q_hist": np.asarray(err_q_hist),
                    "q_hist": np.asarray(q_hist),
                }

                for name, values in histories.items():

                    if len(values) != n_iter:

                        raise ValueError(
                            f"{name}: expected {n_iter}, "
                            f"got {len(values)}"
                        )

                # PREDICTION GRID

                x_plot = np.linspace(lb, rb, 500, dtype=np.float32).reshape(-1, 1)

                # FINAL PREDICTIONS

                w_pred, psi_pred = model.predict(x_plot)

                q_pred_raw = model.predict_q()

                if torch.is_tensor(q_pred_raw):

                    q_pred_raw = (q_pred_raw.detach().cpu().numpy())

                q_pred = np.asarray(q_pred_raw, dtype=np.float32).reshape(-1)

                if q_pred.size == 1:

                    q_pred = np.full(len(x_plot), q_pred.item(), dtype=np.float32)

                if q_pred.size != len(x_plot):

                    raise ValueError(
                        f"Unexpected predict_q output: "
                        f"{q_pred.shape}"
                    )

                q_pred = q_pred.reshape(-1, 1)

                # FINAL ERRORS
                err_w, err_psi = eval_w_psi_errors(
                    model, X_full, W_full, Psi_full
                )
                q_est = float(model.hat_q.detach().item() * q_ref)
                err_q = float(abs(q_est - q_true) / (abs(q_true) + 1e-12))

                print(
                    f"[RESULT] "
                    f"q_ref={q_ref:.3e} | "
                    f"q_est={q_est:.3e} | "
                    f"err_w={err_w:.2e} | "
                    f"err_psi={err_psi:.2e} | "
                    f"err_q={err_q:.2e} | "
                    f"time={t_elapsed:.1f}s"
                )

                # COLLOCATION POINTS

                collocation = getattr(model, "x_f", None)

                if collocation is None:
                    collocation = getattr(model, "X_f", None)

                if collocation is None:
                    raise AttributeError("Expected model.x_f or model.X_f")

                # STORE RUN

                full_results["runs"][key] = {

                    # SETUP
                    "noise": noise,
                    "N": N,
                    "seed": seed,
                    "layers": layers_state,
                    "N_f": N_f,
                    "n_iter": n_iter,
                    "lr": lr,
                    "device": str(device),

                    # PHYSICAL PARAMETERS
                    "L": float(L),
                    "q_true": float(q_true),
                    "q_ref": q_ref,
                    "q_est": q_est,
                    "E": float(E),
                    "I": float(I),
                    "A": float(A),
                    "G": float(G),
                    "v": float(v),
                    "Ks": float(Ks),
                    "b": float(b),
                    "h": float(h),

                    # FINAL METRICS
                    "err_w": err_w,
                    "err_psi": err_psi,
                    "err_q": err_q,
                    "time": float(t_elapsed),

                    # EPOCH
                    "epoch": np.arange(1,n_iter + 1),

                    # ALL HISTORIES
                    **histories,

                    # HISTORY ALIASES
                    "hat_q_history": histories["hat_q_hist"],
                    "err_w_history": histories["err_w_hist"],
                    "err_psi_history": histories["err_psi_hist"],
                    "err_q_history": histories["err_q_hist"],
                    "q_pred_history": histories["q_hist"],

                    # TRAIN DATA
                    "X_train": X_train,
                    "W_clean": W_clean,
                    "Psi_clean": Psi_clean,
                    "W_train": W_train,
                    "Psi_train": Psi_train,

                    # EXACT DATA
                    "X_full": X_full,
                    "W_full": W_full,
                    "Psi_full": Psi_full,

                    # COLLOCATION
                    "x_f": (collocation.detach().cpu().numpy()),

                    # PREDICTION GRID
                    "x_plot": x_plot,

                    # PREDICTIONS
                    "w_pred": np.asarray(w_pred),
                    "psi_pred": np.asarray(psi_pred),
                    "q_pred": q_pred,

                    # MODEL WEIGHTS
                    "state_dict": {
                        name: param.detach()
                        .cpu().clone()
                        for name, param
                        in model.state_dict().items()
                    },

                    "model_class": (model.__class__.__name__),
                }

                # REBUILD AGGREGATE

                full_results["aggregate_results"] = (
                    rebuild_aggregate(
                        full_results,
                        noise_list,
                        sizes,
                        seed_list,
                        n_iter
                    )
                )

                # REBUILD CONVERGENCE
                rebuild_convergence(
                    full_results,
                    noise_list,
                    sizes,
                    seed_list,
                    n_iter
                )

                # SAVE CHECKPOINT
                save_checkpoint(full_results, output_path)

                n_completed = sum(
                    is_completed_run(r, n_iter)
                    for r in full_results["runs"].values()
                )

                print(
                    f"[CHECKPOINT] Saved {key} | "
                    f"{n_completed}/{total_runs} completed"
                )

            # SUMMARY FOR CURRENT N

            records = [
                full_results["runs"][(noise, N, seed)]
                for seed in seed_list
                if is_completed_run(
                    full_results["runs"].get(
                        (noise, N, seed)
                    ),
                    n_iter
                )
            ]

            if records:

                err_w_runs = [run["err_w"] for run in records]

                err_psi_runs = [run["err_psi"] for run in records]

                err_q_runs = [run["err_q"] for run in records]

                print(
                    f"[SUMMARY] "
                    f"noise={noise:.2f} | "
                    f"N={N} | "
                    f"runs={len(records)}/{len(seed_list)} | "
                    f"err_w={np.mean(err_w_runs):.3e} ± "
                    f"{np.std(err_w_runs):.2e} | "
                    f"err_psi={np.mean(err_psi_runs):.3e} ± "
                    f"{np.std(err_psi_runs):.2e} | "
                    f"err_q={np.mean(err_q_runs):.3e} ± "
                    f"{np.std(err_q_runs):.2e}"
                )

    # FINAL AGGREGATE

    full_results["aggregate_results"] = rebuild_aggregate(
        full_results,
        noise_list,
        sizes,
        seed_list,
        n_iter
    )

    rebuild_convergence(
        full_results,
        noise_list,
        sizes,
        seed_list,
        n_iter
    )

    # FINAL SAVE
    save_checkpoint(full_results, output_path)
    results = full_results["aggregate_results"]
    print("Saved:", output_path.resolve())

    # QUICK PLOT
    # plt.figure(figsize=(8, 5))
    # for noise in noise_list:
    #     if not results[noise]["N"]:
    #         continue
    #     plt.errorbar(
    #         results[noise]["N"],
    #         results[noise]["err_q_mean"],
    #         yerr=results[noise]["err_q_std"],
    #         marker="o",
    #         capsize=4,
    #         label=f"noise={noise}"
    #     )

    # plt.xscale("log")
    # plt.yscale("log")

    # plt.xlabel("N")
    # plt.ylabel("Relative error of q")

    # plt.title("Timoshenko inverse q")

    # plt.legend()
    # plt.grid(True, alpha=0.3)
    # plt.tight_layout()
    # plt.show()


