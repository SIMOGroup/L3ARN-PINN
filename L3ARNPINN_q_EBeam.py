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

# RELATIVE L2 ERROR

def load_displacement_data(csv_path, expected_rows=None):
    # Read coordinates and measured fields as float32 column vectors.
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV not found: {csv_path.resolve()}")
    df = pd.read_csv(csv_path)
    if df.shape[1] < 2:
        raise ValueError(f"{csv_path.name}: expected columns (x, u), got {df.shape}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"{csv_path.name}: expected {expected_rows} rows, got {len(df)}")
    x = df.iloc[:, 0].to_numpy(dtype=np.float32).reshape(-1, 1)
    u = df.iloc[:, 1].to_numpy(dtype=np.float32).reshape(-1, 1)
    if not all(np.isfinite(values).all() for values in (x, u)):
        raise ValueError(f"Non-finite values in {csv_path.name}")
    return x, u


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


# EVALUATE U ERROR

def eval_u_error(model, X_full, U_full):
    U_pred_full = model.predict_u(X_full)
    return rel_L2(U_pred_full, U_full)


# EVALUATE Q ERROR

def eval_q_error_L2(model, q_true):
    # Evaluate the spatially constant parameter without a coordinate grid.
    estimate = float(model.predict_q())
    error = abs(estimate - q_true) / (abs(q_true) + 1e-12)
    return estimate, float(error)


# %%
def compute_q_ref(x, u, E, N, I, sigma, eval_on: str = "data"):
    # Ensure numpy arrays
    x = np.asarray(x)
    u = np.asarray(u)

    s_noisy = N * (sigma ** 2) * 50
    # Fit spline (k>=4 for 4th derivative)
    spl = UnivariateSpline(x, u, k=5, s=s_noisy)

    # Evaluate u(4) at points
    x_eval = x if eval_on == "data" else np.linspace(x.min(), x.max(), 400)
    u4 = spl.derivative(4)(x_eval)

    # Compute q_ref
    rms_u4 = np.median(u4)
    q_ref =  E * I * rms_u4
    return q_ref


# %%
class InversePINN(nn.Module):
    def __init__(self, lb, rb, q_ref, E, I, u_data, x_data,
                 N_f=200, layers=[1, 50, 50, 1], device='cpu'):
        super().__init__()
        self.lb = float(lb)
        self.rb = float(rb)
        self.L = float(rb - lb)
        self.q_ref = float(q_ref)
        self.E = float(E)
        self.I = float(I)
        self.device = device
        self.N_f = N_f

        # init collocation
        self.resample_collocation()

        # Scaling factor (nondimensional)
        self.U0 = self.q_ref * (self.L ** 4) / (self.E * self.I)

        
        self.hat_q = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

        # Neural network u
        self.nn = nn.Sequential(
            nn.Linear(1, layers[1]), nn.Tanh(),
            nn.Linear(layers[1], layers[2]), nn.Tanh(),
            nn.Linear(layers[2], 1)
        )

        # Data
        self.x_data = torch.tensor(x_data, dtype=torch.float32).reshape(-1, 1).to(self.device).requires_grad_(True)
        self.u_data = torch.tensor(u_data, dtype=torch.float32).reshape(-1, 1).to(self.device)


    def resample_collocation(self):
        x_f = np.random.uniform(self.lb, self.rb, size=(self.N_f, 1))
        self.x_f = torch.tensor(
            x_f, dtype=torch.float32
        ).to(self.device).requires_grad_(True)

    def forward(self, xi):
        return self.nn(xi) * xi**2 * (1-xi)**2

    def compute_residual(self, x):

        x = x.float()
        xi = ((x - self.lb) / self.L).clone().detach().requires_grad_(True)

        bar_u = self.forward(xi)

        d1 = torch.autograd.grad(bar_u, xi, torch.ones_like(bar_u), create_graph=True)[0]
        d2 = torch.autograd.grad(d1, xi, torch.ones_like(d1), create_graph=True)[0]
        d3 = torch.autograd.grad(d2, xi, torch.ones_like(d2), create_graph=True)[0]
        d4 = torch.autograd.grad(d3, xi, torch.ones_like(d3), create_graph=True)[0]

        L_pde =  d4 - self.hat_q

        return L_pde

    def compute_bc(self):

        xi_lb = torch.tensor([[0.0]], dtype=torch.float32, device=self.device, requires_grad=True)
        xi_rb = torch.tensor([[1.0]], dtype=torch.float32, device=self.device, requires_grad=True)

        # Left
        u_lb = self.forward(xi_lb)
        d1_lb = torch.autograd.grad(u_lb, xi_lb, torch.ones_like(u_lb), create_graph=True)[0]
        d2_lb = torch.autograd.grad(d1_lb, xi_lb, torch.ones_like(d1_lb), create_graph=True)[0]

        # Right
        u_rb = self.forward(xi_rb)
        d1_rb = torch.autograd.grad(u_rb, xi_rb, torch.ones_like(u_rb), create_graph=True)[0]
        d2_rb = torch.autograd.grad(d1_rb, xi_rb, torch.ones_like(d1_rb), create_graph=True)[0]

        # BC: u'' = 0
        L_bc = torch.mean(d2_lb**2) + torch.mean(d2_rb**2)

        return L_bc


    def loss(self):
        # Physics loss
        R = self.compute_residual(self.x_f)
        L_pde = torch.mean(R**2)
        L_bc = self.compute_bc()

        # Data loss
        xi_data = (self.x_data - self.lb) / self.L
        bar_u_data = self.forward(xi_data)
        u_pred = (self.U0 * self.hat_q) * bar_u_data
        L_data = torch.mean((torch.abs(u_pred - self.u_data)**3))

        L_total =  L_pde + L_data 

        return L_total, L_pde, L_bc, L_data

    def predict_u(self, x):
        x_tensor = torch.tensor(x, dtype=torch.float32).reshape(-1, 1).to(self.device)
        xi = (x_tensor - self.lb) / self.L
        with torch.no_grad():
            bar_u_pred = self.forward(xi)
            u_pred = (self.U0 * self.hat_q) * bar_u_pred
        return u_pred.cpu().numpy()

    def predict_q(self):
        # Return the spatially constant physical parameter.
        return self.hat_q.item() * self.q_ref


    def fit(
        self,
        n_iter=2000,
        X_eval=None,
        U_eval=None,
        q_true=None,
        lb=None,
        rb=None
    ):

        # Optimize the model while preserving the standard PyTorch mode API.
        self.train()

        optimizer = torch.optim.Adam(self.parameters(),lr=1e-3)

        # HISTORIES

        losses = []

        L_phys_hist = []
        L_bc_hist = []
        L_data_hist = []

        err_u_hist = []
        err_q_hist = []
        q_hist = []

        # TRAIN LOOP

        for it in range(n_iter):

            optimizer.zero_grad()

            L_total, L_phys, L_bc, L_data = self.loss()

            L_total.backward()

            optimizer.step()

            # SAVE LOSSES

            losses.append(L_total.item())
            L_phys_hist.append(L_phys.item())
            L_bc_hist.append(L_bc.item())
            L_data_hist.append(L_data.item())

            # SAVE ERRORS AT EVERY EPOCH

            err_u = eval_u_error(self,X_eval,U_eval)
            q_est, err_q = eval_q_error_L2(self, q_true)
            err_u_hist.append(float(err_u))
            err_q_hist.append(float(err_q))
            q_hist.append(float(q_est))

            # LOG

            if it % 200 == 0:

                print(
                    f"[Iter {it:5d}] "
                    f"L={L_total.item():>10.3e} | "
                    f"Phys={L_phys.item():>10.3e} | "
                    f"BC={L_bc.item():>10.3e} | "
                    f"Data={L_data.item():>10.3e} | "
                    f"Err-u={err_u:8.3e} | "
                    f"Err-q={err_q:8.3e} | "
                    f"q={q_est:10.4e}"
                )

        # RETURN

        return (
            losses,
            L_phys_hist,
            L_bc_hist,
            L_data_hist,
            err_u_hist,
            err_q_hist,
            q_hist,
        )

# CHECK COMPLETED RUN

def is_completed_run(run, n_iter):

    if not isinstance(run, dict):
        return False

    # REQUIRED HISTORIES

    required_histories = [
        "loss_total",
        "loss_phys",
        "loss_bc",
        "loss_data",
        "err_u_hist",
        "err_q_hist",
        "q_hist",
    ]

    for name in required_histories:

        if name not in run:
            return False

        if len(run[name]) != n_iter:
            return False

    # REQUIRED METRICS

    required_metrics = [
        "err_u",
        "err_q",
        "q_est",
        "q_ref",
        "time",
        "state_dict",
    ]

    for name in required_metrics:

        if name not in run:
            return False

    # VALIDATE FINAL VALUES

    for name in ["err_u", "err_q", "q_est", "q_ref"]:

        if not np.isfinite(float(run[name])):
            return False

    return True


# REBUILD AGGREGATE RESULTS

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

            "err_u_mean": [],
            "err_u_std": [],

            "err_q_mean": [],
            "err_q_std": [],

            "time_mean": [],

            "q_ref_mean": [],
            "q_ref_std": [],
        }

        for N in sizes:

            # LOAD ALL COMPLETED RUNS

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

            if not records:
                continue

            # EXTRACT METRICS
            err_u_runs = np.asarray([r["err_u"] for r in records], dtype=float)
            err_q_runs = np.asarray([r["err_q"] for r in records], dtype=float)
            time_runs = np.asarray([r["time"] for r in records], dtype=float)
            q_ref_runs = np.asarray([r["q_ref"] for r in records], dtype=float)

            # MEAN / STD
            results[noise]["N"].append(N)
            results[noise]["n_runs"].append(len(records))
            results[noise]["err_u_mean"].append(float(np.mean(err_u_runs)))
            results[noise]["err_u_std"].append(float(np.std(err_u_runs)))
            results[noise]["err_q_mean"].append(float(np.mean(err_q_runs)))
            results[noise]["err_q_std"].append(float(np.std(err_q_runs)))
            results[noise]["time_mean"].append(float(np.mean(time_runs)))
            results[noise]["q_ref_mean"].append(float(np.mean(q_ref_runs)))
            results[noise]["q_ref_std"].append(float(np.std(q_ref_runs)))

    return results


# SAVE CHECKPOINT

def save_checkpoint(full_results, output_path):

    # Save to temporary file first
    temp_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    with open(temp_path, "wb") as f:

        pickle.dump(
            full_results,
            f,
            protocol=pickle.HIGHEST_PROTOCOL
        )

    # Atomic replacement
    os.replace(temp_path, output_path)


# MAIN

if __name__ == "__main__":

    # DEVICE

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    # SEEDS

    seed_list = [0, 1, 2, 3, 4]

    # GEOMETRY
    b = 1.0
    h = 0.5
    L = 30.0 * h
    lb, rb = 0.0, L
    I = (b * h**3) / 12.0
    q_true = 1.0
    E = 50e6

    # SETTINGS
    sizes = [50, 100, 150, 200]
    noise_list = [0, 0.1, 0.15, 0.2]
    N_f = 1001
    layers_state = [1, 50, 50, 1]
    n_iter_adam = 2000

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

        candidate = (root / "data" / "EB_inverse_data")

        if candidate.is_dir():

            data_dir = candidate
            break

    if data_dir is None:

        raise FileNotFoundError(
            "Cannot find data/EB_inverse_data"
        )

    print(
        "Data directory:",
        data_dir.resolve()
    )

    # OUTPUT PATH

    output_path = (script_dir / "full_results_qbeam.pkl")

    print(
        "Checkpoint:",
        output_path.resolve()
    )

    # CONFIG
    config = {
        "sizes": sizes,
        "noise_list": noise_list,
        "seed_list": seed_list,
        "layers": layers_state,
        "N_f": N_f,
        "n_iter_adam": n_iter_adam,
        "q_true": q_true,
        "E": E,
        "I": I,
        "lb": lb,
        "rb": rb,
    }

    # INITIALIZE / RESUME
    if output_path.exists():

        print(
            "\n[RESUME] Loading:",
            output_path.resolve()
        )

        with open(output_path, "rb") as f:
            full_results = pickle.load(f)

        # CHECK CONFIG

        old_config = full_results.get("config", {})

        if old_config != config:

            raise ValueError(
                "Checkpoint configuration differs from "
                "the current experiment. "
                "Use another output filename."
            )

        full_results.setdefault("runs", {})

        full_results.setdefault(
            "aggregate_results", {}
        )

        # COUNT COMPLETED RUNS

        n_completed = sum(
            is_completed_run(run, n_iter_adam)
            for run in full_results["runs"].values()
        )

        print(
            f"[RESUME] Completed runs: {n_completed}"
        )

    else:

        full_results = {
            "config": config,
            "aggregate_results": {},
            "runs": {},
        }

        print("\n[NEW] Starting experiment")

    # TOTAL RUNS

    total_runs = (
        len(noise_list)
        * len(sizes)
        * len(seed_list)
    )

    print(
        f"[INFO] Total runs: {total_runs}"
    )

    # MAIN LOOP
    for noise in noise_list:

        for N in sizes:

            # LOAD CSV CORRESPONDING TO N

            csv_path = ( data_dir / f"inverse_input_u_exact_{N}.csv")

            print("Loading:", csv_path.resolve())

            X_full, U_full = load_displacement_data(csv_path, expected_rows=N)

            # SORT BY X

            idx = np.argsort(X_full[:, 0])

            X_train_base = X_full[idx]
            U_clean_base = U_full[idx]

            print(
                f"[DATA] "
                f"X={X_full.shape} | "
                f"U={U_full.shape}"
            )

            # SEED LOOP
            for seed in seed_list:

                key = (noise, N, seed)

                # SKIP COMPLETED RUN

                existing_run = (
                    full_results["runs"].get(key)
                )

                if is_completed_run(
                    existing_run,
                    n_iter_adam
                ):

                    print(
                        f"[SKIP] "
                        f"noise={noise:.2f} | "
                        f"N={N} | "
                        f"seed={seed}"
                    )

                    continue

                print(
                    "\n"
                    + "=" * 70
                    + f"\n[RUN] noise={noise:.2f} "
                    + f"| N={N} | seed={seed}\n"
                    + "=" * 70
                )

                # RANDOM SEED

                np.random.seed(seed)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)
                rng = np.random.default_rng(seed)

                # TRAIN DATA

                X_train = X_train_base.copy()
                U_clean = U_clean_base.copy()

                # ADD NOISE

                U_train = add_truncated_relative_noise(U_clean, noise, rng)

                # COMPUTE q_ref

                q_ref = compute_q_ref(
                    X_train,
                    U_train,
                    E,
                    N,
                    I,
                    noise,
                    eval_on="data"
                )

                q_ref = float(q_ref)

                print(f"[INFO] q_ref = {q_ref:.6e}")

                if (
                    not np.isfinite(q_ref)
                    or q_ref <= 0
                ):

                    print(
                        "[SKIP] Invalid q_ref"
                    )

                    continue

                # MODEL

                model = InversePINN(
                    lb=lb,
                    rb=rb,
                    E=E,
                    q_ref=q_ref,
                    I=I,
                    u_data=U_train,
                    x_data=X_train,
                    N_f=N_f,
                    layers=layers_state,
                    device=device
                ).to(device)

                # TRAIN

                t0 = time.time()

                (
                    losses,
                    L_phys_hist,
                    L_bc_hist,
                    L_data_hist,
                    err_u_hist,
                    err_q_hist,
                    q_hist,
                ) = model.fit(
                    n_iter=n_iter_adam,
                    X_eval=X_full,
                    U_eval=U_full,
                    q_true=q_true,
                    lb=lb,
                    rb=rb,
                )

                t_elapsed = time.time() - t0

                # VERIFY HISTORIES

                histories = {
                    "loss_total": losses,
                    "loss_phys": L_phys_hist,
                    "loss_bc": L_bc_hist,
                    "loss_data": L_data_hist,
                    "err_u_hist": err_u_hist,
                    "err_q_hist": err_q_hist,
                    "q_hist": q_hist,
                }

                for name, values in histories.items():

                    if len(values) != n_iter_adam:

                        raise ValueError(
                            f"{name}: "
                            f"expected {n_iter_adam}, "
                            f"got {len(values)}"
                        )

                # PREDICTION GRID
                X_plot = np.linspace(lb, rb, 1000).reshape(-1, 1)

                # FINAL PREDICTIONS
                u_pred = model.predict_u(X_plot)
                q_pred = model.predict_q()
                if torch.is_tensor(u_pred):
                    u_pred = (u_pred.detach().cpu().numpy())

                if torch.is_tensor(q_pred):
                    q_pred = (q_pred.detach().cpu().numpy())

                u_pred = np.asarray(u_pred)
                q_pred = np.asarray(q_pred)

                # PDE RESIDUAL
                # Evaluate in batches to reduce memory

                r_batches = []

                for start in range(0,len(X_plot),200):

                    X_batch = torch.tensor(
                        X_plot[start:start + 200],
                        dtype=torch.float32,
                        device=device
                    ).requires_grad_(True)

                    r_batch = model.compute_residual(X_batch)

                    r_batches.append(
                        r_batch.detach()
                        .cpu().numpy()
                        .reshape(-1, 1)
                    )

                r_pred = np.vstack(r_batches)

                # FINAL ERRORS
                err_u = float(eval_u_error(model, X_full, U_full))

                q_est, err_q = eval_q_error_L2(model, q_true)

                q_est = float(q_est)
                err_q = float(err_q)

                # VALIDATE ERRORS
                if not all(
                    np.isfinite(x)
                    for x in (
                        err_u,
                        err_q,
                        q_est
                    )
                ):

                    print("[SKIP] Non-finite final errors")

                    continue

                print(
                    f"[RESULT] "
                    f"q_ref={q_ref:.3e} | "
                    f"q_est={q_est:.3e} | "
                    f"err_u={err_u:.2e} | "
                    f"err_q={err_q:.2e} | "
                    f"time={t_elapsed:.1f}s"
                )

                # STORE RUN
                full_results["runs"][key] = {

                    # SETUP
                    "noise": noise,
                    "N": N,
                    "seed": seed,
                    "layers": layers_state,
                    "N_f": N_f,
                    "n_iter_adam": n_iter_adam,

                    # PHYSICAL PARAMETERS
                    "q_ref": q_ref,
                    "q_true": q_true,
                    "E": E,
                    "I": I,
                    "lb": lb,
                    "rb": rb,

                    # FINAL METRICS
                    "err_u": err_u,
                    "err_q": err_q,
                    "q_est": q_est,
                    "time": t_elapsed,

                    # EPOCH
                    "epoch": np.arange(1, n_iter_adam + 1),

                    # LOSS HISTORIES
                    "loss_total": np.asarray(losses),
                    "loss_phys": np.asarray(L_phys_hist),
                    "loss_bc": np.asarray(L_bc_hist),
                    "loss_data": np.asarray(L_data_hist),

                    # ERROR HISTORIES
                    "err_u_hist": np.asarray(err_u_hist),
                    "err_q_hist": np.asarray(err_q_hist),

                    # q HISTORY
                    "q_hist": np.asarray(q_hist),

                    # DATASETS
                    "X_train": X_train,
                    "U_clean": U_clean,
                    "U_train": U_train,
                    "X_full": X_full,
                    "U_full": U_full,

                    # COLLOCATION POINTS
                    "X_f": (model.x_f.detach().cpu().numpy()),

                    # PREDICTION GRID
                    "X_plot": X_plot,

                    # FINAL PREDICTIONS
                    "u_pred": u_pred,
                    "q_pred": q_pred,
                    "r_pred": r_pred,

                    # MODEL WEIGHTS
                    "state_dict": {
                        name: param.detach()
                        .cpu().clone()
                        for name, param
                        in model.state_dict().items()
                    },

                    "model_class": (
                        model.__class__.__name__
                    ),
                }

                # UPDATE AGGREGATE
                full_results["aggregate_results"] = rebuild_aggregate(
                    full_results,
                    noise_list,
                    sizes,
                    seed_list,
                    n_iter_adam
                )

                # SAVE CHECKPOINT AFTER EVERY RUN
                save_checkpoint(full_results, output_path)

                # COUNT COMPLETED RUNS
                n_completed = sum(
                    is_completed_run(run, n_iter_adam)
                    for run in full_results["runs"].values()
                )

                print(
                    f"[CHECKPOINT] Saved: "
                    f"noise={noise:.2f} | "
                    f"N={N} | seed={seed}"
                )

                print(
                    f"[PROGRESS] "
                    f"{n_completed}/{total_runs} runs completed"
                )

            # SUMMARY FOR CURRENT NOISE AND N
            records = [
                full_results["runs"][(noise, N, seed)]
                for seed in seed_list
                if is_completed_run(
                    full_results["runs"].get(
                        (noise, N, seed)
                    ),
                    n_iter_adam
                )
            ]

            if records:

                err_u_runs = np.asarray(
                    [r["err_u"] for r in records]
                )

                err_q_runs = np.asarray(
                    [r["err_q"] for r in records]
                )

                time_runs = np.asarray(
                    [r["time"] for r in records]
                )

                print(
                    f"[SUMMARY] "
                    f"noise={noise:.2f} | "
                    f"N={N} | "
                    f"runs={len(records)}/{len(seed_list)} | "
                    f"err_u={np.mean(err_u_runs):.2e} ± "
                    f"{np.std(err_u_runs):.1e} | "
                    f"err_q={np.mean(err_q_runs):.2e} ± "
                    f"{np.std(err_q_runs):.1e} | "
                    f"time={np.mean(time_runs):.1f}s"
                )

    # FINAL AGGREGATE
    full_results["aggregate_results"] = rebuild_aggregate(
        full_results,
        noise_list,
        sizes,
        seed_list,
        n_iter_adam
    )

    results = full_results["aggregate_results"]

    # FINAL SAVE
    save_checkpoint(full_results,output_path)

    print(
        "\nSaved:",
        output_path.resolve()
    )

    # QUICK PLOT
    # plt.figure(figsize=(8, 5))

    # for noise in noise_list:

    #     if len(results[noise]["N"]) == 0:
    #         continue

    #     plt.errorbar(

    #         results[noise]["N"],

    #         results[noise]["err_q_mean"],

    #         yerr=results[noise]["err_q_std"],

    #         marker="o",

    #         capsize=4,

    #         linewidth=2,

    #         label=f"noise={noise}"
    #     )

    # plt.xscale("log")

    # plt.yscale("log")

    # plt.xlabel("N")

    # plt.ylabel("Relative L2 error of q")

    # plt.legend()

    # plt.grid(
    #     True,
    #     which="both",
    #     linestyle=":",
    #     alpha=0.7
    # )

    # plt.title("q error vs N")

    # plt.tight_layout()

    # plt.show()


