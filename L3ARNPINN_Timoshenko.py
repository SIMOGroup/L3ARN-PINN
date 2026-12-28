import os
import pickle
import time
from pathlib import Path

import matplotlib as mpl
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
# matplotlib settings (same as your code)
mpl.rcParams['figure.figsize'] = (4, 3)   
mpl.rcParams['figure.dpi'] = 150         
# plt.rcParams["font.family"] = "times new roman"

# %%
np.random.seed(0)
torch.manual_seed(0)
torch.set_default_dtype(torch.float32)

# %%
def get_truncated_normal(mean, std, lower_bound, upper_bound, size, rng=None):
    # Convert the truncation bounds to standard normal coordinates.
    a = (lower_bound - mean) / std
    b = (upper_bound - mean) / std

    samples = truncnorm.rvs(
        a, b,
        loc=mean,
        scale=std,
        size=size,
        random_state=rng,
    )
    return samples


def add_truncated_relative_noise(u_clean, noise_level, rng):
    # Draw a separate relative perturbation for each observed value.
    samples = get_truncated_normal(
        mean=0,
        std=1,
        lower_bound=-0.3,
        upper_bound=0.3,
        size=u_clean.shape,
        rng=rng,
    )

    # Match the float32 displacement and rotation data used by this experiment.
    samples = np.asarray(samples, dtype=np.float32)
    return u_clean * (1 + noise_level * samples)

# %%
#Evaluate w and psi errors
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

def eval_w_psi_errors(model, X_full, W_full, Psi_full):
    # Reuse one prediction for both deflection and rotation errors.
    W_pred_full, Psi_pred_full = model.predict(X_full)
    return rel_L2(W_pred_full, W_full), rel_L2(Psi_pred_full, Psi_full)

# %%
def eval_E_error_L2(model, E_true):
    # Return the estimated Young's modulus and its relative error.
    E_est = model.predict_E()
    err_E = np.abs(E_est - E_true) / np.abs(E_true)

    return E_est, err_E

# %% 
def compute_E_ref(X_train, w_noisy, psi_noisy, Ks, G, A, I):

    idx = np.argsort(X_train.flatten())
    X_train = X_train.flatten()[idx]
    w_noisy = w_noisy.flatten()[idx]
    psi_noisy = psi_noisy.flatten()[idx]
    eps = 1e-6
    # SPLINE SMOOTHING
    s_w = len(X_train) * np.var(w_noisy)
    s_psi = len(X_train) * np.var(psi_noisy)

    spl_w = UnivariateSpline(X_train, w_noisy, s=s_w, k=3)
    spl_psi = UnivariateSpline(X_train, psi_noisy, s=s_psi, k=3)

    # DERIVATIVES (FROM SMOOTH DATA)
    w_x = spl_w.derivative(1)(X_train)
    psi_xx = spl_psi.derivative(2)(X_train)
    psi_val = spl_psi(X_train)

    # POINTWISE ESTIMATION
    E_point = (Ks * G * A * (psi_val + w_x)) / (I * psi_xx)

    # FILTER INVALID POINTS
    mask = np.abs(psi_xx) > eps

    E_valid = E_point[mask]
    psi_xx_valid = psi_xx[mask]

    # remove NaN / inf
    valid_mask = np.isfinite(E_valid)
    E_valid = E_valid[valid_mask]
    psi_xx_valid = psi_xx_valid[valid_mask]


    q1 = np.percentile(E_valid, 25)
    q3 = np.percentile(E_valid, 75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask_iqr = (E_valid > lower) & (E_valid < upper)
    E_valid = E_valid[mask_iqr]
    psi_xx_valid = psi_xx_valid[mask_iqr]

    # WEIGHTED MEDIAN
    weights = np.abs(psi_xx_valid)
    sort_idx = np.argsort(E_valid)
    E_sorted = E_valid[sort_idx]
    w_sorted = weights[sort_idx]
    # cumulative weight
    cumw = np.cumsum(w_sorted)
    cutoff = 0.5 * cumw[-1]
    idx = np.searchsorted(cumw, cutoff)
    E_est = E_sorted[idx]
    return float(E_est)


def load_displacement_data(csv_path):
    # Load position, deflection, and rotation from the first three CSV columns.
    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSV not found: {csv_path.resolve()}"
        )

    df = pd.read_csv(csv_path)

    # Keep column-vector shapes for the PINN input and targets.
    x = df.iloc[:, 0].to_numpy(dtype=np.float32).reshape(-1, 1)
    w = df.iloc[:, 1].to_numpy(dtype=np.float32).reshape(-1, 1)
    psi = df.iloc[:, 2].to_numpy(dtype=np.float32).reshape(-1, 1)

    return x, w, psi


# %%
class InverseTimoshenkoPINN(nn.Module):
    def __init__(self, L, q0, E_ref, I, A, Ks, G,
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
        self.q0 = float(q0)
        self.E_ref = float(E_ref)
        self.I = float(I)
        self.A = float(A)
        self.Ks = float(Ks)
        # self.nu = float(nu)
        self.G = G          # G = E / 2(1+ν) 
        self.C_ref = self.G * self.A * self.Ks             

        # Primary scalers (theo hnPINN)
        self.w0 = (self.L**2 * self.q0)/ self.C_ref
        self.psi0 = (self.L **2 ) / (self.E_ref * self.I)

        # Learnable parameter: hat_E = E / E_ref
        self.hat_E = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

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

        self.x_f = torch.tensor(x_f, dtype=torch.float32).reshape(-1, 1).to(self.device)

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

        res1 = ((self.C_ref*self.L) / ((self.hat_E*self.E_ref)*self.I*self.q0))*psi_bar_x + w_bar_xx + 1
        res2 = - psi_bar_xx + (self.C_ref*self.L**2)/( self.hat_E*self.E_ref*self.I)*psi_bar + self.L*self.q0*w_bar_x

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

        hat_E = self.hat_E
        w_pred = (self.w0 ) * w_bar_data
        psi_pred = (self.psi0 / hat_E) * psi_bar_data

        # loss data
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

            w = (self.w0 ) * w_bar
            psi = (self.psi0 / self.hat_E) * psi_bar

        return w.cpu().numpy(), psi.cpu().numpy()

    def predict_E(self):
        return (self.hat_E.item() * self.E_ref)

    def fit(self, n_iter=5000, lr=1e-3, X_eval=None, W_eval=None, Psi_eval=None, E_true=None,):
        # Optimize the model and return loss, error, and modulus histories.

        # Jointly optimize the network weights and the normalized modulus hat_E.
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        # HISTORIES

        losses = []
        hat_E_hist = []
        L_phys_hist = []
        L_data_hist = []
        L_bc_hist = []

        err_w_hist = []
        err_psi_hist = []
        err_E_hist = []
        E_hist = []

        # TRAIN LOOP

        for it in range(n_iter):

            optimizer.zero_grad()

            L_total, L_phys, L_data, L_bc = self.loss()

            L_total.backward()

            optimizer.step()

            # SAVE LOSSES AND PARAMETERS

            with torch.no_grad():

                losses.append(L_total.item())
                hat_E_hist.append(self.hat_E.item())
                L_phys_hist.append(L_phys.item())
                L_data_hist.append(L_data.item())
                L_bc_hist.append(L_bc.item())

            # SAVE ERRORS AT EVERY EPOCH

            err_w, err_psi = eval_w_psi_errors(self, X_eval, W_eval, Psi_eval)

            E_est, err_E = eval_E_error_L2(self, E_true)

            err_w_hist.append(float(err_w))
            err_psi_hist.append(float(err_psi))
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
                    f"Err-psi={err_psi:.3e} | "
                    f"Err-E={err_E:.3e} | "
                    f"E={E_est:.4e}"
                )

        # RETURN

        return (
            losses,
            hat_E_hist,
            L_phys_hist,
            L_data_hist,
            L_bc_hist,
            err_w_hist,
            err_psi_hist,
            err_E_hist,
            E_hist,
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
        "hat_E_history",
        "err_w_hist",
        "err_psi_hist",
        "err_E_hist",
        "E_hist",
    ]

    for name in required_histories:

        if name not in run:
            return False

        if len(run[name]) != n_iter:
            return False

    required_metrics = [
        "err_w",
        "err_psi",
        "err_E",
        "E_est",
        "time",
        "E_ref",
    ]

    return all(name in run for name in required_metrics)


# REBUILD AGGREGATE RESULTS

def rebuild_aggregate(full_results, noise_list, sizes, seed_list, n_iter):

    results = {}

    for noise in noise_list:

        results[noise] = {
            "N": [],
            "err_w_mean": [],
            "err_w_std": [],
            "err_psi_mean": [],
            "err_psi_std": [],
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
                if is_completed_run(
                    full_results["runs"].get((noise, N, seed)),
                    n_iter
                )
            ]

            if not records:
                continue

            err_w_runs = [r["err_w"] for r in records]
            err_psi_runs = [r["err_psi"] for r in records]
            err_E_runs = [r["err_E"] for r in records]
            time_runs = [r["time"] for r in records]
            E_ref_runs = [r["E_ref"] for r in records]

            results[noise]["N"].append(N)

            results[noise]["err_w_mean"].append(float(np.mean(err_w_runs)))
            results[noise]["err_w_std"].append(float(np.std(err_w_runs)))

            results[noise]["err_psi_mean"].append(float(np.mean(err_psi_runs)))
            results[noise]["err_psi_std"].append(float(np.std(err_psi_runs)))

            results[noise]["err_E_mean"].append(float(np.mean(err_E_runs)))
            results[noise]["err_E_std"].append(float(np.std(err_E_runs)))

            results[noise]["time_mean"].append(float(np.mean(time_runs)))

            results[noise]["E_ref_mean"].append(float(np.mean(E_ref_runs)))
            results[noise]["E_ref_std"].append(float(np.std(E_ref_runs)))

    return results


# UPDATE AGGREGATE AND CONVERGENCE

def update_summaries(full_results, noise_list, sizes, seed_list, n_iter):

    full_results["aggregate_results"] = rebuild_aggregate(
        full_results, noise_list, sizes, seed_list, n_iter
    )

    # Original convergence case: maximum noise, first N, first seed
    key = (max(noise_list), sizes[0], seed_list[0])
    run = full_results["runs"].get(key)

    if is_completed_run(run, n_iter):

        full_results["convergence"] = {
            "epoch": run["epoch"],
            "loss_total": run["loss_total"],
            "loss_phys": run["loss_phys"],
            "loss_data": run["loss_data"],
            "loss_bc": run["loss_bc"],
            "hat_E": run["hat_E_history"],
            "E_ref": run["E_ref"],
            "E_pred": run["E_hist"],
            "err_E": run["err_E_hist"],
            "err_w": run["err_w_hist"],
            "err_psi": run["err_psi_hist"],
        }


# SAVE CHECKPOINT

def save_checkpoint(full_results, output_path):

    temp_path = output_path.with_suffix(".pkl.tmp")

    with open(temp_path, "wb") as f:
        pickle.dump(full_results, f, protocol=pickle.HIGHEST_PROTOCOL)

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

    # GEOMETRY / PHYSICS
    v = 0.25
    L = 1.0
    q0 = 1.0
    E_true = 1e6

    Ks = 5 / 6
    b = 1.0
    h = 1.0

    I = (b * h**3) / 12.0
    A = b * h

    G = E_true / (2 * (1 + v))

    lb = 0.0
    rb = L

    # SETTINGS

    sizes = [50, 100, 150, 200]
    noise_list = [0.0, 0.1, 0.15, 0.2]

    N_f = 1001
    n_iter = 2000
    lr = 1e-3

    layers_state = [1, 50, 50, 2]

    output_path = Path("full_results_timoshenko.pkl")

    # DATA DIRECTORY

    data_dir = None

    for root in (Path.cwd(), *Path.cwd().parents):

        candidate = root / "data" / "Timoshenko_inverse_data"

        if candidate.is_dir():
            data_dir = candidate
            break

    if data_dir is None:
        raise FileNotFoundError(
            "Cannot find data/Timoshenko_inverse_data"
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
        "lr": lr,
        "L": L,
        "q0": q0,
        "E_true": E_true,
        "Ks": Ks,
        "b": b,
        "h": h,
        "I": I,
        "A": A,
        "G": G,
        "v": v,
        "lb": lb,
        "rb": rb,
    }

    # INITIALIZE / RESUME

    if output_path.exists():

        print(f"[RESUME] Loading: {output_path.resolve()}")

        with open(output_path, "rb") as f:
            full_results = pickle.load(f)

        old_config = full_results.get("config", {})

        # Avoid mixing runs generated with different noise streams.
        if old_config.get("noise_rng") != config["noise_rng"]:
            raise ValueError(
                "Checkpoint uses a different noise generator. "
                "Use a different output filename for a new experiment."
            )

        for name, value in config.items():

            if name in old_config and old_config[name] != value:
                raise ValueError(
                    f"Checkpoint config mismatch: {name}. "
                    "Use a different output filename for a new experiment."
                )

        full_results["config"] = config
        full_results.setdefault("runs", {})
        full_results.setdefault("convergence", None)

        n_completed = sum(
            is_completed_run(run, n_iter)
            for run in full_results["runs"].values()
        )

        print(f"[RESUME] Completed runs: {n_completed}")

    else:

        full_results = {
            "config": config,
            "aggregate_results": {},
            "runs": {},
            "convergence": None,
        }

        print("[NEW] Starting new experiment")

    total_runs = len(noise_list) * len(sizes) * len(seed_list)

    print(f"[INFO] Total runs: {total_runs}")

    # MAIN LOOP

    for noise in noise_list:

        for N in sizes:

            # SEEDS

            for seed in seed_list:

                key = (noise, N, seed)

                # SKIP COMPLETED RUN

                existing_run = full_results["runs"].get(key)

                if is_completed_run(existing_run, n_iter):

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
                rng = np.random.default_rng(seed)

                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                # SAMPLE TRAIN DATA

                csv_path = data_dir / f"inverse_input_timoshenko_exact_{N}.csv"

                print("Loading:", csv_path.resolve())

                X_full, W_full, Psi_full = load_displacement_data(csv_path)

                # Apply the same ordering to positions, deflections, and rotations.
                idx = np.argsort(X_full[:, 0])

                X_train = X_full[idx]
                W_clean = W_full[idx]
                Psi_clean = Psi_full[idx]

                # ADD NOISE

                # Advance one generator so the two fields receive separate samples.
                W_train = add_truncated_relative_noise(W_clean, noise, rng)
                Psi_train = add_truncated_relative_noise(
                    Psi_clean, noise, rng
                )

                # COMPUTE E_ref

                E_ref = compute_E_ref(
                    X_train,
                    W_train,
                    Psi_train,
                    Ks,
                    G,
                    A,
                    I
                )

                print(f"[INFO] E_ref = {E_ref:.6e}")

                # MODEL

                model = InverseTimoshenkoPINN(
                    L=L,
                    q0=q0,
                    E_ref=E_ref,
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
                    hat_E_hist,
                    L_phys_hist,
                    L_data_hist,
                    L_bc_hist,
                    err_w_hist,
                    err_psi_hist,
                    err_E_hist,
                    E_hist,
                ) = model.fit(
                    n_iter=n_iter,
                    lr=lr,
                    X_eval=X_full,
                    W_eval=W_full,
                    Psi_eval=Psi_full,
                    E_true=E_true,
                )

                t_elapsed = time.time() - t0

                # VERIFY HISTORIES

                histories = {
                    "loss_total": losses,
                    "hat_E_history": hat_E_hist,
                    "loss_phys": L_phys_hist,
                    "loss_data": L_data_hist,
                    "loss_bc": L_bc_hist,
                    "err_w_hist": err_w_hist,
                    "err_psi_hist": err_psi_hist,
                    "err_E_hist": err_E_hist,
                    "E_hist": E_hist,
                }

                for name, values in histories.items():

                    if len(values) != n_iter:
                        raise ValueError(
                            f"{name}: expected {n_iter}, got {len(values)}"
                        )

                # PREDICTION GRID

                nx = 500

                x_plot = np.linspace(lb, rb, nx).reshape(-1, 1)

                # FINAL PREDICTIONS

                w_pred, psi_pred = model.predict(x_plot)

                E_pred = model.predict_E()

                # PDE RESIDUAL

                x_plot_tensor = torch.tensor(
                    x_plot,
                    dtype=torch.float32,
                    requires_grad=True
                ).to(device)

                res1_pred, res2_pred = [
                    r.detach().cpu().numpy()
                    for r in model.compute_residual(x_plot_tensor)
                ]

                # FINAL ERRORS

                err_w, err_psi = eval_w_psi_errors(
                    model, X_full, W_full, Psi_full
                )

                E_est, err_E = eval_E_error_L2(model, E_true)

                print(
                    f"[RESULT] "
                    f"E_ref={E_ref:.3e} | "
                    f"E_est={E_est:.3e} | "
                    f"err_w={err_w:.2e} | "
                    f"err_psi={err_psi:.2e} | "
                    f"err_E={err_E:.2e} | "
                    f"time={t_elapsed:.1f}s"
                )

                # STORE RUN

                full_results["runs"][key] = {

                    # setup
                    "noise": noise,
                    "N": N,
                    "seed": seed,
                    "layers": layers_state,
                    "N_f": N_f,
                    "n_iter": n_iter,
                    "device": str(device),

                    # physical parameters
                    "E_true": float(E_true),
                    "E_ref": float(E_ref),
                    "v": float(v),
                    "h": float(h),
                    "q0": float(q0),
                    "L": float(L),
                    "Ks": float(Ks),
                    "I": float(I),
                    "A": float(A),
                    "G": float(G),

                    # final metrics
                    "err_w": float(err_w),
                    "err_psi": float(err_psi),
                    "err_E": float(err_E),
                    "E_est": float(E_est),
                    "time": float(t_elapsed),

                    # histories
                    "epoch": np.arange(1, len(losses) + 1),

                    "loss_total": np.array(losses),
                    "loss_phys": np.array(L_phys_hist),
                    "loss_data": np.array(L_data_hist),
                    "loss_bc": np.array(L_bc_hist),

                    "hat_E_history": np.array(hat_E_hist),

                    "E_history": np.array(E_hist),
                    "err_E_history": np.array(err_E_hist),

                    # NEW ERROR HISTORIES
                    "err_w_hist": np.array(err_w_hist),
                    "err_psi_hist": np.array(err_psi_hist),
                    "err_E_hist": np.array(err_E_hist),
                    "E_hist": np.array(E_hist),

                    # datasets
                    "X_train": X_train,
                    "W_clean": W_clean,
                    "Psi_clean": Psi_clean,
                    "W_train": W_train,
                    "Psi_train": Psi_train,

                    "x_full": X_full,
                    "w_full": W_full,
                    "psi_full": Psi_full,

                    # collocation
                    "x_f": model.x_f.detach().cpu().numpy(),

                    # prediction grid
                    "x_plot": x_plot,

                    # predictions
                    "w_pred": w_pred,
                    "psi_pred": psi_pred,
                    "E_pred": E_pred,

                    "res1_pred": res1_pred,
                    "res2_pred": res2_pred,

                    # model state
                    "state_dict": {
                        name: param.detach().cpu().clone()
                        for name, param in model.state_dict().items()
                    },

                    "model_class": model.__class__.__name__,
                }

                # UPDATE AGGREGATE AND CONVERGENCE

                update_summaries(
                    full_results,
                    noise_list,
                    sizes,
                    seed_list,
                    n_iter
                )

                # CHECKPOINT AFTER EACH RUN

                save_checkpoint(full_results, output_path)

                n_completed = sum(
                    is_completed_run(run, n_iter)
                    for run in full_results["runs"].values()
                )

                print(
                    f"[CHECKPOINT] Saved: "
                    f"noise={noise:.2f} | N={N} | seed={seed}"
                )

                print(
                    f"[PROGRESS] {n_completed}/{total_runs} runs completed"
                )

            # SUMMARY FOR CURRENT NOISE AND N

            records = [
                full_results["runs"][(noise, N, seed)]
                for seed in seed_list
                if is_completed_run(
                    full_results["runs"].get((noise, N, seed)),
                    n_iter
                )
            ]

            if records:

                err_w_runs = [r["err_w"] for r in records]
                err_psi_runs = [r["err_psi"] for r in records]
                err_E_runs = [r["err_E"] for r in records]
                time_runs = [r["time"] for r in records]

                print(
                    f"[SUMMARY] "
                    f"noise={noise:.2f} | "
                    f"N={N} | "
                    f"runs={len(records)}/{len(seed_list)} | "
                    f"err_w={np.mean(err_w_runs):.2e} ± "
                    f"{np.std(err_w_runs):.1e} | "
                    f"err_psi={np.mean(err_psi_runs):.2e} ± "
                    f"{np.std(err_psi_runs):.1e} | "
                    f"err_E={np.mean(err_E_runs):.2e} ± "
                    f"{np.std(err_E_runs):.1e} | "
                    f"time={np.mean(time_runs):.1f}s"
                )

    # FINAL AGGREGATE / CONVERGENCE

    update_summaries(
        full_results,
        noise_list,
        sizes,
        seed_list,
        n_iter
    )

    results = full_results["aggregate_results"]

    # FINAL SAVE

    save_checkpoint(full_results, output_path)

    print("\nSaved:", output_path.resolve())


    # QUICK PLOT

    # plt.figure(figsize=(8, 5))

    # for noise in noise_list:

    #     if len(results[noise]["N"]) == 0:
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
    # plt.ylabel("Relative L2 error of E")

    # plt.legend()
    # plt.grid(True)

    # plt.title("E error vs N")
    # plt.tight_layout()
    # plt.show()


