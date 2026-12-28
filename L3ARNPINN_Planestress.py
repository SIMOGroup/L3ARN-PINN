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

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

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
    if df.shape[1] < 4:
        raise ValueError(f"{csv_path.name}: expected columns (x, y, u, v), got {df.shape}")
    if expected_rows is not None and len(df) != expected_rows:
        raise ValueError(f"{csv_path.name}: expected {expected_rows} rows, got {len(df)}")

    X = df.iloc[:, :2].to_numpy(dtype=np.float32)
    U = df.iloc[:, 2].to_numpy(dtype=np.float32).reshape(-1, 1)
    V = df.iloc[:, 3].to_numpy(dtype=np.float32).reshape(-1, 1)
    if not all(np.isfinite(values).all() for values in (X, U, V)):
        raise ValueError(f"Non-finite values in {csv_path.name}")
    return X, U, V


# RELATIVE L2 ERROR

def rel_L2(pred, exact):

    # Detach tensors before converting them to NumPy arrays.
    if torch.is_tensor(pred):
        pred = pred.detach().cpu().numpy()
    if torch.is_tensor(exact):
        exact = exact.detach().cpu().numpy()

    pred = np.asarray(
        pred, dtype=np.float64
    ).reshape(-1)

    exact = np.asarray(
        exact, dtype=np.float64
    ).reshape(-1)

    num = np.linalg.norm(pred - exact)

    den = np.linalg.norm(exact) + 1e-12

    return float(num / den)


# EVALUATE U AND V ERRORS

def eval_uv_error(model, X_full, U_full, V_full):

    u_pred, v_pred = model.predict(X_full)

    err_u = rel_L2(u_pred, U_full)
    err_v = rel_L2(v_pred, V_full)

    return float(err_u), float(err_v)


# EVALUATE E ERROR

def eval_E_error_L2(model, E_true):
    # Return the estimated Young's modulus and its relative error.
    E_est = float(model.predict_E())
    err_E = abs(E_est - E_true) / (abs(E_true) + 1e-12)
    return E_est, float(err_E)


# COMPUTE E_ref

def compute_E_ref_final(
    X,
    U,
    V,
    l,
    nu,
    sigma_noise=0.0,
    mode=1
):

    X = np.asarray(X, dtype=np.float64)

    U = np.asarray(
        U, dtype=np.float64
    ).reshape(-1)

    V = np.asarray(
        V, dtype=np.float64
    ).reshape(-1)

    x = X[:, 0]
    y = X[:, 1]

    # DOMAIN

    L = 2.0 * l

    k = mode * np.pi / L

    # SMOOTHING

    sig = max(float(sigma_noise), 0.01)

    rms_u = np.sqrt(np.mean(U**2)) + 1e-12
    rms_v = np.sqrt(np.mean(V**2)) + 1e-12

    s_u = len(U) * (sig * rms_u)**2
    s_v = len(V) * (sig * rms_v)**2

    spl_u = SmoothBivariateSpline(
        x,
        y,
        U,
        s=s_u,
        kx=3,
        ky=3
    )

    spl_v = SmoothBivariateSpline(
        x,
        y,
        V,
        s=s_v,
        kx=3,
        ky=3
    )

    # RIGHT BOUNDARY

    mask = np.abs(x - l) < 1e-6

    if np.count_nonzero(mask) < 10:

        return np.nan

    yb = np.sort(y[mask])

    # DERIVATIVES

    u_x = spl_u.ev(
        np.full_like(yb, l),
        yb,
        dx=1,
        dy=0
    )

    v_y = spl_v.ev(
        np.full_like(yb, l),
        yb,
        dx=0,
        dy=1
    )

    # STRAIN

    eps = u_x + nu * v_y

    # HARMONIC BASIS

    basis = np.cos(k * yb)

    # PROJECTION

    numerator = np.sum(eps * basis)

    denominator = np.sum(basis**2)

    if denominator < 1e-12:

        return np.nan

    if not np.all(np.isfinite(eps)):

        return np.nan

    A_eps = float(numerator / denominator)

    if not np.isfinite(A_eps) or abs(A_eps) < 1e-12:

        return np.nan

    # E ESTIMATION

    E_ref = float(
        abs((1 - nu**2) / A_eps)
    )

    if not np.isfinite(E_ref) or E_ref <= 0:

        return np.nan

    return E_ref


# INVERSE PLANE STRESS PINN
class InverseElasticityPINN(nn.Module):

    def __init__(
        self,
        X_data,
        U_data,
        V_data,
        lb,
        rb,
        L,
        nu,
        E_ref,
        layers=[2, 50, 50, 2],
        N_f=900,
        device="cpu"
    ):

        super().__init__()

        self.device = torch.device(device)

        # DOMAIN
        self.lb = torch.as_tensor(
            lb,
            dtype=torch.float32,
            device=self.device
        )

        self.rb = torch.as_tensor(
            rb,
            dtype=torch.float32,
            device=self.device
        )

        # PHYSICAL PARAMETERS
        self.nu = float(nu)
        self.E_ref = float(E_ref)
        self.N_f = int(N_f)
        self.L = float(L)

        self.U0 = ((1 - self.nu**2) * self.L**2 / self.E_ref)

        self.V0 = self.U0

        # LEARNABLE E

        self.hat_E = nn.Parameter(torch.tensor([1.0], dtype=torch.float32, device=self.device))

        # NEURAL NETWORK

        net = []

        for i in range(len(layers) - 2):

            net.append(
                nn.Linear(
                    layers[i],
                    layers[i + 1]
                )
            )

            net.append(nn.Tanh())

        net.append(
            nn.Linear(
                layers[-2],
                layers[-1]
            )
        )

        self.nn = nn.Sequential(*net).to(self.device)

        # TRAINING DATA

        self.X_data = torch.as_tensor(
            X_data,
            dtype=torch.float32,
            device=self.device
        )

        self.U_data = torch.as_tensor(
            U_data,
            dtype=torch.float32,
            device=self.device
        ).reshape(-1, 1)

        self.V_data = torch.as_tensor(
            V_data,
            dtype=torch.float32,
            device=self.device
        ).reshape(-1, 1)

        # MASK RIGHT BOUNDARY

        self.mask_bdry = (
            torch.abs(
                self.X_data[:, 0] - self.rb[0]
            ) < 1e-5
        )

        n_boundary = int(
            self.mask_bdry.sum().item()
        )

        print("Boundary points:", n_boundary)

        if n_boundary == 0:

            raise ValueError("CSV has no points on right boundary x=Lx")

        # COLLOCATION
        self.resample_collocation()

    # RESAMPLE COLLOCATION

    def resample_collocation(self):

        x = np.random.uniform(
            self.lb[0].item(),
            self.rb[0].item(),
            self.N_f
        )

        y = np.random.uniform(
            self.lb[1].item(),
            self.rb[1].item(),
            self.N_f
        )

        X_f = np.column_stack([x, y])

        self.X_f = torch.tensor(
            X_f,
            dtype=torch.float32,
            device=self.device
        ).requires_grad_(True)

    # FORWARD
    def forward(self, X):

        Xn = ((X - self.lb) / (self.rb - self.lb))

        uv = self.nn(Xn)

        u = uv[:, 0:1]
        v = uv[:, 1:2]

        return Xn, u, v

    # PDE RESIDUAL
    def compute_residual(self, X):

        X = torch.as_tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )

        if not X.requires_grad:

            X = X.detach().requires_grad_(True)

        Xn, u, v = self.forward(X)

        # FIRST DERIVATIVES

        grad_u = torch.autograd.grad(
            u,
            Xn,
            torch.ones_like(u),
            create_graph=True
        )[0]

        grad_v = torch.autograd.grad(
            v,
            Xn,
            torch.ones_like(v),
            create_graph=True
        )[0]

        u_x = grad_u[:, 0:1]
        u_y = grad_u[:, 1:2]

        v_x = grad_v[:, 0:1]
        v_y = grad_v[:, 1:2]

        # STRESSES

        sxx = self.hat_E * (
            u_x + self.nu * v_y
        )

        syy = self.hat_E * (
            self.nu * u_x + v_y
        )

        txy = (
            self.hat_E
            * (1 - self.nu)
            * (u_y + v_x)
            / 2
        )

        # STRESS DERIVATIVES
        dsxx_dx = torch.autograd.grad(
            sxx,
            Xn,
            torch.ones_like(sxx),
            create_graph=True
        )[0][:, 0:1]

        dsyy_dy = torch.autograd.grad(
            syy,
            Xn,
            torch.ones_like(syy),
            create_graph=True
        )[0][:, 1:2]

        dtxy_dx = torch.autograd.grad(
            txy,
            Xn,
            torch.ones_like(txy),
            create_graph=True
        )[0][:, 0:1]

        dtxy_dy = torch.autograd.grad(
            txy,
            Xn,
            torch.ones_like(txy),
            create_graph=True
        )[0][:, 1:2]

        # EQUILIBRIUM
        div_x = dsxx_dx + dtxy_dy

        div_y = dtxy_dx + dsyy_dy

        return div_x, div_y

    # BOUNDARY CONDITIONS
    def compute_bc(self, N_b=200):

        # RIGHT EDGE: TRACTION

        ys = torch.linspace(
            self.lb[1].item(),
            self.rb[1].item(),
            N_b,
            device=self.device
        )

        xs = torch.full_like(
            ys,
            self.rb[0].item()
        )

        Xr = torch.stack(
            [xs, ys],
            dim=1
        ).requires_grad_(True)

        Xrn, u, v = self.forward(Xr)

        grad_u = torch.autograd.grad(
            u,
            Xrn,
            torch.ones_like(u),
            create_graph=True
        )[0]

        grad_v = torch.autograd.grad(
            v,
            Xrn,
            torch.ones_like(v),
            create_graph=True
        )[0]

        ux = grad_u[:, 0:1]
        uy = grad_u[:, 1:2]

        vx = grad_v[:, 0:1]
        vy = grad_v[:, 1:2]

        sigma_xx = (
            self.hat_E
            * self.L
            * (ux + self.nu * vy)
        )

        tau_xy = (
            self.hat_E
            * self.L
            * (1 - self.nu)
            * (uy + vx)
            / 2
        )

        sigma_true = torch.cos(
            np.pi * ys[:, None]
            / (2 * self.rb[1])
        )

        L_right = torch.mean(
            (sigma_xx - sigma_true)**2
            + tau_xy**2
        )

        # TOP EDGE: FREE

        xs = torch.linspace(
            self.lb[0].item(),
            self.rb[0].item(),
            N_b,
            device=self.device
        )

        ys = torch.full_like(
            xs,
            self.rb[1].item()
        )

        Xt = torch.stack(
            [xs, ys],
            dim=1
        ).requires_grad_(True)

        Xtn, u, v = self.forward(Xt)

        grad_u = torch.autograd.grad(
            u,
            Xtn,
            torch.ones_like(u),
            create_graph=True
        )[0]

        grad_v = torch.autograd.grad(
            v,
            Xtn,
            torch.ones_like(v),
            create_graph=True
        )[0]

        ux = grad_u[:, 0:1]
        uy = grad_u[:, 1:2]

        vx = grad_v[:, 0:1]
        vy = grad_v[:, 1:2]

        sigma_yy = (
            self.hat_E
            * self.L
            * (self.nu * ux + vy)
        )

        tau_xy = (
            self.hat_E
            * self.L
            * (1 - self.nu)
            * (uy + vx)
            / 2
        )

        L_top = torch.mean(
            sigma_yy**2 + tau_xy**2
        )

        # SYMMETRY X=0

        ys = torch.linspace(
            self.lb[1].item(),
            self.rb[1].item(),
            N_b,
            device=self.device
        )

        xs = torch.full_like(
            ys,
            self.lb[0].item()
        )

        Xl = torch.stack(
            [xs, ys],
            dim=1
        )

        _, u, _ = self.forward(Xl)

        L_sym_x = torch.mean(u**2)

        # SYMMETRY Y=0

        xs = torch.linspace(
            self.lb[0].item(),
            self.rb[0].item(),
            N_b,
            device=self.device
        )

        ys = torch.full_like(
            xs,
            self.lb[1].item()
        )

        Xb = torch.stack(
            [xs, ys],
            dim=1
        )

        _, _, v = self.forward(Xb)

        L_sym_y = torch.mean(v**2)

        # TOTAL BC

        L_bc = (
            L_right
            + L_top
            + L_sym_x
            + L_sym_y
        )

        return L_bc

    # LOSS
    def loss(self):

        div_x, div_y = self.compute_residual(self.X_f)

        L_pde = torch.mean(div_x**2 + div_y**2)

        _, u_pred, v_pred = self.forward(self.X_data)

        mask = self.mask_bdry

        Uscale = self.U0 / self.hat_E
        Vscale = self.V0 / self.hat_E

        L_data = torch.mean(
            torch.abs(u_pred[mask] * Uscale - self.U_data[mask])**3
            +
            torch.abs(v_pred[mask] * Vscale - self.V_data[mask])**3
        )

        L_bc = self.compute_bc()

        L_total = L_pde + L_data + L_bc

        return (L_total, L_pde, L_data, L_bc)

    # PREDICT U AND V
    def predict(self, X):

        X = torch.as_tensor(
            X,
            dtype=torch.float32,
            device=self.device
        )

        with torch.no_grad():

            _, u, v = self.forward(X)

            u = (self.U0 / self.hat_E) * u

            v = (self.V0 / self.hat_E) * v

        return (
            u.cpu().numpy(),
            v.cpu().numpy()
        )

    # PREDICT E - SCALAR
    def predict_E(self):

        E_est = (
            self.hat_E.detach().item()
            * self.E_ref
        )

        return float(E_est)

    # TRAIN - SAVE ERRORS AT EVERY EPOCH
    def fit(
        self,
        n_iter=5000,
        X_eval=None,
        U_eval=None,
        V_eval=None,
        E_true=None
    ):

        # Optimize the model while preserving the standard PyTorch mode API.
        self.train()

        if (
            X_eval is None
            or U_eval is None
            or V_eval is None
            or E_true is None
        ):

            raise ValueError(
                "Provide X_eval, U_eval, V_eval and E_true"
            )

        optimizer = torch.optim.Adam([
            {
                "params": self.nn.parameters(),
                "lr": 1e-3
            },
            {
                "params": [self.hat_E],
                "lr": 1e-3
            }
        ])

        # HISTORIES

        losses = []

        hat_E_hist = []

        L_phys_hist = []
        L_data_hist = []
        L_bc_hist = []

        err_u_hist = []
        err_v_hist = []
        err_E_hist = []

        E_hist = []

        # TRAIN LOOP

        for it in range(n_iter):

            optimizer.zero_grad()

            L_total, L_pde, L_data, L_bc = self.loss()

            L_total.backward()

            optimizer.step()

            # SAVE LOSSES

            losses.append(float(L_total.item()))

            L_phys_hist.append(float(L_pde.item()))

            L_data_hist.append(float(L_data.item()))

            L_bc_hist.append(float(L_bc.item()))

            hat_E_hist.append(float(self.hat_E.detach().item()))

            # SAVE ERRORS AFTER EVERY EPOCH

            err_u, err_v = eval_uv_error(
                self,
                X_eval,
                U_eval,
                V_eval
            )

            E_est, err_E = eval_E_error_L2(
                self,
                E_true,
            )

            err_u_hist.append(float(err_u))
            err_v_hist.append(float(err_v))
            err_E_hist.append(float(err_E))

            E_hist.append(float(E_est))

            # LOG

            if it % 200 == 0:

                print(
                    f"[Iter {it:5d}] "
                    f"L={L_total.item():.3e} | "
                    f"PDE={L_pde.item():.3e} | "
                    f"Data={L_data.item():.3e} | "
                    f"BC={L_bc.item():.3e} | "
                    f"hat_E={self.hat_E.item():.6f} | "
                    f"Err-u={err_u:.3e} | "
                    f"Err-v={err_v:.3e} | "
                    f"Err-E={err_E:.3e} | "
                    f"E={E_est:.6e}"
                )


        # RETURN

        return (
            losses,
            hat_E_hist,
            L_phys_hist,
            L_data_hist,
            L_bc_hist,
            err_u_hist,
            err_v_hist,
            err_E_hist,
            E_hist
        )


# CHECK COMPLETED RUN

def run_completed(run, n_iter):

    if not isinstance(run, dict):
        return False

    required = [
        "loss_total",
        "loss_phys",
        "loss_data",
        "loss_bc",
        "hat_E_hist",
        "err_u_hist",
        "err_v_hist",
        "err_E_hist",
        "E_hist"
    ]

    for name in required:

        if name not in run:
            return False

        if len(run[name]) != n_iter:
            return False

    final_metrics = [
        "err_u",
        "err_v",
        "err_E",
        "E_est",
        "E_ref",
        "time"
    ]

    return all(
        name in run
        for name in final_metrics
    )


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
            "err_v_mean": [],
            "err_v_std": [],
            "err_E_mean": [],
            "err_E_std": [],
            "time_mean": [],
            "E_ref_mean": [],
            "E_ref_std": []
        }

        for N in sizes:

            records = [
                full_results["runs"][(noise, N, seed)]
                for seed in seed_list
                if run_completed(
                    full_results["runs"].get(
                        (noise, N, seed)
                    ),
                    n_iter
                )
            ]

            if not records:
                continue

            results[noise]["N"].append(N)

            results[noise]["n_runs"].append(
                len(records)
            )

            for name in [
                "err_u",
                "err_v",
                "err_E",
                "E_ref"
            ]:

                vals = np.array(
                    [r[name] for r in records],
                    dtype=float
                )

                results[noise][f"{name}_mean"].append(
                    float(np.mean(vals))
                )

                results[noise][f"{name}_std"].append(
                    float(np.std(vals))
                )

            results[noise]["time_mean"].append(
                float(
                    np.mean([
                        r["time"] for r in records
                    ])
                )
            )

    return results


# SAVE CHECKPOINT
def save_checkpoint(full_results, output_path):

    temp_path = output_path.with_name(
        output_path.name + ".tmp"
    )

    with open(temp_path, "wb") as f:

        pickle.dump(full_results, f, protocol=pickle.HIGHEST_PROTOCOL)

    os.replace(temp_path, output_path)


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
        sizes[0],
        seed_list[0]
    )

    run = full_results["runs"].get(key)

    if run_completed(run, n_iter):

        full_results["convergence"] = {

            "epoch": run["epoch"],

            "loss_total": run["loss_total"],
            "loss_phys": run["loss_phys"],
            "loss_data": run["loss_data"],
            "loss_bc": run["loss_bc"],

            "E_pred": run["E_hist"],

            "err_u": run["err_u_hist"],
            "err_v": run["err_v_hist"],
            "err_E": run["err_E_hist"]
        }


# MAIN
if __name__ == "__main__":

    # SEEDS

    seed_list = [0, 1, 2, 3, 4]

    # GEOMETRY / PHYSICS

    nu = 0.3

    Lx = 10.0
    Ly = 10.0

    L = Lx

    lb = np.array([0.0, 0.0],dtype=np.float32)

    rb = np.array([Lx, Ly],dtype=np.float32)

    E_true = 70.0

    # SETTINGS

    sizes = [50, 100, 150, 200]

    noise_list = [0.0,0.1,0.15,0.2]

    N_f = 1001

    n_iter = 2000

    layers_state = [2, 50, 50, 2]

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

        candidate = (
            root
            / "data"
            / "PlaneStress_inverse_data"
        )

        if candidate.is_dir():

            data_dir = candidate
            break

    if data_dir is None:

        raise FileNotFoundError(
            "Cannot find data/PlaneStress_inverse_data"
        )

    print(
        "Data directory:",
        data_dir.resolve()
    )

    # OUTPUT PATH

    output_path = (script_dir/ "full_results_planestress.pkl")

    # CONFIG

    config = {

        "sizes": sizes,
        "noise_list": noise_list,
        "seed_list": seed_list,
        "noise_rng": "numpy.default_rng",

        "layers": layers_state,

        "N_f": N_f,
        "n_iter": n_iter,

        "nu": nu,
        "Lx": Lx,
        "Ly": Ly,

        "E_true": E_true,

        "data_source": "PlaneStress_inverse_data/csv_by_N",

        "optimizer": "Adam",

        "lr_nn": 1e-3,
        "lr_E": 1e-3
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
                "Checkpoint configuration mismatch. "
                "Use another filename for a new experiment."
            )

        full_results.setdefault(
            "runs", {}
        )

        full_results.setdefault(
            "aggregate_results", {}
        )

        print(
            "[RESUME] Stored runs:",
            len(full_results["runs"])
        )

    else:

        full_results = {

            "config": config,

            "aggregate_results": {},

            "runs": {},

            "convergence": None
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

            # LOAD CSV CORRESPONDING TO N

            csv_path = ( data_dir / f"inverse_input_planestress_exact_{N}.csv")

            X_full, U_full, V_full = load_displacement_data(csv_path, expected_rows=N)

            print(
                f"\nLoading: {csv_path.resolve()} | "
                f"X={X_full.shape}, "
                f"U={U_full.shape}, "
                f"V={V_full.shape}"
            )

            # SEED LOOP

            for seed in seed_list:

                key = (noise, N, seed)

                # SKIP COMPLETED RUN

                existing_run = full_results["runs"].get(key)

                if run_completed(
                    existing_run,
                    n_iter
                ):

                    print(
                        f"[SKIP] noise={noise:.2f} | "
                        f"N={N} | seed={seed}"
                    )

                    continue

                print(
                    "\n" + "=" * 70
                )

                print(
                    f"[RUN] noise={noise:.2f} | "
                    f"N={N} | seed={seed}"
                )

                print("=" * 70)

                # RANDOM SEED

                np.random.seed(seed)

                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)

                if torch.cuda.is_available():

                    torch.cuda.manual_seed_all(seed)

                # TRAIN DATA FROM CSV

                X_train = X_full.copy()
                U_clean = U_full.copy()
                V_clean = V_full.copy()

                # ADD NOISE
                # Advance one generator so the two fields receive separate samples.
                U_train = add_truncated_relative_noise(U_clean, noise, rng)
                V_train = add_truncated_relative_noise(V_clean, noise, rng)

                # COMPUTE E_ref

                E_ref = compute_E_ref_final(
                    X=X_train,
                    U=U_train,
                    V=V_train,
                    l=L,
                    nu=nu,
                    sigma_noise=noise
                )

                print(
                    f"[INFO] E_ref={E_ref:.6e}"
                )

                if (
                    not np.isfinite(E_ref)
                    or E_ref <= 0
                ):

                    print(
                        "[SKIP] Invalid E_ref. "
                        "Check boundary samples and spline fit."
                    )

                    continue

                # MODEL

                model = InverseElasticityPINN(
                    X_data=X_train,
                    U_data=U_train,
                    V_data=V_train,
                    lb=lb,
                    rb=rb,
                    L=L,
                    nu=nu,
                    E_ref=E_ref,
                    layers=layers_state,
                    N_f=N_f,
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
                    err_u_hist,
                    err_v_hist,
                    err_E_hist,
                    E_hist
                ) = model.fit(
                    n_iter=n_iter,
                    X_eval=X_full,
                    U_eval=U_full,
                    V_eval=V_full,
                    E_true=E_true
                )

                t_elapsed = time.time() - t0

                # VERIFY HISTORIES

                histories = {
                    "loss_total": np.asarray(losses),
                    "loss_phys": np.asarray(L_phys_hist),
                    "loss_data": np.asarray(L_data_hist),
                    "loss_bc": np.asarray(L_bc_hist),
                    "hat_E_hist": np.asarray(hat_E_hist),
                    "err_u_hist": np.asarray(err_u_hist),
                    "err_v_hist": np.asarray(err_v_hist),
                    "err_E_hist": np.asarray(err_E_hist),
                    "E_hist": np.asarray(E_hist)
                }

                for name, values in histories.items():

                    if len(values) != n_iter:

                        raise ValueError(
                            f"{name}: expected {n_iter}, "
                            f"got {len(values)}"
                        )

                # PREDICTION GRID

                x_plot = np.linspace(
                    lb[0],
                    rb[0],
                    100
                )

                y_plot = np.linspace(
                    lb[1],
                    rb[1],
                    100
                )

                XX, YY = np.meshgrid(
                    x_plot,
                    y_plot
                )

                X_plot = np.column_stack([
                    XX.ravel(),
                    YY.ravel()
                ]).astype(np.float32)

                # FINAL PREDICTIONS

                u_pred, v_pred = model.predict(X_plot)

                E_pred = model.predict_E()

                # PDE RESIDUAL

                div_x_batches = []
                div_y_batches = []

                for start in range(
                    0,
                    len(X_plot),
                    500
                ):

                    X_batch = torch.tensor(
                        X_plot[start:start + 500],
                        dtype=torch.float32,
                        device=device
                    ).requires_grad_(True)

                    rx, ry = model.compute_residual(
                        X_batch
                    )

                    div_x_batches.append(
                        rx.detach().cpu().numpy()
                    )

                    div_y_batches.append(
                        ry.detach().cpu().numpy()
                    )

                div_x_pred = np.vstack(
                    div_x_batches
                )

                div_y_pred = np.vstack(
                    div_y_batches
                )

                # FINAL ERRORS

                err_u, err_v = eval_uv_error(
                    model,
                    X_full,
                    U_full,
                    V_full
                )

                E_est, err_E = eval_E_error_L2(
                    model,
                    E_true,
                )

                if not all(
                    np.isfinite(z)
                    for z in (
                        err_u,
                        err_v,
                        err_E,
                        E_est
                    )
                ):

                    print(
                        "[SKIP] Final errors contain NaN/Inf"
                    )

                    continue

                print(
                    f"[RESULT] "
                    f"E_ref={E_ref:.4e} | "
                    f"E_est={E_est:.4e} | "
                    f"Err-u={err_u:.3e} | "
                    f"Err-v={err_v:.3e} | "
                    f"Err-E={err_E:.3e} | "
                    f"time={t_elapsed:.1f}s"
                )

                # STORE RUN

                full_results["runs"][key] = {

                    # SETUP
                    "noise": noise,
                    "N": N,
                    "seed": seed,
                    "n_iter": n_iter,
                    "layers": layers_state,
                    "N_f": N_f,

                    # PHYSICAL PARAMETERS
                    "E_true": float(E_true),
                    "E_ref": float(E_ref),
                    "E_est": float(E_est),
                    "nu": nu,
                    "Lx": Lx,
                    "Ly": Ly,

                    # FINAL METRICS
                    "err_u": float(err_u),
                    "err_v": float(err_v),
                    "err_E": float(err_E),
                    "time": float(t_elapsed),

                    # EPOCH
                    "epoch": np.arange(
                        1,
                        n_iter + 1
                    ),

                    # HISTORIES
                    **histories,

                    # TRAINING DATA
                    "X_train": X_train,
                    "U_clean": U_clean,
                    "V_clean": V_clean,
                    "U_train": U_train,
                    "V_train": V_train,

                    # FULL EXACT DATA
                    "X_full": X_full,
                    "U_full": U_full,
                    "V_full": V_full,

                    # COLLOCATION
                    "X_f": (
                        model.X_f.detach()
                        .cpu().numpy()
                    ),

                    # PREDICTION GRID
                    "X_plot": X_plot,

                    # FINAL PREDICTIONS
                    "u_pred": u_pred,
                    "v_pred": v_pred,
                    "E_pred": E_pred,

                    # PDE RESIDUALS
                    "div_x_pred": div_x_pred,
                    "div_y_pred": div_y_pred,

                    # MODEL WEIGHTS
                    "state_dict": {
                        name: param.detach()
                        .cpu().clone()
                        for name, param
                        in model.state_dict().items()
                    },

                    "model_class": (
                        model.__class__.__name__
                    )
                }

                # UPDATE AGGREGATE

                full_results["aggregate_results"] = rebuild_aggregate(
                    full_results,
                    noise_list,
                    sizes,
                    seed_list,
                    n_iter
                )

                # UPDATE CONVERGENCE

                rebuild_convergence(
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
                    f"[CHECKPOINT] Saved {key} | "
                    f"{n_completed}/{total_runs} completed"
                )

            # SUMMARY

            records = [
                full_results["runs"][(noise, N, seed)]
                for seed in seed_list
                if run_completed(
                    full_results["runs"].get(
                        (noise, N, seed)
                    ),
                    n_iter
                )
            ]

            if records:

                err_u_runs = [
                    r["err_u"] for r in records
                ]

                err_v_runs = [
                    r["err_v"] for r in records
                ]

                err_E_runs = [
                    r["err_E"] for r in records
                ]

                print(
                    f"[SUMMARY] "
                    f"noise={noise:.2f} | "
                    f"N={N} | "
                    f"runs={len(records)}/{len(seed_list)} | "
                    f"Err-u={np.mean(err_u_runs):.3e} | "
                    f"Err-v={np.mean(err_v_runs):.3e} | "
                    f"Err-E={np.mean(err_E_runs):.3e}"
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

    save_checkpoint(
        full_results,
        output_path
    )

    print(
        "\nSaved:",
        output_path.resolve()
    )

    # ========================================================
    # QUICK PLOT
    # ========================================================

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

    # plt.xlabel("Number of training points (N)")
    # plt.ylabel("Relative error of E")

    # plt.legend()
    # plt.grid(True, alpha=0.3)
    # plt.tight_layout()
    # plt.show()
