import torch
import torch.nn as nn
import torch.optim as optim
import uproot
import numpy as np
import pandas as pd
import os
import joblib
import matplotlib
import matplotlib
matplotlib.use('QtAgg')
#import matplotlib.pyplot as plt
#matplotlib.use("Agg")  # Use a non-interactive backend for saving figures
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
# COST: imports for the computational-cost measurements
import time
import platform


class Encoder(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=8, latent_dim=8):
        super(Encoder, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h = torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim=8, hidden_dim=8, output_dim=4):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, z):
        h = torch.relu(self.fc1(z))
        reconstructed = self.fc2(h)
        return reconstructed


class VAE(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=8, latent_dim=8):
        super(VAE, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)
        self.outputlayer = nn.Linear(input_dim, 1)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x, sample=True):
        mu, logvar = self.encoder(x)
        z = self.reparameterize(mu, logvar) if sample else mu
        decoded = self.decoder(z)  # the output from the decoder
        reconstructed = self.outputlayer(decoded)

        return reconstructed, mu, logvar


def loss_function(recon_x, x, mu, logvar):

    reconstruction_loss = nn.MSELoss(reduction="sum")(recon_x, x)
    KLD = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
    total_loss = (reconstruction_loss + KLD)
    return total_loss


from sklearn.model_selection import train_test_split
from scipy.stats import norm
from sklearn.preprocessing import StandardScaler
torch.manual_seed(42)
file = uproot.open("/home/m26_an6685te/Downloads/pythia8317/examples/ml_dataset20.root")
tree = file["t"]
data = tree.arrays(["pt_jet", "pt_leading", "pt_soft_sum", "pt_soft_sum_R06", "ppTruth", "PbPbtruth"],
                   library="np")

############################## VAE MODEL #########################################################
X = np.column_stack([
    data["pt_jet"],
    data["pt_leading"],
    data["pt_soft_sum"],
    data["pt_soft_sum_R06"]
])
# plot this as well to undertand the distribution of the data and make sure this is correct.
# Original truth target
y_truth = data["PbPbtruth"]

# Reference reconstructed jet momentum
pt_reco = data["pt_jet"]

# NEW: Residual learning target
y = y_truth - pt_reco
pp_truth = data["ppTruth"]
entry_index = np.arange(len(y))
X_train, X_temp, y_train, y_temp, pp_train, pp_temp, index_train, index_temp = train_test_split(
    X,
    y,
    pp_truth,
    entry_index,
    test_size=0.30,
    random_state=42
)
X_val, X_test, y_val, y_test, pp_val, pp_truth_test, index_val, index_test = train_test_split(
    X_temp,
    y_temp,
    pp_temp,
    index_temp,
    test_size=0.50,
    random_state=42
)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_val = scaler.transform(X_val)

# Save the scaler so other scripts can use the saved models
joblib.dump(scaler, "x_scaler.pkl")


X_train = torch.tensor(X_train, dtype=torch.float32)
X_val = torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)
y_val = torch.tensor(y_val, dtype=torch.float32).reshape(-1, 1)
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)

vec = torch.rand(4)
print("Random vector:", vec.shape)

vec = vec.unsqueeze(1)
print("Unsqueezed vector:", vec.shape)

vec = vec.unsqueeze(-1)
print("Unsqueezed vector:", vec.shape)
print("X_train shape:", X_train.shape)
print("Actual data shape:", y_train.shape)


###### VAE MODEL ######
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
if device.type == "cuda":
    print("GPU name:", torch.cuda.get_device_name(0))

# ============================================================
# COST: HARDWARE AND SOFTWARE (saved with the cost table)
# ============================================================
cost_env = {
    "device": str(device),
    "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "none (CPU run)",
    "gpu_total_memory_GB": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1) if device.type == "cuda" else 0,
    "cuda_version_of_torch": str(torch.version.cuda),
    "torch_version": torch.__version__,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "python_version": platform.python_version(),
    "cpu_model": platform.processor() or "unknown",
    "cpu_count_visible": os.cpu_count(),
    "slurm_job_id": os.environ.get("SLURM_JOB_ID", "not_in_slurm"),
    "slurm_partition": os.environ.get("SLURM_JOB_PARTITION", "not_in_slurm"),
    "slurm_node": os.environ.get("SLURMD_NODENAME", "not_in_slurm"),
    "slurm_cpus_on_node": os.environ.get("SLURM_CPUS_ON_NODE", "not_in_slurm"),
    "seed": 42,
}
print("\nHARDWARE / SOFTWARE")
for cost_key, cost_value in cost_env.items():
    print(f"{cost_key}: {cost_value}")

cost_rows = []  # one dictionary per model is added to this list


def cost_sync():
    # GPU work is asynchronous: wait for it to finish before reading the clock
    if device.type == "cuda":
        torch.cuda.synchronize()


def cost_peak_mem_mb():
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e6
    return float("nan")


def time_inference(predict_fn, X, n_timing_repeats=20):
    # Returns (mean, std) of the inference time in ms per 1000 events
    with torch.no_grad():
        predict_fn(X)  # warm-up run, not timed
        times = []
        for _ in range(n_timing_repeats):
            cost_sync()
            t0 = time.perf_counter()
            predict_fn(X)
            cost_sync()
            times.append(time.perf_counter() - t0)
    times = np.array(times)
    return times.mean() / len(X) * 1e6, times.std() / len(X) * 1e6

X_train = X_train.to(device)
X_val = X_val.to(device)
X_test = X_test.to(device)
y_test = y_test.to(device)
y_train = y_train.to(device)
y_val = y_val.to(device)

epochs = 1000
learning_rate = 0.01
model = VAE().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
train_losses = []
val_losses = []
best_val_loss = float("inf")
best_epoch = 0
patience = 100
wait = 0

# Shapes printed once, not every epoch
print("\nVAE TENSOR SHAPES")
print("Input:", X_train.shape)
print("Target:", y_train.shape)

# COST: start the VAE training timer
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
cost_sync()
vae_t_start = time.perf_counter()

for epoch in range(epochs):
    model.train()
    total_loss = 0
    optimizer.zero_grad()
    # data.shape[Batch,1,4]X_train test-data.py v=torch.random () vtau=unsqueeze(v) L(lossfunction)v,vtau
    reconstructed, mu, logvar = model(X_train)
    loss = loss_function(reconstructed, y_train, mu, logvar)  # check if the loss function is correct
    loss.backward()
    optimizer.step()
    total_loss += loss.item()
    avg_loss = total_loss / len(y_train)
    train_losses.append(avg_loss)

    model.eval()
    with torch.no_grad():
        reconstructed_val, mu_val, logvar_val = model(X_val, sample=False)
        val_loss = loss_function(
            reconstructed_val, y_val, mu_val, logvar_val
        )
    val_losses.append(val_loss.item() / len(y_val))

    if val_losses[-1] < best_val_loss:
        best_val_loss = val_losses[-1]
        best_epoch = epoch + 1
        wait = 0
        torch.save(model.state_dict(), "vae_best.pth")
    else:
        wait += 1
        if wait >= patience:
            print(
                f"Early stopping at epoch {epoch + 1}")
            break
    if (epoch + 1) % 50 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Train Loss: {avg_loss:.4f}, "
            f"Validation Loss: {val_losses[-1]:.4f}"
        )
# COST: stop the VAE training timer
cost_sync()
vae_train_time_s = time.perf_counter() - vae_t_start
vae_epochs_run = len(train_losses)
vae_time_per_epoch_s = vae_train_time_s / vae_epochs_run
vae_peak_mem_mb = cost_peak_mem_mb()
print(f"VAE training time: {vae_train_time_s:.2f} s "
      f"({vae_time_per_epoch_s * 1000:.2f} ms/epoch, {vae_epochs_run} epochs run, "
      f"peak GPU memory {vae_peak_mem_mb:.1f} MB)")

print(f"Best epoch: {best_epoch}, Best Validation Loss: {best_val_loss:.4f}")
vae_best_epoch = best_epoch  # the MLP loop overwrites best_epoch later

model.load_state_dict(torch.load("vae_best.pth", map_location=device))
model.eval()

# Create training history table
training_history = pd.DataFrame({
    "Epoch": range(1, len(train_losses) + 1),
    "Training_Loss": train_losses,
    "Validation_Loss": val_losses
})

# Display table
print(training_history.to_string(index=False))

# Change the file name each time to prevent rewriting the file!
training_history.to_csv("vae_training_history.csv", index=False)

print("Training history saved!")

# Plot training and validation loss together
plt.figure(figsize=(9, 5))

plt.plot(range(1, len(train_losses) + 1), train_losses, label="Training Loss")
plt.plot(range(1, len(val_losses) + 1), val_losses, label="Validation Loss")
plt.axvline(vae_best_epoch, color="black", linestyle="--", linewidth=1,
            label=f"Best epoch ({vae_best_epoch})")

plt.title("VAE Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss per sample")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("vae_history.png",dpi=300)
plt.show()

##### eval 1 ####
# Evaluate VAE on test data
model.eval()

with torch.no_grad():
    reconstructed_test, mu_test, logvar_test = model(X_test, sample=False)

# Calculate test loss (MSE + KL)
test_loss = loss_function(
    reconstructed_test,
    y_test,
    mu_test,
    logvar_test
)

test_loss = test_loss.item() / len(X_test)
delta_pred = reconstructed_test.cpu().numpy().flatten()
pt_reco_test = data["pt_jet"][index_test]
truth_test = data["PbPbtruth"][index_test]
y_pred = delta_pred + pt_reco_test
rmse = np.sqrt(np.mean((y_pred - truth_test) ** 2))

# COST: VAE parameters, file size and inference time (best model, test set)
vae_params = sum(p.numel() for p in model.parameters())
vae_file_kb = os.path.getsize("vae_best.pth") / 1024
vae_inf_ms, vae_inf_std = time_inference(lambda X_in: model(X_in, sample=False), X_test)
print(f"VAE: {vae_params} parameters, {vae_file_kb:.1f} KB, "
      f"inference {vae_inf_ms:.4f} +- {vae_inf_std:.4f} ms per 1000 events")
cost_rows.append({
    "Model": "VAE", "Training_data": "single file (train/val/test split)",
    "Device": str(device), "Params": vae_params, "Train_events": len(X_train),
    "Train_time_s": vae_train_time_s, "Epochs_run": vae_epochs_run,
    "Time_per_epoch_s": vae_time_per_epoch_s, "Best_epoch": vae_best_epoch,
    "Inference_ms_per_1000": vae_inf_ms, "Inference_std": vae_inf_std,
    "File_KB": vae_file_kb, "Peak_GPU_MB": vae_peak_mem_mb,
    "RMSE_main_GeV": rmse, "RMSE_N40_GeV": np.nan, "RMSE_N80_GeV": np.nan,
})

# Save what the VAE plots need (best-model predictions)
np.savez("vae_results.npz",
         index_test=index_test,
         y_pred=y_pred,
         pp_truth_test=pp_truth_test,
         truth_test=truth_test)

# ============================================================
# PERMUTATION FEATURE IMPORTANCE (PFI) - VAE
# Original stochastic latent sampling is preserved
# ============================================================


# Input features
feature_names = [
    "pt_jet",
    "pt_leading",
    "pt_soft_sum",
    "pt_soft_sum_R06"
]

n_repeats = 30
n_mc = 30

# Output directory
output_dir = "Feature_Importance/VAE"
os.makedirs(output_dir, exist_ok=True)

model.eval()


# ------------------------------------------------------------
# 1. Calculate RMSE using repeated stochastic forward passes
# ------------------------------------------------------------

def calculate_rmse_mc(model, X, y, n_mc=30, seed=42):

    rmse_values = []

    for k in range(n_mc):

        # Use the same sequence of random seeds
        # for baseline and permuted evaluations
        torch.manual_seed(seed + k)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed + k)

        with torch.no_grad():

            reconstructed, mu, logvar = model(X)

            rmse = torch.sqrt(
                torch.mean((reconstructed - y) ** 2)
            ).item()

            rmse_values.append(rmse)

    return np.mean(rmse_values), np.std(rmse_values)


# ------------------------------------------------------------
# 2. Calculate baseline RMSE
# ------------------------------------------------------------

baseline_rmse, baseline_mc_std = calculate_rmse_mc(
    model,
    X_test,
    y_test,
    n_mc=n_mc,
    seed=42
)

print("\nVAE PFI")
print(f"Baseline RMSE: {baseline_rmse:.4f} GeV")
print(f"Variation across MC passes: {baseline_mc_std:.4f} GeV")


# ------------------------------------------------------------
# 3. Permute one feature at a time
# ------------------------------------------------------------

rng = np.random.default_rng(seed=42)

raw_results = []

for feature_idx, feature_name in enumerate(feature_names):

    print(f"\nProcessing feature: {feature_name}")

    for repeat in range(n_repeats):

        # Copy the original test data
        X_permuted = X_test.clone()

        # Generate a random permutation of event indices
        permutation_indices = torch.as_tensor(
            rng.permutation(X_test.shape[0]),
            dtype=torch.long,
            device=X_test.device
        )

        # Shuffle only the selected feature
        X_permuted[:, feature_idx] = X_test[
            permutation_indices, feature_idx
        ]

        # Calculate RMSE with stochastic sampling
        permuted_rmse, permuted_mc_std = calculate_rmse_mc(
            model,
            X_permuted,
            y_test,
            n_mc=n_mc,
            seed=42
        )

        # Feature importance
        importance = permuted_rmse - baseline_rmse

        raw_results.append({

            "Feature": feature_name,
            "Repeat": repeat + 1,
            "Baseline_RMSE": baseline_rmse,
            "Permuted_RMSE": permuted_rmse,
            "Importance": importance,
            "Baseline_MC_Std": baseline_mc_std,
            "Permuted_MC_Std": permuted_mc_std

        })

        print(
            f"Repeat {repeat + 1:02d}: "
            f"RMSE = {permuted_rmse:.4f}, "
            f"Importance = {importance:.4f}"
        )


# ------------------------------------------------------------
# 4. Save individual permutation results
# ------------------------------------------------------------

raw_df = pd.DataFrame(raw_results)

raw_df.to_csv(
    os.path.join(output_dir, "raw_results.csv"),
    index=False
)


# ------------------------------------------------------------
# 5. Calculate mean and standard deviation of importance
# ------------------------------------------------------------

summary_df = (

    raw_df.groupby("Feature")["Importance"]
    .agg(["mean", "std"])
    .reset_index()

)

summary_df.columns = [
    "Feature",
    "Mean_Importance",
    "Std_Importance"
]

summary_df = summary_df.sort_values(
    "Mean_Importance",
    ascending=False
)

summary_df.to_csv(
    os.path.join(output_dir, "summary.csv"),
    index=False
)


# ------------------------------------------------------------
# 6. Calculate normalized importance
# ------------------------------------------------------------

mean_values = summary_df["Mean_Importance"].values

if np.all(mean_values >= 0) and np.sum(mean_values) > 0:

    summary_df["Normalized_Importance"] = (
        mean_values / np.sum(mean_values)
    )

else:

    summary_df["Normalized_Importance"] = np.nan

    print(
        "\nNormalized importance not calculated: "
        "one or more mean importance values are negative."
    )

summary_df.to_csv(
    os.path.join(output_dir, "normalized_importance.csv"),
    index=False
)


# ------------------------------------------------------------
# 7. Plot feature importance
# ------------------------------------------------------------

plt.figure(figsize=(9, 5))

plt.barh(
    summary_df["Feature"],
    summary_df["Mean_Importance"],
    xerr=summary_df["Std_Importance"],
    color="seagreen",
    capsize=4
)

plt.axvline(0, color="black", linewidth=0.9)

plt.xlabel("Increase in Test RMSE [GeV]")
plt.ylabel("Input Feature")
plt.title("VAE Permutation Feature Importance")

plt.gca().invert_yaxis()
plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "feature_importance_plot.png"),
    dpi=300
)

plt.show()


# ------------------------------------------------------------
# 8. Create and save feature importance table
# ------------------------------------------------------------

table_df = summary_df.copy()

table_df["Mean_Importance"] = (
    table_df["Mean_Importance"].map("{:.4f}".format)
)

table_df["Std_Importance"] = (
    table_df["Std_Importance"].map("{:.4f}".format)
)

table_df["Normalized_Importance"] = (
    table_df["Normalized_Importance"].map("{:.4f}".format)
)

fig, ax = plt.subplots(figsize=(10, 3))

ax.axis("off")

table = ax.table(
    cellText=table_df.values,
    colLabels=table_df.columns,
    loc="center",
    cellLoc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1.2, 1.7)

for (row, col), cell in table.get_celld().items():

    if row == 0:
        cell.set_facecolor("darkgreen")
        cell.set_text_props(color="white", weight="bold")
    else:
        cell.set_facecolor("#E8F3E8")

plt.title(
    "VAE Feature Importance",
    pad=15
)

plt.tight_layout()

plt.savefig(
    os.path.join(output_dir, "feature_importance_table.png"),
    dpi=300
)

plt.show()


print("\nVAE PFI completed.")
print("Results saved in:", output_dir)
print(summary_df)



print(f"Test loss (MSE + KL): {test_loss:.6f}")

# ============================================================
# BASELINE RESIDUAL: 2D HISTOGRAM
# ============================================================
# Plotting Stage 1 only

vae_predictions = reconstructed_test

# Save VAE predictions to a separate ROOT file
vae_predictions_np = vae_predictions.detach().cpu().numpy().flatten()

with uproot.recreate("VAE_predictions.root") as root_file:
    root_file["t"] = {
        "entry_index": index_test,
        "VAE_delta": vae_predictions_np
    }

print("VAE predictions saved successfully!")

######## STAGE 1 VAE RESIDUALS ########

vae_residuals = (
    truth_test - y_pred) / pp_truth_test

# Baseline residuals
baseline_residuals = (data["PbPbtruth"][index_test] - pp_truth_test) / pp_truth_test

# Stage 1 VAE residuals
model_residual = vae_residuals

######## STAGE 1 VAE: 2D RESIDUAL ########

# ============================================================
# BASELINE RESIDUAL: 2D HISTOGRAM
# ============================================================

# Scientific figure style (same as loss-function plot)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans"],
    "mathtext.fontset": "dejavusans",

    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,

    "axes.linewidth": 0.9,
    "axes.edgecolor": "0.35",

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,

    "figure.facecolor": "white",
    "axes.facecolor": "white",

    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Create figure
fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    pp_truth_test,
    baseline_residuals,
    bins=50,
    range=[[0, 500], [-5, 5]],
    cmap="plasma",
    norm=colors.LogNorm(vmin=1)
)

# Zero-residual reference line
ax.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=1.2,
    alpha=0.7
)

# Axis labels and title
ax.set_xlabel(r"$p_T^{\mathrm{ppTruth}}$ [GeV]")
ax.set_ylabel(
    r"$(p_T^{\mathrm{PbPb}} - p_T^{\mathrm{ppTruth}})/p_T^{\mathrm{ppTruth}}$"
)
ax.set_title("Baseline Residual", loc="center", pad=10)

# Colorbar
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

# Tick formatting
ax.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True
)

# No grid
ax.grid(False)

fig.tight_layout()

# Save figure
fig.savefig("Baseline_residual.png", dpi=300)

plt.show()

# FIGURE 2: ML RESIDUAL

# Compare actual PbPb truth with neural network predictions

fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    pp_truth_test,
    model_residual,
    bins=50,
    range=[[0, 500], [-5, 5]],
    cmap="plasma",
    norm=colors.LogNorm(vmin=1)
)

ax.axhline(0, color="black", linestyle="--", alpha=0.7)

ax.set_xlabel(r"PPTruth [GeV]")
ax.set_ylabel(r"$(p_T^{\mathrm{PbPb}} - p_T^{\mathrm{VAE}})/p_T^{\mathrm{ppTruth}}$")
ax.set_title("VAE residuals")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

plt.tight_layout()
fig.savefig("VAE_residual.png", dpi=300)
plt.show()


pt_min, pt_max = 50, 110

mask_vae = (
    (pp_truth_test >= pt_min) &
    (pp_truth_test <= pt_max)
)

vae_residual_selected = model_residual[mask_vae]

vae_residual_selected = vae_residual_selected[
    np.isfinite(vae_residual_selected)
]

print("Selected VAE events:", len(vae_residual_selected))

####################### MLP MODEL ##############################################################

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(4, 8)
        self.fc2 = nn.Linear(8, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x


regression_model = SimpleMLP().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(regression_model.parameters(), lr=0.01)
train_losses = []
val_losses = []
num_epochs = 1000
best_val_loss = float("inf")
best_epoch = 0
patience = 100
wait = 0

# Shapes printed once, not every epoch
print("\nMLP TENSOR SHAPES")
print("Input:", X_train.shape)
print("Target:", y_train.shape)

# COST: start the MLP training timer
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
cost_sync()
mlp_t_start = time.perf_counter()

for epoch in range(num_epochs):
    regression_model.train()
    predictions = regression_model(X_train)

    loss = criterion(predictions, y_train)
    optimizer.zero_grad()  # delets the gradiants from the previous step
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item())  # saving the loss

    # validation
    regression_model.eval()
    with torch.no_grad():
        val_predictions = regression_model(X_val)
        val_loss = criterion(val_predictions, y_val)
    val_losses.append(val_loss.item())

    if val_loss.item() < best_val_loss:
        best_val_loss = val_loss.item()
        best_epoch = epoch + 1
        wait = 0
        torch.save(regression_model.state_dict(), "mlp_best.pth")
    else:
        wait += 1
        if wait >= patience:
            print(f"Early stopping at epoch {epoch + 1}")
            break
    if (epoch + 1) % 50 == 0:
        print(f"Epoch [{epoch + 1}/ {num_epochs}], Train Loss {loss.item():.4f}, Validation Loss : {val_loss.item():.4f}")

# COST: stop the MLP training timer
cost_sync()
mlp_train_time_s = time.perf_counter() - mlp_t_start
mlp_epochs_run = len(train_losses)
mlp_time_per_epoch_s = mlp_train_time_s / mlp_epochs_run
mlp_peak_mem_mb = cost_peak_mem_mb()
print(f"MLP training time: {mlp_train_time_s:.2f} s "
      f"({mlp_time_per_epoch_s * 1000:.2f} ms/epoch, {mlp_epochs_run} epochs run, "
      f"peak GPU memory {mlp_peak_mem_mb:.1f} MB)")

print(f"Best epoch: {best_epoch}, best validation loss: {best_val_loss:.4f}")
mlp_best_epoch = best_epoch

regression_model.load_state_dict(torch.load("mlp_best.pth", map_location=device))
regression_model.eval()

# Create training history table
mlp_training_history = pd.DataFrame({
    "Epoch": range(1, len(train_losses) + 1),
    "Training_Loss": train_losses,
    "Validation_Loss": val_losses
})
print(mlp_training_history.to_string(index=False))
mlp_training_history.to_csv("mlp_training_history.csv", index=False)
print("Training history saved!")
###################################################################
############### SAVE THE LOSS FUNCTION!!!! ########################
# Plot training and validation loss together
# Scientific figure style
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans"],
    "mathtext.fontset": "dejavusans",

    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,

    "axes.linewidth": 0.9,
    "axes.edgecolor": "0.35",

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,

    "figure.facecolor": "white",
    "axes.facecolor": "white",

    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Plot training and validation loss
fig, ax = plt.subplots(figsize=(9, 5))

epochs = range(1, len(train_losses) + 1)

ax.plot(epochs, train_losses,
        label="Training Loss", linewidth=1.5)

ax.plot(epochs, val_losses,
        label="Validation Loss", linewidth=1.5)

ax.axvline(mlp_best_epoch, color="black", linestyle="--", linewidth=1,
           label=f"Best epoch ({mlp_best_epoch})")

ax.set_title("MLP Training vs Validation Loss", loc="center", pad=10)
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")

ax.legend(frameon=False)
# comment out if you want to remove the background lines
ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.6)

ax.tick_params(axis="both", which="both",
               direction="in", top=True, right=True)

fig.tight_layout()

# Save figure
fig.savefig("MLP_MSE.png", dpi=300)

plt.show()

####################################################################
########################## TESTING ##########################
# evaluation
regression_model.eval()
with torch.no_grad():
    test_predictions = regression_model(X_test)
test_loss = criterion(test_predictions, y_test)
test_mse = test_loss.item()
test_rmse = np.sqrt(test_mse)
delta_pred_mlp = test_predictions.detach().cpu().numpy().flatten()

pt_reco_test_mlp = data["pt_jet"][index_test]

y_pred_mlp = pt_reco_test_mlp + delta_pred_mlp

truth_test_mlp = data["PbPbtruth"][index_test]

# COST: MLP parameters, file size and inference time (best model, test set)
mlp_rmse_gev = np.sqrt(np.mean((y_pred_mlp - truth_test_mlp) ** 2))
mlp_params = sum(p.numel() for p in regression_model.parameters())
mlp_file_kb = os.path.getsize("mlp_best.pth") / 1024
mlp_inf_ms, mlp_inf_std = time_inference(lambda X_in: regression_model(X_in), X_test)
print(f"MLP: {mlp_params} parameters, {mlp_file_kb:.1f} KB, "
      f"inference {mlp_inf_ms:.4f} +- {mlp_inf_std:.4f} ms per 1000 events")
cost_rows.append({
    "Model": "MLP", "Training_data": "single file (train/val/test split)",
    "Device": str(device), "Params": mlp_params, "Train_events": len(X_train),
    "Train_time_s": mlp_train_time_s, "Epochs_run": mlp_epochs_run,
    "Time_per_epoch_s": mlp_time_per_epoch_s, "Best_epoch": mlp_best_epoch,
    "Inference_ms_per_1000": mlp_inf_ms, "Inference_std": mlp_inf_std,
    "File_KB": mlp_file_kb, "Peak_GPU_MB": mlp_peak_mem_mb,
    "RMSE_main_GeV": mlp_rmse_gev, "RMSE_N40_GeV": np.nan, "RMSE_N80_GeV": np.nan,
})

# Save what the MLP plots need (best-model predictions)
np.savez("mlp_results.npz",
         index_test=index_test,
         y_pred=y_pred_mlp,
         pp_truth_test=pp_truth_test,
         truth_test=truth_test_mlp)

####################################################################
############ PERMUTATION FEATURE IMPORTANCE (MLP) #################
####################################################################

# ---------------------------------------------------------------
# 1. Settings
# ---------------------------------------------------------------

feature_names = [
    "pt_jet",
    "pt_leading",
    "pt_soft_sum",
    "pt_soft_sum_R06"
]

n_repeats = 30

output_dir = "Feature_Importance/MLP"
os.makedirs(output_dir, exist_ok=True)

# Reproducibility
rng = np.random.default_rng(seed=42)

# Make sure the model is in evaluation mode
regression_model.eval()

# ---------------------------------------------------------------
# 2. Calculate baseline RMSE
# ---------------------------------------------------------------

with torch.no_grad():
    baseline_predictions = regression_model(X_test)

baseline_mse = torch.mean(
    (baseline_predictions - y_test) ** 2
).item()

baseline_rmse = np.sqrt(baseline_mse)

print("\nMLP PERMUTATION FEATURE IMPORTANCE")
print("----------------------------------")
print(f"Baseline RMSE: {baseline_rmse:.4f} GeV")

# ---------------------------------------------------------------
# 3. Permute each feature independently
# ---------------------------------------------------------------

raw_results = []

for feature_idx, feature_name in enumerate(feature_names):

    print(f"\nAnalysing feature: {feature_name}")

    for repeat in range(n_repeats):

        # Start from the ORIGINAL test dataset every time
        X_permuted = X_test.clone()

        # Generate a random permutation of sample indices
        permutation_indices = rng.permutation(
            X_permuted.shape[0]
        )

        # Shuffle only the selected feature
        permutation_indices = torch.as_tensor(
            permutation_indices,
            dtype=torch.long,
            device=X_test.device
        )

        X_permuted[:, feature_idx] = (
            X_test[permutation_indices, feature_idx]
        )

        # Predict using the already-trained model
        with torch.no_grad():
            permuted_predictions = regression_model(X_permuted)

        # Calculate RMSE after permutation
        permuted_mse = torch.mean(
            (permuted_predictions - y_test) ** 2
        ).item()

        permuted_rmse = np.sqrt(permuted_mse)

        # Calculate importance
        importance = permuted_rmse - baseline_rmse

        # Store every individual result
        raw_results.append({
            "Feature": feature_name,
            "Repeat": repeat + 1,
            "Baseline_RMSE": baseline_rmse,
            "Permuted_RMSE": permuted_rmse,
            "Importance": importance
        })

        print(
            f"Repeat {repeat + 1:02d}/{n_repeats} | "
            f"RMSE: {permuted_rmse:.4f} | "
            f"Importance: {importance:.4f}"
        )

# ---------------------------------------------------------------
# 4. Save all individual permutation results
# ---------------------------------------------------------------

raw_df = pd.DataFrame(raw_results)

raw_df.to_csv(
    os.path.join(output_dir, "raw_results.csv"),
    index=False
)

print("\nRaw permutation results saved.")

# ---------------------------------------------------------------
# 5. Calculate mean importance and standard deviation
# ---------------------------------------------------------------

summary_df = (
    raw_df.groupby("Feature")["Importance"]
    .agg(["mean", "std"])
    .reset_index()
)

summary_df.rename(
    columns={
        "mean": "Mean_Importance",
        "std": "Std_Importance"
    },
    inplace=True
)

# Sort features by mean importance
summary_df.sort_values(
    "Mean_Importance",
    ascending=False,
    inplace=True
)

summary_df.to_csv(
    os.path.join(output_dir, "summary.csv"),
    index=False
)

print("\nFEATURE IMPORTANCE SUMMARY")
print(summary_df.to_string(index=False))

# ---------------------------------------------------------------
# 6. Calculate normalized importance when appropriate
# ---------------------------------------------------------------

normalized_df = summary_df.copy()

mean_values = normalized_df["Mean_Importance"].to_numpy()

if np.all(mean_values >= 0) and np.sum(mean_values) > 0:

    normalized_df["Normalized_Importance"] = (
        mean_values / np.sum(mean_values)
    )

    print("\nNormalized importance calculated.")

else:

    normalized_df["Normalized_Importance"] = np.nan

    print(
        "\nNormalized importance is not calculated because "
        "some mean importance values are negative."
    )

normalized_df.to_csv(
    os.path.join(output_dir, "normalized_importance.csv"),
    index=False
)

# ---------------------------------------------------------------
# 7. Generate feature importance plot
# ---------------------------------------------------------------

plot_df = summary_df.sort_values(
    "Mean_Importance",
    ascending=True
)

fig, ax = plt.subplots(figsize=(8, 5))

ax.barh(
    plot_df["Feature"],
    plot_df["Mean_Importance"],
    xerr=plot_df["Std_Importance"],
    capsize=4,
    color="#3977B8",
    edgecolor="black",
    linewidth=0.7
)

ax.axvline(
    0,
    color="black",
    linewidth=0.8
)

ax.set_xlabel("Increase in Test RMSE (GeV)")
ax.set_ylabel("Input Features")
ax.set_title("MLP Permutation Feature Importance")

ax.grid(
    axis="x",
    linestyle=":",
    alpha=0.5
)

ax.set_axisbelow(True)

fig.tight_layout()

fig.savefig(
    os.path.join(output_dir, "feature_importance_plot.png"),
    dpi=300
)

plt.show()

# ---------------------------------------------------------------
# 8. Generate scientific summary table
# ---------------------------------------------------------------

fig, ax = plt.subplots(figsize=(9, 3.5))

ax.axis("off")

table_data = [
    [
        row["Feature"],
        f'{row["Mean_Importance"]:.4f}',
        f'{row["Std_Importance"]:.4f}'
    ]
    for _, row in summary_df.iterrows()
]

table = ax.table(
    cellText=table_data,
    colLabels=[
        "Feature",
        "Mean Importance",
        "Standard Deviation"
    ],
    cellLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.8)

# Blue scientific table style
for (row, col), cell in table.get_celld().items():

    cell.set_edgecolor("#3977B8")
    cell.set_linewidth(0.7)

    if row == 0:
        cell.set_facecolor("#3977B8")
        cell.set_text_props(
            color="white",
            weight="bold"
        )
    else:
        cell.set_facecolor(
            "#EAF2F8" if row % 2 == 1 else "white"
        )

ax.set_title(
    "MLP Permutation Feature Importance",
    pad=20,
    fontsize=12
)

fig.tight_layout()

fig.savefig(
    os.path.join(output_dir, "feature_importance_table.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nAll MLP PFI results have been saved in:")
print(output_dir)

####################################################################
######################## END OF MLP PFI ############################
####################################################################


print(f"Test MSE: {test_mse:.4f}")
print(f"Test RMSE: {test_rmse:.4f} GeV")

################## Jet Analysis ######################################
# check 2D results
# test_residuals = (y_test-test_predictions).cpu().numpy().flatten()

# Baseline residuals NON-ML method
baseline_residuals = (data["PbPbtruth"][index_test] - pp_truth_test) / pp_truth_test

# MLP model residuals
model_residuals = (truth_test_mlp - y_pred_mlp) / pp_truth_test

# ============================================================
# BASELINE RESIDUAL: 2D HISTOGRAM
# ============================================================


# Scientific figure style (same as loss-function plot)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans"],
    "mathtext.fontset": "dejavusans",

    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,

    "axes.linewidth": 0.9,
    "axes.edgecolor": "0.35",

    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,

    "figure.facecolor": "white",
    "axes.facecolor": "white",

    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

# Create figure
fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    pp_truth_test,
    baseline_residuals,
    bins=50,
    range=[[0, 500], [-5, 5]],
    cmap="plasma",
    norm=colors.LogNorm(vmin=1)
)

# Zero-residual reference line
ax.axhline(
    0,
    color="black",
    linestyle="--",
    linewidth=1.2,
    alpha=0.7
)

# Axis labels and title
ax.set_xlabel(r"$p_T^{\mathrm{ppTruth}}$ [GeV]")
ax.set_ylabel(r"$(p_T^{\mathrm{PbPb}} - p_T^{\mathrm{ppTruth}})/p_T^{\mathrm{ppTruth}}$")
ax.set_title("Baseline Residual", loc="center", pad=10)

# Colorbar
cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

# Tick formatting
ax.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True
)

# No grid
ax.grid(False)

fig.tight_layout()

# Save figure
fig.savefig("Baseline_residual.png", dpi=300)

plt.show()

# FIGURE 2: ML RESIDUAL

# Compare actual PbPb truth with neural network predictions

fig, ax = plt.subplots(figsize=(8, 7))

counts, xedges, yedges, im = ax.hist2d(
    pp_truth_test,
    model_residuals,
    bins=50,
    range=[[0, 500], [-5, 5]],
    cmap="plasma",
    norm=colors.LogNorm(vmin=1)
)

ax.axhline(0, color="black", linestyle="--", alpha=0.7)

ax.set_xlabel(r"PPTruth [GeV]")
ax.set_ylabel(r"$(p_T^{\mathrm{PbPb}} - p_T^{\mathrm{MLP}})/p_T^{\mathrm{ppTruth}}$")
ax.set_title("MLP residuals")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

plt.tight_layout()
fig.savefig("MLP_residual.png", dpi=300)
plt.show()


pt_min, pt_max = 50, 110

mask_mlp = (
    (pp_truth_test >= pt_min) &
    (pp_truth_test <= pt_max)
)

mlp_residual_selected = model_residuals[mask_mlp]

mlp_residual_selected = mlp_residual_selected[
    np.isfinite(mlp_residual_selected)
]

print("Selected MLP events:", len(mlp_residual_selected))

############################### END ##############################################################

# ============================================================
# FIT GAUSSIAN TO THE PEAK - MLP AND VAE
# =========================================VAE===================


fit_min = -0.5
fit_max = 0.5

# MLP Gaussian fit
mlp_peak = mlp_residual_selected[
    (mlp_residual_selected >= fit_min) &
    (mlp_residual_selected <= fit_max)
]

if len(mlp_peak) == 0:
    raise ValueError("No MLP residuals found inside the Gaussian fit range.")

mu_mlp, sigma_mlp = norm.fit(mlp_peak)

print(
    f"MLP: mean = {mu_mlp:.4f}, "
    f"width = {sigma_mlp:.4f}"
)


# VAE Gaussian fit
vae_peak = vae_residual_selected[
    (vae_residual_selected >= fit_min) &
    (vae_residual_selected <= fit_max)
]

if len(vae_peak) == 0:
    raise ValueError("No VAE residuals found inside the Gaussian fit range.")

mu_vae, sigma_vae = norm.fit(vae_peak)

print(
    f"VAE: mean = {mu_vae:.4f}, "
    f"width = {sigma_vae:.4f}"
)


# ============================================================
# SCIENTIFIC PLOT STYLE
# ============================================================

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.9,
    "axes.edgecolor": "0.35",
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


# ============================================================
# HISTOGRAMS AND GAUSSIAN FITS
# ============================================================

x = np.linspace(-0.5, 0.5, 1000)
bins = np.linspace(-0.5, 0.5, 61)

fig, ax = plt.subplots(figsize=(8, 6))


# ------------------------------------------------------------
# MLP HISTOGRAM - BLUE
# ------------------------------------------------------------

mlp_hist, _, _ = ax.hist(
    mlp_residual_selected,
    bins=bins,
    density=True,
    histtype="stepfilled",
    color="blue",
    alpha=0.15,
    edgecolor="blue",
    linewidth=2,
    label="MLP residuals"
)

# MLP Gaussian fit
gaussian_mlp = norm.pdf(x, mu_mlp, sigma_mlp)

ax.plot(
    x,
    gaussian_mlp,
    color="blue",
    linestyle="--",
    linewidth=1.5,
    label=fr"MLP Gaussian: $\mu={mu_mlp:.3f}$, "
          fr"$\sigma={sigma_mlp:.3f}$"
)

# MLP central Gaussian peak
ax.fill_between(
    x,
    gaussian_mlp,
    where=(x >= fit_min) & (x <= fit_max),
    color="blue",
    alpha=0.10
)


# ------------------------------------------------------------
# VAE HISTOGRAM - RED
# ------------------------------------------------------------

vae_hist, _, _ = ax.hist(
    vae_residual_selected,
    bins=bins,
    density=True,
    histtype="stepfilled",
    color="red",
    alpha=0.15,
    edgecolor="red",
    linewidth=2,
    label="VAE residuals"
)

# VAE Gaussian fit
gaussian_vae = norm.pdf(x, mu_vae, sigma_vae)

ax.plot(
    x,
    gaussian_vae,
    color="red",
    linestyle="--",
    linewidth=1.5,
    label=fr"VAE Gaussian: $\mu={mu_vae:.3f}$, "
          fr"$\sigma={sigma_vae:.3f}$"
)

# VAE central Gaussian peak
ax.fill_between(
    x,
    gaussian_vae,
    where=(x >= fit_min) & (x <= fit_max),
    color="red",
    alpha=0.10
)


# ============================================================
# AUTOMATIC PEAK NORMALIZATION OF Y-AXIS LABELS
# ============================================================

# Use one common peak for both distributions
# peak = max(
#     np.max(mlp_hist),
#     np.max(vae_hist),
#     np.max(gaussian_mlp),
#     np.max(gaussian_vae)
# )

# if peak > 0:

#     ax.yaxis.set_major_formatter(
#         FuncFormatter(lambda y, pos: f"{y / peak:.2f}")
#     )

#     ax.set_ylim(0, peak * 1.10)


# ============================================================
# AXES, LABELS AND FORMATTING
# ============================================================

ax.axvline(
    0,
    color="black",
    linestyle=":",
    linewidth=1.2,
    alpha=0.8
)

ax.set_xlabel(
    r"Relative residual $\delta p_T / p_T^{\mathrm{ppTruth}}$"
)

ax.set_ylabel("Probability density")


# ============================================================
# LEGEND
# ============================================================

empty_handle = Line2D(
    [],
    [],
    color="none",
    label=fr"${pt_min} \leq p_T^{{\mathrm{{PPTruth}}}}"
          fr"\leq {pt_max}$ GeV"
)

handles, labels = ax.get_legend_handles_labels()
handles.append(empty_handle)

ax.legend(
    handles=handles,
    loc="upper right",
    frameon=False
)


# ============================================================
# TICKS AND FINAL FORMATTING
# ============================================================

ax.tick_params(
    axis="both",
    which="both",
    direction="in",
    top=True,
    right=True
)

fig.tight_layout()

fig.savefig(
    "MLP_VAE_Gaussian_Residuals.png",
    dpi=300
)

plt.show()

# ============================================================
# MULTI-N EXPERIMENT FOR MLP AND VAE
# Train on N = 20, 60, 100  ->  test on unseen N = 40, 80
# (same workflow as the XGBoost script)
#
# PASTE THIS AT THE VERY END OF YOUR JOINED MLP + VAE FILE.
# It reuses: VAE, SimpleMLP, loss_function, device and the imports
# (torch, np, plt, colors, norm, FuncFormatter, joblib, StandardScaler,
#  train_test_split) that are already at the top of your file.
# ============================================================

from sklearn.metrics import mean_squared_error

# ============================================================
# 1. SETTINGS
# ============================================================

SEED = 42
np.random.seed(SEED)

# Change these filenames to match your ROOT files.
FILES = {
    20: "ml_dataset20.root",
    40: "ml_dataset40.root",
    60: "ml_dataset60.root",
    80: "ml_dataset80.root",
    100: "ml_dataset100.root"
}

TREE_NAME = "t"

FEATURES = [
    "pt_jet",
    "pt_leading",
    "pt_soft_sum",
    "pt_soft_sum_R06"
]

BRANCHES = FEATURES + ["ppTruth", "PbPbtruth"]

mn_epochs = 1000
mn_learning_rate = 0.01
mn_patience = 100


# ============================================================
# 2. FUNCTION TO LOAD ONE ROOT DATASET
# ============================================================

def load_dataset_multiN(filename):
    root_file = uproot.open(filename)
    tree = root_file[TREE_NAME]

    data_n = tree.arrays(BRANCHES, library="np")

    X_n = np.column_stack([
        data_n["pt_jet"],
        data_n["pt_leading"],
        data_n["pt_soft_sum"],
        data_n["pt_soft_sum_R06"]
    ])

    y_truth_n = data_n["PbPbtruth"]
    pt_reco_n = data_n["pt_jet"]
    pp_truth_n = data_n["ppTruth"]

    # Residual-learning target:
    # Delta pT = PbPb truth - reconstructed jet pT
    y_residual_n = y_truth_n - pt_reco_n

    return X_n, y_residual_n, y_truth_n, pt_reco_n, pp_truth_n


# ============================================================
# 3. LOAD TRAINING DATASETS: N = 20, 60, 100
# ============================================================

X_20, y_20, truth_20, reco_20, pp_20 = load_dataset_multiN(FILES[20])
X_60, y_60, truth_60, reco_60, pp_60 = load_dataset_multiN(FILES[60])
X_100, y_100, truth_100, reco_100, pp_100 = load_dataset_multiN(FILES[100])

# Combine the three training configurations.
mn_X_all = np.concatenate([X_20, X_60, X_100], axis=0)
mn_y_all = np.concatenate([y_20, y_60, y_100], axis=0)

print("Combined training dataset")
print("X shape:", mn_X_all.shape)
print("y shape:", mn_y_all.shape)
print("Events from N=20:", len(X_20))
print("Events from N=60:", len(X_60))
print("Events from N=100:", len(X_100))
print("Total events:", len(mn_X_all))

# Validation split taken from the combined N = 20, 60, 100 data
# (needed to choose the best epoch; N = 40 and 80 stay completely unseen).
mn_X_tr, mn_X_va, mn_y_tr, mn_y_va = train_test_split(
    mn_X_all,
    mn_y_all,
    test_size=0.15,
    random_state=SEED
)

# Scaler fitted on the training part only, then saved.
mn_scaler = StandardScaler()
mn_X_tr = mn_scaler.fit_transform(mn_X_tr)
mn_X_va = mn_scaler.transform(mn_X_va)
joblib.dump(mn_scaler, "x_scaler_multiN.pkl")

mn_X_train = torch.tensor(mn_X_tr, dtype=torch.float32).to(device)
mn_X_val = torch.tensor(mn_X_va, dtype=torch.float32).to(device)
mn_y_train = torch.tensor(mn_y_tr, dtype=torch.float32).reshape(-1, 1).to(device)
mn_y_val = torch.tensor(mn_y_va, dtype=torch.float32).reshape(-1, 1).to(device)

print("Train events:", len(mn_X_train), "| Validation events:", len(mn_X_val))


# ============================================================
# 4A. VAE TRAINING (best model saved)
# ============================================================

torch.manual_seed(SEED)

mn_vae = VAE().to(device)
mn_vae_optimizer = torch.optim.Adam(mn_vae.parameters(), lr=mn_learning_rate)

mn_vae_train_losses = []
mn_vae_val_losses = []
mn_vae_best_val_loss = float("inf")
mn_vae_best_epoch = 0
mn_vae_wait = 0

# COST: start the multi-N VAE training timer
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
cost_sync()
mn_vae_t_start = time.perf_counter()

for epoch in range(mn_epochs):
    mn_vae.train()
    mn_vae_optimizer.zero_grad()
    recon_tr, mu_tr, logvar_tr = mn_vae(mn_X_train)
    loss = loss_function(recon_tr, mn_y_train, mu_tr, logvar_tr)
    loss.backward()
    mn_vae_optimizer.step()
    mn_vae_train_losses.append(loss.item() / len(mn_y_train))

    mn_vae.eval()
    with torch.no_grad():
        recon_va, mu_va, logvar_va = mn_vae(mn_X_val, sample=False)
        val_loss_vae = loss_function(recon_va, mn_y_val, mu_va, logvar_va)
    mn_vae_val_losses.append(val_loss_vae.item() / len(mn_y_val))

    if mn_vae_val_losses[-1] < mn_vae_best_val_loss:
        mn_vae_best_val_loss = mn_vae_val_losses[-1]
        mn_vae_best_epoch = epoch + 1
        mn_vae_wait = 0
        torch.save(mn_vae.state_dict(), "vae_multiN_best.pth")
    else:
        mn_vae_wait += 1
        if mn_vae_wait >= mn_patience:
            print(f"VAE early stopping at epoch {epoch + 1}")
            break

    if (epoch + 1) % 50 == 0:
        print(
            f"VAE Epoch [{epoch + 1}/{mn_epochs}], "
            f"Train Loss: {mn_vae_train_losses[-1]:.4f}, "
            f"Validation Loss: {mn_vae_val_losses[-1]:.4f}"
        )

# COST: stop the multi-N VAE training timer
cost_sync()
mn_vae_train_time_s = time.perf_counter() - mn_vae_t_start
mn_vae_epochs_run = len(mn_vae_train_losses)
mn_vae_time_per_epoch_s = mn_vae_train_time_s / mn_vae_epochs_run
mn_vae_peak_mem_mb = cost_peak_mem_mb()
print(f"multi-N VAE training time: {mn_vae_train_time_s:.2f} s "
      f"({mn_vae_time_per_epoch_s * 1000:.2f} ms/epoch, {mn_vae_epochs_run} epochs run, "
      f"peak GPU memory {mn_vae_peak_mem_mb:.1f} MB)")

print(f"VAE best epoch: {mn_vae_best_epoch}, "
      f"best validation loss: {mn_vae_best_val_loss:.4f}")

mn_vae.load_state_dict(torch.load("vae_multiN_best.pth", map_location=device))
mn_vae.eval()


# ============================================================
# 4B. MLP TRAINING (best model saved)
# ============================================================

torch.manual_seed(SEED)

mn_mlp = SimpleMLP().to(device)
mn_mlp_criterion = nn.MSELoss()
mn_mlp_optimizer = torch.optim.Adam(mn_mlp.parameters(), lr=mn_learning_rate)

mn_mlp_train_losses = []
mn_mlp_val_losses = []
mn_mlp_best_val_loss = float("inf")
mn_mlp_best_epoch = 0
mn_mlp_wait = 0

# COST: start the multi-N MLP training timer
if device.type == "cuda":
    torch.cuda.reset_peak_memory_stats()
cost_sync()
mn_mlp_t_start = time.perf_counter()

for epoch in range(mn_epochs):
    mn_mlp.train()
    predictions_tr = mn_mlp(mn_X_train)
    loss = mn_mlp_criterion(predictions_tr, mn_y_train)
    mn_mlp_optimizer.zero_grad()
    loss.backward()
    mn_mlp_optimizer.step()
    mn_mlp_train_losses.append(loss.item())

    mn_mlp.eval()
    with torch.no_grad():
        predictions_va = mn_mlp(mn_X_val)
        val_loss_mlp = mn_mlp_criterion(predictions_va, mn_y_val)
    mn_mlp_val_losses.append(val_loss_mlp.item())

    if val_loss_mlp.item() < mn_mlp_best_val_loss:
        mn_mlp_best_val_loss = val_loss_mlp.item()
        mn_mlp_best_epoch = epoch + 1
        mn_mlp_wait = 0
        torch.save(mn_mlp.state_dict(), "mlp_multiN_best.pth")
    else:
        mn_mlp_wait += 1
        if mn_mlp_wait >= mn_patience:
            print(f"MLP early stopping at epoch {epoch + 1}")
            break

    if (epoch + 1) % 50 == 0:
        print(
            f"MLP Epoch [{epoch + 1}/{mn_epochs}], "
            f"Train Loss: {mn_mlp_train_losses[-1]:.4f}, "
            f"Validation Loss: {mn_mlp_val_losses[-1]:.4f}"
        )

# COST: stop the multi-N MLP training timer
cost_sync()
mn_mlp_train_time_s = time.perf_counter() - mn_mlp_t_start
mn_mlp_epochs_run = len(mn_mlp_train_losses)
mn_mlp_time_per_epoch_s = mn_mlp_train_time_s / mn_mlp_epochs_run
mn_mlp_peak_mem_mb = cost_peak_mem_mb()
print(f"multi-N MLP training time: {mn_mlp_train_time_s:.2f} s "
      f"({mn_mlp_time_per_epoch_s * 1000:.2f} ms/epoch, {mn_mlp_epochs_run} epochs run, "
      f"peak GPU memory {mn_mlp_peak_mem_mb:.1f} MB)")

print(f"MLP best epoch: {mn_mlp_best_epoch}, "
      f"best validation loss: {mn_mlp_best_val_loss:.4f}")

mn_mlp.load_state_dict(torch.load("mlp_multiN_best.pth", map_location=device))
mn_mlp.eval()

print("\nResidual-learning MLP and VAE training completed (N = 20, 60, 100).")


# ============================================================
# 5. PREDICTION FUNCTIONS (best models, deterministic)
# ============================================================

def predict_vae(X_scaled_tensor):
    mn_vae.eval()
    with torch.no_grad():
        out, _, _ = mn_vae(X_scaled_tensor, sample=False)
    return out.cpu().numpy().flatten()


def predict_mlp(X_scaled_tensor):
    mn_mlp.eval()
    with torch.no_grad():
        out = mn_mlp(X_scaled_tensor)
    return out.cpu().numpy().flatten()


# ============================================================
# 6. FUNCTION TO PREDICT AND PLOT ONE UNSEEN CONFIGURATION
# ============================================================

def evaluate_and_plot_nn(N, filename, label, predict_fn):
    print("\n" + "=" * 60)
    print(f"{label}: TESTING ON UNSEEN CONFIGURATION: N = {N}")
    print("=" * 60)

    # Load only the requested unseen test configuration.
    X_test, y_test_residual, truth_test, pt_reco_test, ppTruth_test = (
        load_dataset_multiN(filename)
    )

    # The model needs SCALED features; X_test (raw) is kept for the cone.
    X_test_tensor = torch.tensor(
        mn_scaler.transform(X_test), dtype=torch.float32
    ).to(device)

    # Predict the momentum correction.
    delta_pred = predict_fn(X_test_tensor)

    # Reconstruct the final PbPb jet momentum.
    y_pred = pt_reco_test + delta_pred

    print("Number of predictions:", len(y_pred))

    # --------------------------------------------------------
    # RMSE
    # --------------------------------------------------------

    rmse = np.sqrt(mean_squared_error(truth_test, y_pred))
    print(f"{label} RMSE for N={N}: {rmse:.4f} GeV")

    # --------------------------------------------------------
    # BASELINE RESIDUAL BEFORE APPLYING ML
    # --------------------------------------------------------

    baseline_residual = (truth_test - ppTruth_test) / ppTruth_test

    fig, ax = plt.subplots(figsize=(8, 7))

    counts, xedges, yedges, im = ax.hist2d(
        ppTruth_test,
        baseline_residual,
        bins=50,
        range=[[0, 500], [-5, 5]],
        cmap="plasma",
        norm=colors.LogNorm(vmin=1)
    )

    ax.axhline(0, color="red", linestyle="--", alpha=0.7)
    ax.set_xlabel(r"PPTruth [GeV]")
    ax.set_ylabel(
        r"$(p_T^{\mathrm{PbPbtruth}} - p_T^{\mathrm{PPTruth}})"
        r" / p_T^{\mathrm{PPTruth}}$"
    )
    ax.set_title(f"Baseline residual (N={N})")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Number of jets per bin")

    plt.tight_layout()
    plt.savefig(
        f"{label}_Baseline_Residual_N{N}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

    # --------------------------------------------------------
    # RESIDUAL AFTER APPLYING THE MODEL
    # --------------------------------------------------------

    ml_residual = (truth_test - y_pred) / ppTruth_test

    fig, ax = plt.subplots(figsize=(8, 7))

    counts, xedges, yedges, im = ax.hist2d(
        ppTruth_test,
        ml_residual,
        bins=50,
        range=[[0, 500], [-5, 5]],
        cmap="plasma",
        norm=colors.LogNorm(vmin=1)
    )

    ax.axhline(0, color="red", linestyle="--", alpha=0.7)
    ax.set_xlabel(r"PPTruth [GeV]")
    ax.set_ylabel(
        r"$(p_T^{\mathrm{PbPbtruth}} - p_T^{\mathrm{" + label + r"}})"
        r" / p_T^{\mathrm{PPTruth}}$"
    )
    ax.set_title(f"Residual learning {label} residuals (N={N})")

    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("Number of jets per bin")

    plt.tight_layout()
    plt.savefig(
        f"{label}_Residual_N{N}.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.show()

    # --------------------------------------------------------
    # CONE SUBTRACTION ON THE SAME TEST DATASET
    # --------------------------------------------------------

    # Same cone-subtraction definition as in the XGBoost script
    # (uses the RAW, unscaled pt_soft_sum column).
    pt_cone_test = ppTruth_test + X_test[:, 2]

    rmse_cone = np.sqrt(
        mean_squared_error(truth_test, pt_cone_test)
    )

    print(f"Cone-subtraction RMSE for N={N}: {rmse_cone:.4f} GeV")

    cone_residual = (
        truth_test - pt_cone_test
    ) / ppTruth_test

    # --------------------------------------------------------
    # SELECT THE SAME TEST EVENTS: 50-110 GeV
    # --------------------------------------------------------

    pt_min, pt_max = 50, 110

    mask = (
        (ppTruth_test >= pt_min) &
        (ppTruth_test <= pt_max) &
        (ppTruth_test > 0)
    )

    cone_residual_selected = cone_residual[mask]
    ml_residual_selected = ml_residual[mask]

    # Remove invalid values.
    cone_residual_selected = cone_residual_selected[
        np.isfinite(cone_residual_selected)
    ]

    ml_residual_selected = ml_residual_selected[
        np.isfinite(ml_residual_selected)
    ]

    # --------------------------------------------------------
    # GAUSSIAN FITS TO THE CENTRAL PEAKS
    # --------------------------------------------------------

    fit_min = -0.5
    fit_max = 0.5

    cone_peak = cone_residual_selected[
        (cone_residual_selected >= fit_min) &
        (cone_residual_selected <= fit_max)
    ]

    ml_peak = ml_residual_selected[
        (ml_residual_selected >= fit_min) &
        (ml_residual_selected <= fit_max)
    ]

    if len(cone_peak) == 0 or len(ml_peak) == 0:
        raise ValueError(
            f"No residual entries found inside the Gaussian fit range "
            f"for N={N}."
        )

    mu_cone, sigma_cone = norm.fit(cone_peak)
    mu_ml, sigma_ml = norm.fit(ml_peak)

    print(
        f"Cone (N={N}): mean = {mu_cone:.4f}, "
        f"sigma = {sigma_cone:.4f}"
    )

    print(
        f"{label} (N={N}): mean = {mu_ml:.4f}, "
        f"sigma = {sigma_ml:.4f}"
    )

    # --------------------------------------------------------
    # OVERLAID NORMALIZED RESIDUAL HISTOGRAMS
    # --------------------------------------------------------

    x = np.linspace(fit_min, fit_max, 1000)
    bins = np.linspace(fit_min, fit_max, 61)

    gaussian_cone = norm.pdf(x, mu_cone, sigma_cone)
    gaussian_ml = norm.pdf(x, mu_ml, sigma_ml)

    fig, ax = plt.subplots(figsize=(8, 6))

    # Cone-subtraction histogram.
    hist_cone, _, _ = ax.hist(
        cone_residual_selected,
        bins=bins,
        density=True,
        histtype="stepfilled",
        color="#00A6A6",
        edgecolor="#007777",
        linewidth=1.6,
        alpha=0.22,
        label="Cone subtraction"
    )

    # ML histogram.
    hist_ml, _, _ = ax.hist(
        ml_residual_selected,
        bins=bins,
        density=True,
        histtype="stepfilled",
        color="#FF1493",
        edgecolor="#FF1493",
        linewidth=1.8,
        alpha=0.25,
        label=label
    )

    # Gaussian curves.
    ax.plot(
        x,
        gaussian_cone,
        color="#007777",
        linestyle="--",
        linewidth=1.8,
        label=(
            fr"Cone Gaussian: "
            fr"$\mu={mu_cone:.3f}$, $\sigma={sigma_cone:.3f}$"
        )
    )

    ax.plot(
        x,
        gaussian_ml,
        color="black",
        linestyle="--",
        linewidth=1.8,
        label=(
            fr"{label} Gaussian: "
            fr"$\mu={mu_ml:.3f}$, $\sigma={sigma_ml:.3f}$"
        )
    )

    # Shaded Gaussian distributions.
    ax.fill_between(
        x,
        gaussian_cone,
        color="#00A6A6",
        alpha=0.12
    )

    ax.fill_between(
        x,
        gaussian_ml,
        color="#FF1493",
        alpha=0.12
    )

    # Shared peak normalization for the displayed y-axis.
    peak = max(
        np.max(hist_cone),
        np.max(hist_ml),
        np.max(gaussian_cone),
        np.max(gaussian_ml)
    )

    if peak > 0:
        ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, pos: f"{value / peak:.2f}")
        )
        ax.set_ylim(0, peak * 1.10)

    # Figure styling.
    ax.axvline(
        0,
        color="grey",
        linestyle=":",
        linewidth=1.0
    )

    ax.set_xlabel(r"Relative residual", fontsize=11)
    ax.set_ylabel(
        "Probability density (peak-normalized scale)",
        fontsize=11
    )

    ax.set_title(
        fr"Residuals for ${pt_min} \leq p_T^{{\mathrm{{PPTruth}}}} "
        fr"\leq {pt_max}$ GeV (N={N})",
        fontsize=11
    )

    ax.legend(frameon=False, fontsize=9)

    ax.tick_params(
        axis="both",
        which="both",
        direction="in",
        top=True,
        right=True,
        labelsize=9,
        width=0.9
    )

    for spine in ax.spines.values():
        spine.set_linewidth(0.9)

    ax.set_facecolor("white")
    fig.patch.set_facecolor("white")

    plt.tight_layout()

    plt.savefig(
        f"{label}_Cone_Residual_Overlay_N{N}.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()

    return rmse, rmse_cone


# ============================================================
# 7. TEST/PREDICT ONLY ON N = 40 AND N = 80
# ============================================================

mlp_rmse_40, rmse_cone_40 = evaluate_and_plot_nn(40, FILES[40], "MLP", predict_mlp)
mlp_rmse_80, rmse_cone_80 = evaluate_and_plot_nn(80, FILES[80], "MLP", predict_mlp)

vae_rmse_40, _ = evaluate_and_plot_nn(40, FILES[40], "VAE", predict_vae)
vae_rmse_80, _ = evaluate_and_plot_nn(80, FILES[80], "VAE", predict_vae)

# Save the RMSE results as a formatted table (PNG).
fig, ax = plt.subplots(figsize=(10, 2.5))
ax.axis("off")

table_data = [
    ["N = 40", f"{mlp_rmse_40:.4f} GeV", f"{vae_rmse_40:.4f} GeV", f"{rmse_cone_40:.4f} GeV"],
    ["N = 80", f"{mlp_rmse_80:.4f} GeV", f"{vae_rmse_80:.4f} GeV", f"{rmse_cone_80:.4f} GeV"]
]

table = ax.table(
    cellText=table_data,
    colLabels=["Test configuration", "MLP RMSE", "VAE RMSE", "Cone-subtraction RMSE"],
    cellLoc="center",
    colLoc="center",
    loc="center"
)

table.auto_set_font_size(False)
table.set_fontsize(11)
table.scale(1.2, 2.0)

for (row, col), cell in table.get_celld().items():
    if row == 0:
        cell.set_text_props(weight="bold", color="white")
        cell.set_facecolor("#315B7D")
    else:
        cell.set_facecolor("#EAF0F5" if row % 2 == 1 else "#F7F9FB")

fig.tight_layout()
fig.savefig(
    "MLP_VAE_multiN_RMSE_Table.png",
    dpi=300,
    bbox_inches="tight"
)
plt.show()
plt.close(fig)

print("\nRMSE table saved as MLP_VAE_multiN_RMSE_Table.png")
print("\nMLP and VAE multi-N experiment completed.")
print("Training configurations: N = 20, 60, 100")
print("Testing configurations: N = 40, 80")


# ============================================================
# COST: MULTI-N MODELS (parameters, size, inference) + COST TABLE
# ============================================================
# Inference is timed on the same scaled tensor (mn_X_val) for both models.
mn_vae_params = sum(p.numel() for p in mn_vae.parameters())
mn_mlp_params = sum(p.numel() for p in mn_mlp.parameters())
mn_vae_file_kb = os.path.getsize("vae_multiN_best.pth") / 1024
mn_mlp_file_kb = os.path.getsize("mlp_multiN_best.pth") / 1024
mn_vae_inf_ms, mn_vae_inf_std = time_inference(lambda X_in: mn_vae(X_in, sample=False), mn_X_val)
mn_mlp_inf_ms, mn_mlp_inf_std = time_inference(lambda X_in: mn_mlp(X_in), mn_X_val)

cost_rows.append({
    "Model": "VAE", "Training_data": "multi-N (N=20,60,100)",
    "Device": str(device), "Params": mn_vae_params, "Train_events": len(mn_X_train),
    "Train_time_s": mn_vae_train_time_s, "Epochs_run": mn_vae_epochs_run,
    "Time_per_epoch_s": mn_vae_time_per_epoch_s, "Best_epoch": mn_vae_best_epoch,
    "Inference_ms_per_1000": mn_vae_inf_ms, "Inference_std": mn_vae_inf_std,
    "File_KB": mn_vae_file_kb, "Peak_GPU_MB": mn_vae_peak_mem_mb,
    "RMSE_main_GeV": np.nan, "RMSE_N40_GeV": vae_rmse_40, "RMSE_N80_GeV": vae_rmse_80,
})
cost_rows.append({
    "Model": "MLP", "Training_data": "multi-N (N=20,60,100)",
    "Device": str(device), "Params": mn_mlp_params, "Train_events": len(mn_X_train),
    "Train_time_s": mn_mlp_train_time_s, "Epochs_run": mn_mlp_epochs_run,
    "Time_per_epoch_s": mn_mlp_time_per_epoch_s, "Best_epoch": mn_mlp_best_epoch,
    "Inference_ms_per_1000": mn_mlp_inf_ms, "Inference_std": mn_mlp_inf_std,
    "File_KB": mn_mlp_file_kb, "Peak_GPU_MB": mn_mlp_peak_mem_mb,
    "RMSE_main_GeV": np.nan, "RMSE_N40_GeV": mlp_rmse_40, "RMSE_N80_GeV": mlp_rmse_80,
})

cost_df = pd.DataFrame(cost_rows)
cost_df.to_csv("computational_cost.csv", index=False)
pd.DataFrame(list(cost_env.items()), columns=["Item", "Value"]).to_csv(
    "computational_cost_environment.csv", index=False
)

print("\nCOMPUTATIONAL COST TABLE")
print(cost_df.to_string(index=False))
print("\nSaved: computational_cost.csv and computational_cost_environment.csv")
