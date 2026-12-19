import torch
import torch.nn as nn
import torch.optim as optim
import uproot
import numpy as np
import pandas as pd
import os
import matplotlib.pyplot as plt
import matplotlib.colors as colors
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D
from torch import wait
class Encoder(nn.Module):
    def __init__(self, input_dim=4,hidden_dim=8,latent_dim=8):
        super(Encoder,self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x):
        h= torch.relu(self.fc1(x))
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu,logvar


class Decoder(nn.Module):
    def __init__(self, latent_dim=8,hidden_dim=8, output_dim=4):
        super(Decoder, self).__init__()
        self.fc1 = nn.Linear(latent_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, z):
        h= torch.relu(self.fc1(z))
        reconstructed = self.fc2(h)
        return reconstructed


class VAE(nn.Module):
    def __init__(self, input_dim=4, hidden_dim=8, latent_dim=8):
        super(VAE, self).__init__()
        self.encoder = Encoder(input_dim, hidden_dim, latent_dim)
        self.decoder = Decoder(latent_dim, hidden_dim, input_dim)
        self.outputlayer = nn.Linear(input_dim, 1)
    def reparameterize(self, mu, logvar):   
        std = torch.exp(0.5*logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, sample = True):
        mu,logvar= self.encoder(x)
        z = self.reparameterize(mu, logvar) if sample else mu
        decoded = self.decoder(z) #the output from the decoder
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
file = uproot.open("/home/m26_an6685te/Downloads/pythia8317/examples/ml_dataset100.root")
tree = file["t"]
data= tree.arrays(["pt_jet", "pt_leading", "pt_soft_sum","pt_soft_sum_R06", "ppTruth","PbPbtruth"],
    library="np")

############################## VAE MODEL #########################################################
X=np.column_stack([
    data["pt_jet"],
    data["pt_leading"],
    data["pt_soft_sum"],
    data["pt_soft_sum_R06"]
])
#plot this as well to undertand the distribution of the data and make sure this is correct.
# Original truth target
y_truth = data["PbPbtruth"]

# Reference reconstructed jet momentum
pt_reco = data["pt_jet"]

# NEW: Residual learning target
y = y_truth - pt_reco
pp_truth=data["ppTruth"]
entry_index = np.arange(len(y))
X_train, X_temp, y_train,y_temp,pp_train,pp_temp, index_train,index_temp= train_test_split(
    X,
    y,
    pp_truth,
    entry_index,
    test_size=0.30,
    random_state=42
)
X_val, X_test, y_val, y_test,pp_val,pp_truth_test,index_val, index_test =train_test_split(    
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
X_val= scaler.transform(X_val)


X_train =torch.tensor(X_train, dtype=torch.float32)
X_val=torch.tensor(X_val, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32).reshape(-1,1)
y_val = torch.tensor(y_val,dtype=torch.float32).reshape(-1,1)
y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1,1)

vec = torch.rand(4)
print("Random vector:", vec.shape)

vec=vec.unsqueeze(1)
print("Unsqueezed vector:", vec.shape)

vec=vec.unsqueeze(-1)
print("Unsqueezed vector:", vec.shape)
print("X_train shape:", X_train.shape)
print("Actual data shape:", y_train.shape)


                                             ###### VAE MODEL ######
device= torch.device("cuda" if torch.cuda.is_available() else "cpu")
X_train = X_train.to(device)
X_val = X_val.to(device)
X_test = X_test.to(device)
y_test = y_test.to(device)
y_train = y_train.to(device)
y_val = y_val.to(device)

epochs = 1000
learning_rate= 0.01
model = VAE().to(device)
optimizer= torch.optim.Adam(model.parameters(), lr=learning_rate)
train_losses = []
val_losses= []
best_val_loss = float("inf")
best_epoch =0
patience = 100
wait = 0

for epoch in range(epochs):
    model.train()
    total_loss=0
    optimizer.zero_grad()
    #data.shape[Batch,1,4]X_train test-data.py v=torch.random () vtau=unsqueeze(v) L(lossfunction)v,vtau
    reconstructed, mu, logvar = model(X_train)
    loss = loss_function(reconstructed, y_train, mu, logvar) #check if the loss function is correct
    loss.backward()
    optimizer.step()
    total_loss += loss.item()
    avg_loss = total_loss/len(y_train)
    train_losses.append(avg_loss)
    print(f"Epoch {epoch+1}, Losss:{avg_loss:.4f}")

    model.eval()
    with torch.no_grad():
        reconstructed_val, mu_val, logvar_val = model(X_val, sample =False)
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
print(f"Best epoch: {best_epoch}, Best Validation Loss: {best_val_loss:.4f}")

model.load_state_dict(torch.load("vae_best.pth", map_location=device))
# Create training history table
training_history = pd.DataFrame({
    "Epoch": range(1, epochs + 1),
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

plt.plot(range(1, epochs + 1), train_losses, label="Training Loss")
plt.plot(range(1, epochs + 1), val_losses, label="Validation Loss")

plt.title("VAE Training vs Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss per sample")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

##### eval 1 ####
# Evaluate VAE on test data
model.eval()

with torch.no_grad():
    reconstructed_test, mu_test, logvar_test = model(X_test, sample=False)

# Calculate test reconstruction loss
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
        permutation_indices = rng.permutation(X_test.shape[0])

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



print(f"Test Reconstruction Loss: {test_loss:.6f}")

# ============================================================
# BASELINE RESIDUAL: 2D HISTOGRAM
# ============================================================
#Plotting Stage 1 only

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
    truth_test - y_pred)/ pp_truth_test

# Baseline residuals
baseline_residuals = (data["PbPbtruth"][index_test] - pp_truth_test) / pp_truth_test

# Stage 1 VAE residuals
model_residual = vae_residuals

######## STAGE 1 VAE: 2D RESIDUAL ########

#============================================================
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
    r"$p_T^{\mathrm{PbPbtruth}}-p_T^{\mathrm{ppTruth}}$ [GeV]"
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
ax.set_ylabel(r"$p_T^{\mathrm{PbPbtruth}} - p_T^{\mathrm{VAE}}$ [GeV]")
ax.set_title("VAE residuals")

cbar = fig.colorbar(im, ax=ax)
cbar.set_label("Number of jets per bin")

plt.tight_layout()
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

        self.fc1 = nn.Linear(4,8)
        self.fc2 = nn.Linear(8,1)

    def forward (self, x):
        x = torch.relu(self.fc1(x))
        x = self.fc2(x)
        return x    


regression_model = SimpleMLP().to(device)
criterion = nn.MSELoss()
optimizer= torch.optim.Adam(regression_model.parameters(),lr=0.01)
train_losses = []
val_losses = []
num_epochs = 1000
best_val_loss = float("inf")
best_epoch = 0
patience = 100
wait = 0
for epoch in range(num_epochs):
    regression_model.train()
    predictions = regression_model(X_train)
    print("\nMLP TENSOR SHAPES")
    print("Input:", X_train.shape)
    print("Predictions:", predictions.shape)
    print("Target:", y_train.shape)

    loss = criterion(predictions, y_train)
    optimizer.zero_grad() #delets the gradiants from the previous step
    loss.backward()
    optimizer.step()
    train_losses.append(loss.item()) #saving the loss

    #validation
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

print(f"Best epoch: {best_epoch}, best validation loss: {best_val_loss:.4f}")

regression_model.load_state_dict(torch.load("mlp_best.pth", map_location=device))

# Create training history table
mlp_training_history = pd.DataFrame({
    "Epoch": range(1, num_epochs + 1),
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

ax.set_title("MLP Training vs Validation Loss", loc="center", pad=10)
ax.set_xlabel("Epoch")
ax.set_ylabel("MSE Loss")

ax.legend(frameon=False)
#comment out if you want to remove the background lines
ax.grid(True, linestyle=":", linewidth=0.7, alpha=0.6)

ax.tick_params(axis="both", which="both",
               direction="in", top=True, right=True)

fig.tight_layout()

# Save figure
fig.savefig("MLP_MSE.png", dpi=300)

plt.show()

####################################################################
##########################     TESTING    ##########################
#evaluation 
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


print(f"Test MSE:  {test_mse:.4f}")
print(f"Test RMSE: {test_rmse:.4f} GeV")

################## Jet Analysis ######################################
#check 2D results
#test_residuals = (y_test-test_predictions).cpu().numpy().flatten() 

# Baseline residuals NON-ML method
baseline_residuals = (data["PbPbtruth"][index_test] - pp_truth_test) / pp_truth_test

# MLP model residuals
model_residuals = (truth_test_mlp - y_pred_mlp) / pp_truth_test

 #============================================================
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
ax.set_ylabel(r"$(p_T^{\mathrm{PbPb}} - p_T^{\mathrm{pred}})/p_T^{\mathrm{ppTruth}}$")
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
#peak = max(
 #   np.max(mlp_hist),
  #  np.max(vae_hist),
   # np.max(gaussian_mlp),
   # np.max(gaussian_vae)
#)

#if peak > 0:

 #   ax.yaxis.set_major_formatter(
  #      FuncFormatter(lambda y, pos: f"{y / peak:.2f}")
   # )

   # ax.set_ylim(0, peak * 1.10)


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
