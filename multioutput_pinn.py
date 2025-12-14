#!/usr/bin/env python
# coding: utf-8

# In[2]:


import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score, mean_squared_error


# In[3]:


data_df = pd.read_csv('csvs/Google_COVID_Repo/Preprocessed_Google_Dataset_KNNImputation.csv')

# Need to make the "Day" column into numeric
data_df['day_num'] = data_df.index + 1
print(len(data_df))

#data_df = data_df.dropna(axis=0)
print(data_df.isna().sum()) 
print(len(data_df))


# In[4]:


# Check if strictly increasing
is_strictly_increasing = (data_df['cumulative_deceased'].diff().dropna() > 0).all()

print(is_strictly_increasing)  # this should be true but its not :(


# In[5]:


import matplotlib.pyplot as plt
import numpy as np

def plot_time_series(x, y, title, color="blue"):
    plt.figure(figsize=(10,5))
    plt.plot(x, y, color=color, linewidth=2)
    plt.xlabel("Day Number")
    plt.ylabel(title)
    plt.title(title)
    plt.grid(True)
    plt.tight_layout()
    plt.show()
    
# Get data
x = np.array(data_df["day_num"])
cases     = np.array(data_df["cumulative_confirmed"])
deaths    = np.array(data_df["cumulative_deceased"])
recovered = np.array(data_df["approx_recovered"])

# Graph each target 
plot_time_series(x, cases, "Cumulative COVID-19 Cases", color="blue")
plot_time_series(x, deaths, "Cumulative COVID-19 Deaths", color="red")
plot_time_series(x, recovered, "Cumulative COVID-19 Recoveries", color="green")


# In[6]:


# Data Training On
features = ['cumulative_deceased', 'approx_recovered',
            'cumulative_persons_fully_vaccinated','stringency_index']

# Data for Predictions (now 3 outputs)
targets = ['cumulative_confirmed', 'cumulative_deceased', 'approx_recovered']

# X = data_df[features].values.astype(float)
# Y = data_df[targets].values.astype(float)


# In[7]:


from sklearn.preprocessing import StandardScaler
import torch

# 1. Scale day_num manually to [-1, 1]
day = data_df["day_num"].values.astype(float)
day_scaled = 2 * (day - day.min()) / (day.max() - day.min()) - 1

# 2. Standard-scale all OTHER input features
X_other = data_df[features].values.astype(float)

scaler_X = StandardScaler().fit(X_other)
X_other_scaled = scaler_X.transform(X_other)

# 3. Combine scaled day_num + other scaled features
X_scaled = np.column_stack([day_scaled, X_other_scaled])

# 4. Standard-scale the outputs (recommended for PINNs)
Y = data_df[targets].values.astype(float)

scaler_Y = StandardScaler().fit(Y)
Y_scaled = scaler_Y.transform(Y)

print("X_scaled min/max:", X_scaled.min(), X_scaled.max())
print("Y_scaled min/max:", Y_scaled.min(), Y_scaled.max())
print("Day scale range:", day_scaled.min(), day_scaled.max())


# In[8]:


# Transform to tenors
X_train = torch.tensor(X_scaled[:700], dtype=torch.float32, requires_grad=True)  # require_grad for physics residual
Y_train = torch.tensor(Y_scaled[:700], dtype=torch.float32)

X_test = torch.tensor(X_scaled[700:], dtype=torch.float32)  
Y_test = torch.tensor(Y_scaled[700:], dtype=torch.float32)

print("X_train.shape:", X_train.shape)  # (num_samples, num_features)
print("Y_train.shape:", Y_train.shape)  # (num_samples, 1) if predicting cases


# In[16]:


class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.activation = nn.Tanh()
#         self.dropout = nn.Dropout(0.2)

        layer_list = []
        for i in range(len(layers)-1):
            layer_list.append(nn.Linear(layers[i], layers[i+1]))
        self.layers = nn.ModuleList(layer_list)

        # --- Learnable epidemic parameters ---
        self.alpha = nn.Parameter(torch.rand(1))  # infection rate
        self.beta  = nn.Parameter(torch.rand(1))  # recovery rate
        self.delta = nn.Parameter(torch.rand(1))  # death rate

    def forward(self, x):
        """
        Output vector: [cases_pred, deaths_pred, recovered_pred]
        """
        for i in range(len(self.layers)-2):   # hidden layers
            x = self.layers[i](x)
            x = self.activation(x)
#             x = self.dropout(x) 

        return self.layers[-1](x)  # final 3-output layer

    # positivity enforced
    @property
    def alpha_pos(self):
          return torch.nn.functional.softplus(self.alpha)

    @property
    def beta_pos(self):
        return torch.nn.functional.softplus(self.beta)

    @property
    def delta_pos(self):
        return torch.nn.functional.softplus(self.delta)


# In[17]:


def physics_residual_sird(X, model):
    # -------------------------
    # Model predictions
    # -------------------------
    preds = model(X)                     # shape: (N, 3)
    C = preds[:, 0:1]                    # cumulative cases
    D = preds[:, 1:2]                    # cumulative deaths
    R = preds[:, 2:3]                    # cumulative recoveries

    # -------------------------
    # Input indices
    # -------------------------
    day_idx        = 0
    fully_vacc_idx = features.index('cumulative_persons_fully_vaccinated')
    deceased_idx   = features.index('cumulative_deceased')
    string_idx     = features.index('stringency_index')
    recovered_idx  = features.index('approx_recovered')

    # Extract inputs (all N×1 tensors)
    V_f = X[:, fully_vacc_idx:fully_vacc_idx+1]   # vaccination fraction
    Sg  = X[:, string_idx:string_idx+1]           # stringency index (optional)
    R0  = X[:, recovered_idx:recovered_idx+1]     # recovered from data
    D0  = X[:, deceased_idx:deceased_idx+1]       # deceased from data

    # -------------------------
    # Compute derivatives w.r.t time
    # -------------------------
    grads = torch.autograd.grad(
        preds, X, torch.ones_like(preds), create_graph=True
    )[0]

    dCdt = grads[:, day_idx:day_idx+1]  # dC/dt
    dRdt = grads[:, day_idx:day_idx+1]  # dR/dt
    dDdt = grads[:, day_idx:day_idx+1]  # dD/dt

    # -------------------------
    # SIRD-inspired parameters
    # -------------------------
    alpha = model.alpha_pos
    beta  = model.beta_pos
    delta = model.delta_pos

    # Susceptible fraction of population
    S_pop = 1 - V_f - R0 - D0

    # Active infected
    I = C - R - D

    # -------------------------
    # Residuals (PINN loss terms)
    # -------------------------
    fC = dCdt - (alpha * S_pop * I)      # cumulative cases
    fR = dRdt - (beta * I)               # recoveries
    fD = dDdt - (delta * I)              # deaths

    return fC, fR, fD


# In[18]:


def loss_function(model, X, Y, phys_weight=0.1):
    preds = model(X)   # shape (N, 3)

    # Split predictions and true values
    C_pred = preds[:, 0]
    D_pred = preds[:, 1]
    R_pred = preds[:, 2]

    C_true = Y[:, 0]
    D_true = Y[:, 1]
    R_true = Y[:, 2]

    # --- 1. Data losses per output ---
    mse_C = torch.mean((C_pred - C_true)**2)
    mse_D = torch.mean((D_pred - D_true)**2)
    mse_R = torch.mean((R_pred - R_true)**2)

    # Output-specific weights
    # Cases & recovered tend to dominate physics but underperform in data
    wC = 1.0
    wD = 0.2
    wR = 1.0

    mse_data = wC*mse_C + wD*mse_D + wR*mse_R

    # --- 2. Physics constraint losses ---
    fC, fR, fD = physics_residual_sird(X, model)
    mse_phys = torch.mean(fC**2) + torch.mean(fR**2) + torch.mean(fD**2)

    # --- 3. Combined loss ---
    loss = mse_data + phys_weight * mse_phys
    return loss


# Your model predicted deaths well but failed on cases and recoveries because deaths are much smaller in magnitude (hundreds) while cases and recoveries are tens of thousands. When all three outputs are combined into a single MSE, the optimizer naturally focuses on minimizing the smallest, smoothest curve — deaths — since it produces the smallest error fastest. By separating the losses and re-weighting them, I prevented deaths from dominating the gradient signal and ensured the model learned all three outputs more evenly.

# In[ ]:


# Build 3-output PINN
model = PINN([5, 32, 32, 32, 3])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-5)

epochs = 5000
patience = 100       # number of epochs to wait for improvement
min_delta = 1e-6     # minimum change in loss to count as improvement
best_loss = float('inf')
wait = 0

final_epoch=0

for epoch in range(epochs):
    final_epoch += 1
    optimizer.zero_grad()
    loss = loss_function(model, X_train, Y_train, phys_weight=0.1)
    loss.backward()
    optimizer.step()

    # Early stopping check
    current_loss = loss.item()
    if current_loss + min_delta < best_loss:
        best_loss = current_loss
        wait = 0  # reset wait counter if improvement
    else:
        wait += 1
        if wait >= patience:
            print(f"Early stopping at epoch {epoch}, best loss: {best_loss:.6f}")
            break

    if epoch % 100 == 0:
         print(f"Epoch {epoch:5d} | "
            f"Loss = {loss.item():.6f} | "
            f"alpha={model.alpha_pos.item():.4f}  "
            f"beta={model.beta_pos.item():.4f}  "
            f"delta={model.delta_pos.item():.4f}") 
print("stopped at " + str(final_epoch))


# In[ ]:


print("\nFinal learned parameters:")
print(f"α (raw):  {model.alpha.item():.4f}   →  α_pos:  {model.alpha_pos.item():.4f}")
print(f"β (raw):  {model.beta.item():.4f}    →  β_pos:  {model.beta_pos.item():.4f}")
print(f"δ (raw):  {model.delta.item():.4f}   →  δ_pos:  {model.delta_pos.item():.4f}")


# In[ ]:


import torch
import matplotlib.pyplot as plt

# Predict on Test Set
model.eval()
with torch.no_grad():
    preds_test = model(X_test)                     
    preds_test_np = preds_test.cpu().numpy()    


# In[ ]:


# torch.save(model.state_dict(), "saved_models/MultiOutput_PINN.pth")


# In[ ]:


# Inverse scale 
Y_test_np  = Y_test.cpu().numpy()
Y_test_unscaled  = scaler_Y.inverse_transform(Y_test_np)
preds_unscaled   = scaler_Y.inverse_transform(preds_test_np)

# Split into components
true_cases,     true_deaths,     true_recovered     = Y_test_unscaled.T
pred_cases,     pred_deaths,     pred_recovered     = preds_unscaled.T


# In[ ]:


def plot_actual_vs_pred(actual, pred, title):
    plt.figure(figsize=(8,5))
    plt.plot(actual, label="Actual", linewidth=2)
    plt.plot(pred, label="Predicted", linestyle="--")
    plt.title(title, fontsize=14)
    plt.xlabel("Time Step")
    plt.ylabel(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# Generate all three plots
plot_actual_vs_pred(true_cases,     pred_cases,     "Cases: Actual vs Predicted")
plot_actual_vs_pred(true_deaths,    pred_deaths,    "Deaths: Actual vs Predicted")
plot_actual_vs_pred(true_recovered, pred_recovered, "Recovered: Actual vs Predicted")


# In[ ]:


# Get true values from test set
cases_actual_test     = Y_test_unscaled[:, 0]
deaths_actual_test    = Y_test_unscaled[:, 1]
recovered_actual_test = Y_test_unscaled[:, 2]

# Predicted values from model
cases_pred_test     = preds_unscaled[:, 0]
deaths_pred_test    = preds_unscaled[:, 1]
recovered_pred_test = preds_unscaled[:, 2]

# Cases
print("Cases:")
print("  R²  :", r2_score(cases_actual_test, cases_pred_test))
print("  MSE :", mean_squared_error(cases_actual_test, cases_pred_test))
print()

# Deaths
print("Deaths:")
print("  R²  :", r2_score(deaths_actual_test, deaths_pred_test))
print("  MSE :", mean_squared_error(deaths_actual_test, deaths_pred_test))
print()

# Recovered
print("Recovered:")
print("  R²  :", r2_score(recovered_actual_test, recovered_pred_test))
print("  MSE :", mean_squared_error(recovered_actual_test, recovered_pred_test))


# In[ ]:


from sklearn.metrics import r2_score

r2_cases     = r2_score(true_cases,     pred_cases)
r2_deaths    = r2_score(true_deaths,    pred_deaths)
r2_recovered = r2_score(true_recovered, pred_recovered)

print("R² (cases):     ", r2_cases)
print("R² (deaths):    ", r2_deaths)
print("R² (recovered): ", r2_recovered)


# In[ ]:


def mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100

mape_cases     = mape(true_cases,     pred_cases)
mape_deaths    = mape(true_deaths,    pred_deaths)
mape_recovered = mape(true_recovered, pred_recovered)

print("MAPE (cases):     ", mape_cases)
print("MAPE (deaths):    ", mape_deaths)
print("MAPE (recovered): ", mape_recovered)


# In[ ]:




