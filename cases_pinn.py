#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# In[2]:


df = pd.read_csv('csvs/Google_COVID_Repo/Preprocessed_Google_Dataset_KNNImputation.csv')

# Need to make the "Day" column into numeric
df['day_num'] = df.index + 1

df.tail(5)


# In[3]:


# Data Training On
features = ['cumulative_deceased', 'approx_recovered',
            'cumulative_persons_fully_vaccinated','stringency_index']

# PREDICT DECEASED
targets = ['cumulative_confirmed']

X = df[features].values.astype(float)
Y = df[targets].values.astype(float)


# In[4]:


from sklearn.preprocessing import StandardScaler
import numpy as np
import torch

# 1. Scale day_num manually to [-1, 1]
day = df["day_num"].values.astype(float)
day_scaled = 2 * (day - day.min()) / (day.max() - day.min()) - 1

# 2. Standard-scale all OTHER input features
X_other = df[features].values.astype(float)

scaler_X = StandardScaler().fit(X_other)
X_other_scaled = scaler_X.transform(X_other)

# 3. Combine scaled day_num + other scaled features
X_scaled = np.column_stack([day_scaled, X_other_scaled])

# 4. Standard-scale the outputs (recommended for PINNs)
Y = df[targets].values.astype(float)

scaler_Y = StandardScaler().fit(Y)
Y_scaled = scaler_Y.transform(Y)

print("Day scale range:", day_scaled.min(), day_scaled.max())


# In[5]:


print(X_scaled)


# In[6]:


print(X_scaled.max())
print(Y_scaled.max())
print('--------')
print(X_scaled.min())
print(Y_scaled.min())


# In[7]:


# Transform to tenors
X_train = torch.tensor(X_scaled[:700], dtype=torch.float32, requires_grad=True)  # require_grad for physics residual
Y_train = torch.tensor(Y_scaled[:700], dtype=torch.float32)

X_test = torch.tensor(X_scaled[700:], dtype=torch.float32)  
Y_test = torch.tensor(Y_scaled[700:], dtype=torch.float32)


# In[8]:


import torch
import torch.nn as nn

class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.activation = nn.Tanh()
        layer_list = []
        for i in range(len(layers)-1):
            layer_list.append(nn.Linear(layers[i], layers[i+1]))
        self.layers = nn.ModuleList(layer_list)

        # Learnable epidemic parameters for cases only
        self.beta  = nn.Parameter(torch.rand(1))  # infection rate
        self.gamma = nn.Parameter(torch.rand(1))  # recovery rate
        self.mu    = nn.Parameter(torch.rand(1))  # mortality rate

    def forward(self, x):
        for i in range(len(self.layers)-2):  # all hidden layers
            x = self.activation(self.layers[i](x))
        return self.layers[-1](x)  # single output (cases)

    # --- Positivity-enforcing parameters ---
    @property
    def beta_pos(self):
        return torch.nn.functional.softplus(self.beta)

    @property
    def gamma_pos(self):
        return torch.nn.functional.softplus(self.gamma)
    
    @property
    def mu_pos(self):
        return torch.nn.functional.softplus(self.mu)


# In[9]:


def physics_residual_cases(X, model):
    # Predicted cumulative cases
    C_pred = model(X)

    # Identify feature indices
    day_idx        = 0
    deceased_idx   = features.index('cumulative_deceased')
    fully_vacc_idx = features.index('cumulative_persons_fully_vaccinated')
    string_idx     = features.index('stringency_index')
    recovered_idx  = features.index('approx_recovered')

    # Extract inputs
    V_f = X[:, fully_vacc_idx:fully_vacc_idx+1]   # vaccinated fraction
    D   = X[:, deceased_idx:deceased_idx+1]       # cumulative deaths
    R   = X[:, recovered_idx:recovered_idx+1]     # recovered fraction
    Sg  = X[:, string_idx:string_idx+1]           # stringency index

    # Compute active infections
    I = C_pred - R - D

    # Compute dC/dt w.r.t time
    dCdt = torch.autograd.grad(
        outputs=C_pred,
        inputs=X,
        grad_outputs=torch.ones_like(C_pred),
        create_graph=True
    )[0][:, day_idx:day_idx+1]

    # PINN equation for new infections:
    # dC/dt = β * (1 - V_f) * Sg * I
    # (stringency index reduces effective transmission)
    infection_term = model.beta_pos * (1 - V_f) * Sg * I

    # Optionally, you can include decay from recovery and deaths, but
    # those are already accounted for in I when computing fR and fD.
    # So simplest residual:
    f = dCdt - infection_term

    return f


# In[10]:


def loss_function(model, X, Y, phys_weight=0.05):
    # --- Data Loss (MSE for cases only) ---
    C_pred = model(X)
    mse_data = torch.mean((Y - C_pred)**2)

    # --- Physics Loss (SIRD residual) ---
    f = physics_residual_cases(X, model)
    mse_phys = torch.mean(f**2)

    # --- Combined Loss ---
    return mse_data + phys_weight * mse_phys


# In[ ]:


import random

# 1. Set Python random seed
random.seed(42)

# 2. Set NumPy random seed
np.random.seed(42)

# 3. Set PyTorch random seed
torch.manual_seed(42)

# 4. If using GPU
if torch.cuda.is_available():
    torch.cuda.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# In[20]:


model = PINN([5, 32, 32, 32, 1])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4) #, weight_decay=0.0001)

epochs = 5000
patience = 100       # number of epochs to wait for improvement
min_delta = 1e-6     # minimum change in loss to count as improvement
best_loss = float('inf')
wait = 0

final_epoch=0

for epoch in range(epochs):
    final_epoch += 1
    optimizer.zero_grad()
    loss = loss_function(model, X_train, Y_train[:,0:1], phys_weight=0.1)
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
            f"beta={model.beta_pos.item():.4f}  "
            f"gamma={model.gamma_pos.item():.4f}" 
            f"mu={model.mu_pos.item():.4f}")
print("stopped at " + str(final_epoch))


# In[21]:


print("\nFinal learned parameters:")
print(f"beta  (raw):  {model.beta.item():.4f}   →  beta_pos:   {model.beta_pos.item():.4f}")
print(f"gamma (raw):  {model.gamma.item():.4f}   →  alpha_pos:  {model.gamma_pos.item():.4f}")
print(f"mu (raw):  {model.mu.item():.4f}   →  alpha_pos:  {model.mu_pos.item():.4f}")


# In[22]:


# Predict on test set
Y_pred_scaled = model(X_test).detach().numpy() 
Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)  # Convert back to original units

# Only cases are predicted
C_pred = Y_pred[:, 0]  # Predicted Confirmed Cases


# In[23]:


import matplotlib.pyplot as plt

# Predict on test set
model.eval()
with torch.no_grad():
    Y_pred_scaled = model(X_test).detach().numpy()
    Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)  # Convert back to original units

# True cases
C_true = scaler_Y.inverse_transform(Y_test.numpy())[:, 0]

# Predicted cases
C_pred = Y_pred[:, 0]

# Plot
plt.figure(figsize=(10,5))
plt.plot(C_true, label="Actual Cases", color='blue')
plt.plot(C_pred, label="Predicted Cases", color='red', linestyle='--')
plt.xlabel("Test Sample Index")
plt.ylabel("Cumulative Cases")
plt.title("Predicted vs Actual Cases")
plt.legend()
plt.grid(True)
plt.show()


# In[24]:


import numpy as np
from sklearn.metrics import r2_score

r2_cases = r2_score(C_true, C_pred)
print(f"R² for predicted cumulative cases: {r2_cases:.4f}")


# In[25]:


def mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100  # returns percentage

mape_cases = mape(C_true, C_pred)

print("MAPE (cases):", mape_cases)


# In[17]:


## phys_weight = 0.075 gave me 28% mape and -3.4 R^2
## phys_weight = 0.1 gave me 
## phys_weight = 0.2 gave me 15% mape and -0.22 R^2
## phys_weight = 0.25 gave me 12% mape and 0.124 R^2
## phys_weight = 0.275 gave me 11.97% mape and 0.126 R^2
## phys_weight = 0.3 gave me 16% mape and -0.5 R^2


# In[26]:


torch.save(model.state_dict(), "saved_models/Cases_PINN.pth")

