#!/usr/bin/env python
# coding: utf-8

# In[1]:


import torch
import torch.nn as nn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# In[14]:


data_df = pd.read_csv('csvs/Google_COVID_Repo/Preprocessed_Google_Dataset_KNNImputation.csv')

# Need to make the "Day" column into numeric
data_df['day_num'] = df.index + 1

data_df.tail(5)


# In[15]:


# Data Training On
features = ['cumulative_confirmed', 'approx_recovered',
            'cumulative_persons_fully_vaccinated','stringency_index']

# PREDICT DECEASED
targets = ['cumulative_deceased']

X = data_df[features].values.astype(float)
Y = data_df[targets].values.astype(float)


# In[16]:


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


# In[17]:


print(X_scaled)


# In[18]:


print(X_scaled.max())
print(Y_scaled.max())
print('--------')
print(X_scaled.min())
print(Y_scaled.min())


# In[19]:


# Transform to tenors
X_train = torch.tensor(X_scaled[:700], dtype=torch.float32, requires_grad=True)  # require_grad for physics residual
Y_train = torch.tensor(Y_scaled[:700], dtype=torch.float32)

X_test = torch.tensor(X_scaled[700:], dtype=torch.float32)  
Y_test = torch.tensor(Y_scaled[700:], dtype=torch.float32)


# In[20]:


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


# In[47]:


def physics_residual_deaths(X, model):
    # Predict deaths
    D_pred = model(X)

    # Input indices
    day_idx        = 0
    cases_idx      = features.index('cumulative_confirmed')
    fully_vacc_idx = features.index('cumulative_persons_fully_vaccinated')
    recovered_idx  = features.index('approx_recovered')

    # Extract inputs
    C = X[:, cases_idx:cases_idx+1]       # cumulative confirmed cases
    R = X[:, recovered_idx:recovered_idx+1]   # recovered
    D = D_pred                              # predicted cumulative deaths

    # Compute active infected
    I = C - R - D

    # Time derivative w.r.t day number
    dDdt = torch.autograd.grad(
        D_pred, X,
        torch.ones_like(D_pred),
        create_graph=True
    )[0][:, day_idx:day_idx+1]

    # Physics residual
    f = dDdt - (model.mu_pos * I)

    return f


# In[48]:


def loss_function(model, X, Y, phys_weight=0.05):
    # --- Data Loss (MSE for cases only) ---
    C_pred = model(X)
    mse_data = torch.mean((Y - C_pred)**2)

    # --- Physics Loss (SIRD residual) ---
    f = physics_residual_deaths(X, model)
    mse_phys = torch.mean(f**2)

    # --- Combined Loss ---
    return mse_data + phys_weight * mse_phys


# In[49]:


model = PINN([5, 32, 32, 32, 1])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4, weight_decay=0.0001)

epochs = 4000
patience = 100       # number of epochs to wait for improvement
min_delta = 1e-6     # minimum change in loss to count as improvement
best_loss = float('inf')
wait = 0

final_epoch=0

for epoch in range(epochs):
    final_epoch += 1
    optimizer.zero_grad()
    loss = loss_function(model, X_train, Y_train[:,0:1], phys_weight=0.3)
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


# In[50]:


print("\nFinal learned parameters:")
print(f"beta  (raw):  {model.beta.item():.4f}   →  beta_pos:   {model.beta_pos.item():.4f}")
print(f"gamma (raw):  {model.gamma.item():.4f}   →  alpha_pos:  {model.gamma_pos.item():.4f}")
print(f"mu (raw):  {model.mu.item():.4f}   →  alpha_pos:  {model.mu_pos.item():.4f}")


# In[51]:


# Predict on test set
Y_pred_scaled = model(X_test).detach().numpy() 
Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)  # Convert back to original units

# Only cases are predicted
D_pred = Y_pred[:, 0]  # Predicted Confirmed Cases


# In[52]:


import matplotlib.pyplot as plt

# Predict on test set
model.eval()
with torch.no_grad():
    Y_pred_scaled = model(X_test).detach().numpy()
    Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)  # Convert back to original units

# True cases
D_true = scaler_Y.inverse_transform(Y_test.numpy())[:, 0]

# Predicted cases
D_pred = Y_pred[:, 0]

# Plot
plt.figure(figsize=(10,5))
plt.plot(D_true, label="Actual Deaths", color='blue')
plt.plot(D_pred, label="Predicted Deaths", color='red', linestyle='--')
plt.xlabel("Test Sample Index")
plt.ylabel("Cumulative Deaths")
plt.title("Predicted vs Actual Deaths")
plt.legend()
plt.grid(True)
plt.show()


# In[53]:


import numpy as np
from sklearn.metrics import r2_score

r2_cases = r2_score(D_true, D_pred)
print(f"R² for predicted cumulative cases: {r2_cases:.4f}")


# In[54]:


def mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100  # returns percentage

mape_cases = mape(D_true,D_pred)

print("MAPE (cases):", mape_cases)


# In[46]:


## phys_weight = 0.1 (and 750 train split) gave me 
## phys_weight = 0.2 gave me 32% mape and -4 R^2
## phys_weight = 0.3 gave me 33% mape and -4.7 R^2


# In[55]:


torch.save(model.state_dict(), "saved_models/Deaths_PINN.pth")


# In[ ]:




