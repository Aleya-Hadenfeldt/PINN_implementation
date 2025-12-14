#!/usr/bin/env python
# coding: utf-8

# In[4]:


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
features = ['cumulative_deceased', 'cumulative_confirmed',
            'cumulative_persons_fully_vaccinated','stringency_index']

# Data for Predictions
targets = ['approx_recovered']

X = data_df[features].values.astype(float)   # includes day_num and all features
Y = data_df[targets].values.astype(float)  # cases, deaths, recovered, or single target


# In[16]:


from sklearn.preprocessing import StandardScaler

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


# In[17]:


print(X_scaled.max())
print(Y_scaled.max())
print('--------')
print(X_scaled.min())
print(Y_scaled.min())


# In[18]:


# Transform to tenors
X_train = torch.tensor(X_scaled[:700], dtype=torch.float32, requires_grad=True)  # require_grad for physics residual
Y_train = torch.tensor(Y_scaled[:700], dtype=torch.float32)

X_test = torch.tensor(X_scaled[700:], dtype=torch.float32)  
Y_test = torch.tensor(Y_scaled[700:], dtype=torch.float32)


# In[19]:


import torch
import torch.nn as nn

class PINN(nn.Module):
    def __init__(self, layers):
        super(PINN, self).__init__()
        self.activation = nn.Tanh()
#         self.dropout_rate = 0.1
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


# In[51]:


def physics_residual_recovered(X, model):
    # Model prediction (recovered)
    R_pred = model(X)

    # Input indices
    day_idx        = 0
    cases_idx      = features.index('cumulative_confirmed')
    fully_vacc_idx = features.index('cumulative_persons_fully_vaccinated')
    deceased_idx   = features.index('cumulative_deceased')
    
    # Extract inputs
    C = X[:, cases_idx:cases_idx+1]     # cumulative confirmed cases
    D = X[:, deceased_idx:deceased_idx+1]   # cumulative deaths
    R = R_pred                             # predicted recovered
    V_f = X[:, fully_vacc_idx:fully_vacc_idx+1]  # optional if you use S_pop

    # Compute active infected
    I = C - R - D

    # Time derivative w.r.t day number
    dRdt = torch.autograd.grad(
        R_pred, X,
        torch.ones_like(R_pred),
        create_graph=True
    )[0][:, day_idx:day_idx+1]

    # SIRD-inspired physics residual for recovered
    f = dRdt - (model.gamma_pos * I)

    return f


# In[52]:


def loss_function(model, X, Y, phys_weight):
    # Model prediction (recovered)
    R_pred = model(X)
    
    # Data loss (MSE)
    mse_data = torch.mean((Y - R_pred)**2)

    # Physics residual
    f = physics_residual_recovered(X, model)  # uses R_pred internally
    mse_phys = torch.mean(f**2)

    # Total loss
    return mse_data + phys_weight * mse_phys


# In[66]:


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


# In[113]:


model = PINN([5, 32, 32, 32, 1])
optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

epochs = 5000
patience = 100       # number of epochs to wait for improvement
min_delta = 1e-5   # minimum change in loss to count as improvement
best_loss = float('inf')
wait = 0

final_epoch=0

for epoch in range(epochs):
    final_epoch += 1
    optimizer.zero_grad()
    loss = loss_function(model, X_train, Y_train, phys_weight=0.15)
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
        print(f"Epoch {epoch}, Loss: {current_loss:.6f}, beta={model.beta_pos.item():.3f}")
print("stopped at " + str(final_epoch))


# In[114]:


print("\nFinal learned parameters:")
print(f"beta  (raw):  {model.beta.item():.4f}   →  beta_pos:   {model.beta_pos.item():.4f}")
print(f"gamma (raw):  {model.gamma.item():.4f}   →  alpha_pos:  {model.gamma_pos.item():.4f}")
print(f"mu (raw):  {model.mu.item():.4f}   →  alpha_pos:  {model.mu_pos.item():.4f}")


# In[115]:


# Predict on test set
Y_pred_scaled = model(X_test).detach().numpy() 
Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)  # Convert back to original units

# Only cases are predicted
R_pred = Y_pred[:, 0]  # Predicted Confirmed Cases


# In[116]:


import matplotlib.pyplot as plt

# Predict on test set
model.eval()
with torch.no_grad():
    Y_pred_scaled = model(X_test).detach().numpy()
    Y_pred = scaler_Y.inverse_transform(Y_pred_scaled)  # Convert back to original units

# True cases
R_true = scaler_Y.inverse_transform(Y_test.numpy())[:, 0]

# Predicted cases
R_pred = Y_pred[:, 0]

# Plot
plt.figure(figsize=(10,5))
plt.plot(R_true, label="Actual Recovered", color='blue')
plt.plot(R_pred, label="Predicted Recovered", color='red', linestyle='--')
plt.xlabel("Test Sample Index")
plt.ylabel("Cumulative Recovered")
plt.title("Predicted vs Actual Recovered")
plt.legend()
plt.grid(True)
plt.show()


# In[117]:


import numpy as np
from sklearn.metrics import r2_score, mean_squared_error

r2_cases = r2_score(R_true, R_pred)
print(f"R² for predicted cumulative cases: {r2_cases:.4f}")


# In[118]:


def mape(y_true, y_pred):
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    return np.mean(np.abs((y_true - y_pred) / (y_true + 1e-8))) * 100  # returns percentage

mape_cases = mape(R_true, R_pred)

print("MAPE (cases):", mape_cases)


# In[94]:


## phys_weight = 0.05 gave me 
## phys_weight = 0.1 gave me a % mape and  R^2
## phys_weight = 0.2 gave me 20% mape and -0.9 R^2


# In[119]:


torch.save(model.state_dict(), "saved_models/Recovered_PINN.pth")


# In[ ]:




