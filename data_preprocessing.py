#!/usr/bin/env python
# coding: utf-8

# In[19]:


import pandas as pd


# In[20]:


index = pd.read_csv("csvs/Google_COVID_Repo/index.csv")
index = index[index['country_name']=='United States of America']


# In[21]:


# Read in Epidemiology Dataset
ep_df = pd.read_csv("csvs/Google_COVID_Repo/epidemiology.csv")
ep_df = ep_df[ep_df['location_key'] == 'US']  # national data only
ep_df = ep_df[['date','cumulative_confirmed', 'cumulative_deceased'
                ,'new_confirmed','new_deceased']]
ep_df


# In[22]:


D = 14  # average duration of illness in days

# Compute new recoveries: infections D days ago minus deaths D days ago
ep_df['new_recovered'] = ep_df['new_confirmed'].shift(D, fill_value=0) - ep_df['new_deceased'].shift(D, fill_value=0)

# Ensure no negative recoveries
ep_df['new_recovered'] = ep_df['new_recovered'].clip(lower=0)

# Cumulative recovered
ep_df['approx_recovered'] = ep_df['new_recovered'].cumsum()

# Optional: drop helper column
ep_df.drop(columns=['new_recovered'], inplace=True)

# Check first few rows
ep_df[['cumulative_confirmed', 'cumulative_deceased', 'approx_recovered']].head(20)


# In[23]:


vacc_df = pd.read_csv("csvs/Google_COVID_Repo/vaccinations.csv")
vacc_df = vacc_df[vacc_df['location_key'] == 'US']  # national data only
vacc_df = vacc_df[['date','cumulative_persons_fully_vaccinated']]
vacc_df


# In[24]:


gov_df = pd.read_csv("csvs/Google_COVID_Repo/oxford-government-response.csv")
gov_df = gov_df[gov_df['location_key'] == 'US']  # national data only
gov_df = gov_df[['date','stringency_index']]
gov_df


# In[25]:


# Now I need to join all of them together on the "Day" column
# Doing "Inner" joins to avoid missing data
# merged_df = pd.merge(ep_df, vacc_df, how='outer', on='date')
# merged_df = pd.merge(merged_df, gov_df, how='outer', on='date')
# merged_df


# In[26]:


merged_df = pd.merge(ep_df, vacc_df, how='outer', on='date')
merged_df = pd.merge(merged_df, gov_df, how='outer', on='date')
merged_df.iloc[400:410, :]


# In[28]:


print(merged_df.isna().sum())
#merged_df.to_csv('csvs/Google_COVID_Repo/Preprocessed_Google_Dataset2.csv', index=False, header=True)


# In[ ]:


# #### Nearest Neighbors Imputation
# from sklearn.impute import KNNImputer

# X = merged_df.drop(columns=['date'], inplace=False)

# imputer = KNNImputer(n_neighbors=5)
# X_imputed = imputer.fit_transform(X)

# X_imputed


# In[10]:


#### Iterative Imputation
from sklearn.experimental import enable_iterative_imputer  # VERY IMPORTANT
from sklearn.impute import IterativeImputer

# Drop the date column
X = merged_df.drop(columns=['date'], inplace=False)

# Create imputer
imputer = IterativeImputer(random_state=0)

# Fit + transform
X_imputed = imputer.fit_transform(X)

X_imputed


# In[12]:


imputed_df = pd.DataFrame(data=X_imputed, index=merged_df['date'], columns=X.columns)
print(imputed_df.isna().sum()) 
print(len(imputed_df))


# In[13]:


final_df = imputed_df.reset_index()
final_df


# In[14]:


imputed_df.to_csv('csvs/Google_COVID_Repo/Preprocessed_Google_Dataset_IterativeImputation.csv', index=False, header=True)


# In[ ]:




