#!/usr/bin/env python
# coding: utf-8

# In[1]:


# Import libraries 

import pandas as pd
import seaborn as sns
import numpy as np

import matplotlib
import matplotlib.pyplot as plt
plt.style.use('ggplot')
from matplotlib.pyplot import figure

get_ipython().run_line_magic('matplotlib', 'inline')
matplotlib.rcParams['figure.figsize'] = (12,8) #adjust configuration of the plots we will create


# Read in the data

df = pd.read_csv(r'/Users/amyk/Desktop/movies.csv')


# In[2]:


# Now let's take a look at the data

df.head()


# In[3]:


# We need to see if we have any missing data
# Let's loop through the data and see if there is anything missing

for col in df.columns:
    pct_missing = np.mean(df[col].isnull())
    print('{} - {}%'.format(col, round(pct_missing*100)))


# In[4]:


# Data Types for our columns

print(df.dtypes)


# In[5]:


# change data type of columns

# Fill NaN values with 0 before converting to int

df['budget'] = df['budget'].fillna(0).astype('int64')
df['gross'] = df['gross'].fillna(0).astype('int64')


# In[6]:


df['budget'] = df['budget'].astype('int64')
df['gross'] = df['gross'].astype('int64')


# In[30]:


df

df.head()


# In[34]:


# create correct year column
# Convert the 'released' column to string first to handle non-string values

df['yearcorrect'] = df['released'].astype(str).str.extract(r'(\d{4})')

df.head()


# In[35]:


# Order our Data a little bit to see

df.sort_values(by=['gross'], inplace=False, ascending=False)

df.head()


# In[10]:


df = df.sort_values(by=['gross'], inplace=False, ascending=False)

df.head()


# In[11]:


pd.set_option('display.max_rows', None)

df.head()


# In[12]:


# drop any duplicates


# In[13]:


df

df.head()


# In[14]:


#scatter plot with budget vs gross

plt.scatter(x=df['budget'], y=df['gross'])

plt.title('Budget vs Gross Earnings')

plt.xlabel('Gross Earnings')

plt.ylabel('Budget for Film')

plt.show            


# In[ ]:





# In[15]:


df.head()


# In[16]:


# plot budget vs gross using seaborn

sns.regplot(x="budget", y="gross", data=df, scatter_kws={"color": "red"}, line_kws={"color": "blue"})


# In[ ]:





# In[17]:


# Lets start looking at correlations


# In[18]:


numeric_df = df.select_dtypes(include=['number'])  # This selects only numeric columns
numeric_df.corr(method='pearson')

#pearson, kendall, spearman


# In[19]:


# high correlation bw budget and gross
# i was right


# In[20]:


# Select only numeric columns for correlation calculation

numeric_df = df.select_dtypes(include=['number'])  # This filters out non-numeric columns

correlation_matrix = numeric_df.corr(method='pearson')

sns.heatmap(correlation_matrix, annot=True)

plt.title('Correlation Matrix for Numeric Features')

plt.xlabel('Movie Features')

plt.ylabel('Movie Features')

plt.show()


# In[21]:


# Looks at company

df.head()


# In[22]:


df_numerized = df

for col_name in df_numerized.columns:
    if(df_numerized[col_name].dtype == 'object'): 
        df_numerized[col_name] = df_numerized[col_name].astype('category')
        df_numerized[col_name] = df_numerized[col_name].cat.codes

df_numerized



# In[23]:


df.head()


# In[24]:


correlation_matrix = df_numerized.corr(method='pearson')

sns.heatmap(correlation_matrix, annot=True)

plt.title('Correlation Matrix for Numeric Features')

plt.xlabel('Movie Features')

plt.ylabel('Movie Features')

plt.show()


# In[36]:


df_numerized.corr()

df.head()


# In[26]:


correlation_mat = df_numerized.corr()

corr_pairs = correlation_mat.unstack()

corr_pairs


# In[27]:


sorted_pairs = corr_pairs.sort_values()

sorted_pairs


# In[28]:


high_corr = sorted_pairs[(sorted_pairs) > 0.5]

high_corr


# In[29]:


# votes and budget show to have the highest correlation to gross earning

# company has low correlation
# hence our assumption was wrong


# In[ ]:




