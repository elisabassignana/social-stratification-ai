import pandas as pd

df = pd.read_csv('data/all_countries.csv')
df['group'] = df['adoption'].map({1: 'adopters', 0: 'non-adopters'})
df['minutes'] = df['Duration (in seconds)'] / 60

print(df.groupby('group')['minutes'].agg(['count', 'mean', 'median']).round(1))
