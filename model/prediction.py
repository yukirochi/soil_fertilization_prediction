from snowflake_info import df
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from plot import plot_forrest, plot_feature_importance


x = np.array(df[['N','P','K']]).reshape(-1,3)
y = np.array(df['OUTPUT']).reshape(-1,1)

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.33, random_state=42)

clf = RandomForestClassifier(n_estimators=100)
clf.fit(x_train, y_train)

y_pred = clf.predict(x_test)

features = ['N','P','K']

# plot_forrest(y, clf, features)
# plot_feature_importance(clf, features)
# print(accuracy_score(y_test, y_pred))

print(f'accuracy rate : {accuracy_score(y_test, y_pred) * 100:.2f}%')