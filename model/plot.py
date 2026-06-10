from sklearn.tree import plot_tree
import matplotlib.pyplot as plt
import numpy as np


def plot_forrest(y, clf, features):
    class_labels = [str(c) for c in np.unique(y)]
    
    # 1. Significantly increased figsize for a complete tree
    plt.figure(figsize=(25, 12)) 
    
    plot_tree(clf.estimators_[0], 
            feature_names=features, 
            class_names=class_labels,
            max_depth=4,       # <-- Set to None to show the complete tree
            filled=True, 
            rounded=True,
            fontsize=8)          # <-- Slightly lower font size to prevent overlapping

    plt.title("Complete Decision Tree Structure (Tree #1 in Forest)", fontsize=16)
    
    # 2. Save with high DPI so you can zoom in on the file to read it
    plt.savefig('tree_structure.png', dpi=400, bbox_inches='tight')
    plt.close() # Closes the plot window to free up memory
    
    print("Saved complete tree structure plot!")
    
    
def plot_feature_importance(clf, features):
    
    importance = clf.feature_importances_

    indices = np.argsort(importance)[::-1]
    sorted_features = [features[i] for i in indices]


    plt.figure(figsize=(8, 5))
    plt.title("Feature Importances for Crop/Soil Output", fontsize=14)
    plt.bar(range(len(importance)), importance[indices], color="mediumseagreen", align="center")


    plt.xticks(range(len(importance)), sorted_features, fontsize=12)
    plt.ylabel("Importance Score", fontsize=12)
    plt.xlabel("Nutrients", fontsize=12)
    plt.tight_layout()

    plt.savefig('importances.png', dpi=300, bbox_inches='tight')
    print("Saved zoomed time series plot!")