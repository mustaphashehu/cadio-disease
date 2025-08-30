import numpy as np
import matplotlib.pyplot as plt
import pandas as pd



def load_data(filename):
    df = pd.read_csv(filename)
    X = df.drop(columns=["id", "cardio"]).values
    y = df["cardio"].values
    return X, y

def sig(z):
 
    return 1/(1+np.exp(-z))

def sigmoid(z):
    z = np.clip( z, -500, 500 )
    g = 1.0/(1.0+np.exp(-z))

    return g

def map_feature(X1, X2):
    """
    Feature mapping function to polynomial features    
    """
    X1 = np.atleast_1d(X1)
    X2 = np.atleast_1d(X2)
    degree = 6
    out = []
    for i in range(1, degree+1):
        for j in range(i + 1):
            out.append((X1**(i-j) * (X2**j)))
    return np.stack(out, axis=1)


def plot_data(X, y, pos_label="y=1", neg_label="y=0"):
    positive = y == 1
    negative = y == 0

    plt.scatter(X[positive, 0], X[positive, 1], 
                marker="+", c="k", label=pos_label)
    # Plot negative examples
    plt.scatter(X[negative, 0], X[negative, 1], 
                marker="o", c="y", label=neg_label)
    
    plt.xlabel("")
    plt.ylabel("Feature 2")
    plt.legend()
    plt.title("Classification Dataset")
    plt.show()
    
def plot_classification_data(X, y, feature_x=0, feature_y=1, pos_label="y=1", neg_label="y=0"):
    positive = y == 1
    negative = y == 0
    
    plt.scatter(X[positive, feature_x], X[positive, feature_y], c="red", marker="+", label=pos_label)
    plt.scatter(X[negative, feature_x], X[negative, feature_y], c="blue", marker="o", label=neg_label)
    
    plt.xlabel(f"Feature {feature_x}")
    plt.ylabel(f"Feature {feature_y}")
    plt.legend()
    plt.show()
    
def plot_feature_vs_target(X, y, feature_index, feature_name="Feature"):
    plt.figure(figsize=(6, 4))
    
    y_jittered = y + (np.random.rand(len(y)) - 0.5) * 0.1
    
    plt.scatter(X[:, feature_index], y_jittered, c=y, cmap="bwr", alpha=0.6, edgecolors="k")
    
    plt.xlabel(feature_name)
    plt.ylabel("Cardio (0=No, 1=Yes)")
    plt.title(f"{feature_name} vs Target")
    plt.show()
    

def plot_decision_boundary(w, b, X, y):
     
    plot_data(X[:, 0:2], y)
    
    if X.shape[1] <= 2:
        plot_x = np.array([min(X[:, 0]), max(X[:, 0])])
        plot_y = (-1. / w[1]) * (w[0] * plot_x + b)
        
        plt.plot(plot_x, plot_y, c="b")
        
    else:
        u = np.linspace(-1, 1.5, 50)
        v = np.linspace(-1, 1.5, 50)
        
        z = np.zeros((len(u), len(v)))
        for i in range(len(u)):
            for j in range(len(v)):
                z[i,j] = sig(np.dot(map_feature(u[i], v[j]), w) + b)
        
   
        z = z.T
        
        plt.contour(u,v,z, levels = [0.5], colors="g")

        