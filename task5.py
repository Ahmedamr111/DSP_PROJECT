# task5.py - DFT and IDFT module
import numpy as np

def DFT(values):
    """
    Compute DFT (complex) using manual summation formula.
    X[k] = sum_{n=0}^{N-1} x[n] * exp(-j * 2*pi * k * n / N)
    Returns complex array.
    """
    x = np.array(values, dtype=float)
    N = len(x)
    X = np.zeros(N, dtype=complex)
    
    for k in range(N):
        sum_val = 0.0 + 0.0j
        for n in range(N):
            angle = -2 * np.pi * k * n / N
            sum_val += x[n] * (np.cos(angle) + 1j * np.sin(angle))
        X[k] = sum_val
        
    return X

def IDFT(X):
    """
    Compute IDFT (inverse DFT) from complex spectrum.
    x[n] = (1/N) * sum_{k=0}^{N-1} X[k] * exp(j * 2*pi * k * n / N)
    Returns complex array.
    """
    X = np.array(X, dtype=complex)
    N = len(X)
    x = np.zeros(N, dtype=complex)
    
    for n in range(N):
        sum_val = 0.0 + 0.0j
        for k in range(N):
            angle = 2 * np.pi * k * n / N
            sum_val += X[k] * (np.cos(angle) + 1j * np.sin(angle))
        x[n] = sum_val / N
        
    return x
