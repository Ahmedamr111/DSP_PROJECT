import sys
import os
import numpy as np

# Add current directory to path to import Task1
sys.path.append(os.getcwd())
from Task1 import compute_correlation

def read_signal(filename):
    indices = []
    values = []
    with open(filename, "r") as f:
        lines = f.readlines()
    # Skip header if present (format: 0\n1\nN\n...)
    # The provided files seem to have:
    # 0
    # 1
    # 5
    # 0 2
    # ...
    start_line = 0
    if len(lines) > 3:
        try:
            int(lines[0])
            int(lines[1])
            N = int(lines[2])
            start_line = 3
        except:
            pass
            
    for line in lines[start_line:]:
        parts = line.strip().split()
        if len(parts) >= 2:
            indices.append(int(parts[0]))
            values.append(float(parts[1]))
    return indices, values

def compare_signals(expected_file, your_indices, your_samples):
    expected_indices=[]
    expected_samples=[]
    with open(expected_file, 'r') as f:
        line = f.readline()
        line = f.readline()
        line = f.readline()
        line = f.readline()
        while line:
            L=line.strip()
            if len(L.split(' '))==2:
                L=line.split(' ')
                V1=int(L[0])
                V2=float(L[1])
                expected_indices.append(V1)
                expected_samples.append(V2)
                line = f.readline()
            else:
                break
                
    print("Comparing with:", expected_file)
    
    if len(expected_samples) != len(your_samples):
        print(f"Test failed: Length mismatch. Expected {len(expected_samples)}, Got {len(your_samples)}")
        return False
        
    for i in range(len(your_indices)):
        if your_indices[i] != expected_indices[i]:
            print(f"Test failed: Index mismatch at {i}. Expected {expected_indices[i]}, Got {your_indices[i]}")
            return False
            
    for i in range(len(expected_samples)):
        if abs(your_samples[i] - expected_samples[i]) < 0.01:
            continue
        else:
            print(f"Test failed: Value mismatch at {i}. Expected {expected_samples[i]}, Got {your_samples[i]}")
            return False
            
    print("Test passed successfully!")
    return True

def test_point1():
    base_dir = "Point1 Correlation"
    f1 = os.path.join(base_dir, "Corr_input signal1.txt")
    f2 = os.path.join(base_dir, "Corr_input signal2.txt")
    f_out = os.path.join(base_dir, "CorrOutput.txt")
    
    i1, v1 = read_signal(f1)
    i2, v2 = read_signal(f2)
    
    print("Signal 1:", v1)
    print("Signal 2:", v2)
    
    # Run Normalized Correlation
    idx_out, val_out = compute_correlation(i1, v1, i2, v2, periodic=True, norm_mode='normalized')
    
    print("Computed Output:", val_out)
    
    compare_signals(f_out, idx_out, val_out)

if __name__ == "__main__":
    test_point1()
