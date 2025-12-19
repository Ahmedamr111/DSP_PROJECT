import sys
import os
import numpy as np

# Add current directory to path to import Task1
sys.path.append(os.getcwd())
from Task1 import compute_correlation

def test_handwritten():
    s1 = [4, 3, 1, 6]
    s2 = [5, 2, 3, 0]
    
    # Periodic, 1/N
    _, res = compute_correlation([], s1, [], s2, periodic=True, norm_mode='1/N')
    expected = [7.25, 11.75, 7.25, 8.75]
    
    print("Result:", res)
    print("Expected:", expected)
    
    if np.allclose(res, expected):
        print("Handwritten Test Passed!")
    else:
        print("Handwritten Test Failed!")

if __name__ == "__main__":
    test_handwritten()
