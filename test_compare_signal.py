import sys
import os
import numpy as np

# Add current directory to path to import Task1
sys.path.append(os.getcwd())
from Task1 import SignalSamplesAreEqual

def test_signal_compare():
    print("Testing SignalSamplesAreEqual...")
    
    # Case 1: Identical signals
    idx1 = [0, 1, 2]
    val1 = [1.0, 2.0, 3.0]
    if SignalSamplesAreEqual(idx1, val1, idx1, val1):
        print("Case 1 Passed (Identical)")
    else:
        print("Case 1 Failed")
        
    # Case 2: Different values within tolerance
    val2 = [1.005, 2.005, 3.005] # Diff 0.005 < 0.01
    if SignalSamplesAreEqual(idx1, val1, idx1, val2):
        print("Case 2 Passed (Within tolerance)")
    else:
        print("Case 2 Failed")
        
    # Case 3: Different values outside tolerance
    val3 = [1.02, 2.0, 3.0] # Diff 0.02 > 0.01
    if not SignalSamplesAreEqual(idx1, val1, idx1, val3):
        print("Case 3 Passed (Outside tolerance)")
    else:
        print("Case 3 Failed")
        
    # Case 4: Different indices
    idx2 = [0, 1, 3]
    if not SignalSamplesAreEqual(idx1, val1, idx2, val1):
        print("Case 4 Passed (Diff indices)")
    else:
        print("Case 4 Failed")

if __name__ == "__main__":
    test_signal_compare()
