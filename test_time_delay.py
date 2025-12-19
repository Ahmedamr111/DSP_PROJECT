import sys
import os
import numpy as np

# Add current directory to path to import Task1
sys.path.append(os.getcwd())
from Task1 import compute_time_delay, read_signal_from_file

def test_time_delay():
    # Paths to provided files
    file1 = r"Point2 Time analysis\TD_input signal1.txt"
    file2 = r"Point2 Time analysis\TD_input signal2.txt"
    
    # Read signals
    i1, v1 = read_signal_from_file(file1)
    i2, v2 = read_signal_from_file(file2)
    
    if not v1 or not v2:
        print("Error: Could not read input files.")
        return

    # Fs from "Fs and expected output.txt"
    Fs = 100.0
    expected_delay = 5 / 100.0 # 0.05
    
    # Compute delay
    delay = compute_time_delay(i1, v1, i2, v2, Fs)
    
    print(f"Computed Delay: {delay}")
    print(f"Expected Delay: {expected_delay}")
    
    if np.isclose(delay, expected_delay):
        print("Time Delay Test Passed!")
    else:
        print("Time Delay Test Failed!")

if __name__ == "__main__":
    test_time_delay()
