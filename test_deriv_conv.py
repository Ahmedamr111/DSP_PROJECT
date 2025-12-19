import sys
import os
import numpy as np

# Add current directory to path to import Task1
sys.path.append(os.getcwd())
from Task1 import read_signal_from_file, second_derivative_indices_values, convolve_arbitrary_index_sequences

def test_derivative():
    print("Testing 2nd Derivative...")
    input_file = r"testcases\testcases\Derivative testcases\Derivative_input.txt"
    expected_file = r"testcases\testcases\Derivative testcases\2nd_derivative_out.txt"
    
    i_vals, v_vals = read_signal_from_file(input_file)
    if not i_vals:
        print("Error: Could not read Derivative input.")
        return

    _, sv = second_derivative_indices_values(i_vals, v_vals)
    
    # Apply the fix logic: drop first 2 samples
    if len(sv) > 2:
        sv_trim = sv[2:]
    else:
        sv_trim = []
        
    # Read expected
    exp_i, exp_v = read_signal_from_file(expected_file)
    
    if len(sv_trim) != len(exp_v):
        print(f"Length mismatch! Got {len(sv_trim)}, Expected {len(exp_v)}")
        return
        
    if np.allclose(sv_trim, exp_v, atol=1e-3):
        print("2nd Derivative Passed!")
    else:
        print("2nd Derivative Failed!")
        print("Got:", sv_trim[:5])
        print("Exp:", exp_v[:5])

def test_convolution():
    print("Testing Convolution...")
    file1 = r"testcases\testcases\Convolution testcases\Signal 1.txt"
    file2 = r"testcases\testcases\Convolution testcases\Signal 2.txt"
    expected_file = r"testcases\testcases\Convolution testcases\Conv_output.txt"
    
    i1, v1 = read_signal_from_file(file1)
    i2, v2 = read_signal_from_file(file2)
    
    ci, cv = convolve_arbitrary_index_sequences(i1, v1, i2, v2)
    
    exp_i, exp_v = read_signal_from_file(expected_file)
    
    if len(ci) != len(exp_i):
        print(f"Length mismatch! Got {len(ci)}, Expected {len(exp_i)}")
        return
        
    if not np.array_equal(ci, exp_i):
        print("Indices mismatch!")
        return
        
    if np.allclose(cv, exp_v, atol=1e-3):
        print("Convolution Passed!")
    else:
        print("Convolution Failed!")
        print("Got:", cv)
        print("Exp:", exp_v)

if __name__ == "__main__":
    test_derivative()
    test_convolution()
