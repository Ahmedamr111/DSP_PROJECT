import numpy as np

def format_val_for_output(val, decimals):
    return f"{val:.{decimals}f}"

def compute_quantization(sig, L, is_bits_mode):
    sig = np.array(sig)
    min_val, max_val = sig.min(), sig.max()
    
    if L <= 0: L = 1
    
    if max_val == min_val:
        delta = 1.0
    else:
        delta = (max_val - min_val) / L
        
    quantized_sig = []
    q_indices = []
    errors = []
    
    for val in sig:
        if delta == 0:
            q_idx = 0
        else:
            q_idx = int(np.floor((val - min_val) / delta))
            if q_idx >= L:
                q_idx = L - 1
        
        q_val = min_val + (q_idx * delta) + (delta / 2.0)
        
        quantized_sig.append(q_val)
        q_indices.append(q_idx)
        errors.append(q_val - val)
        
    return quantized_sig, q_indices, errors

def read_file(filename):
    with open(filename, 'r') as f:
        lines = f.readlines()
    # Skip first 3 lines (0, 0, N)
    data = []
    for line in lines[3:]:
        parts = line.strip().split()
        if len(parts) >= 2:
            data.append(float(parts[1]))
    return data

def read_expected(filename, is_bits_mode):
    with open(filename, 'r') as f:
        lines = f.readlines()
    # Skip first 3 lines
    expected_lines = []
    for line in lines[3:]:
        expected_lines.append(line.strip())
    return expected_lines

def test_quan1():
    print("Testing Quan1...")
    input_file = "Quan1_input.txt"
    expected_file = "Quan1_Out.txt"
    
    sig = read_file(input_file)
    bits = 3
    L = 2**bits
    
    q_sig, q_idx, errs = compute_quantization(sig, L, is_bits_mode=True)
    
    expected = read_expected(expected_file, True)
    
    bits_needed = 3
    
    passed = True
    for i in range(len(sig)):
        code = format(q_idx[i], f'0{bits_needed}b')
        qval = q_sig[i]
        line = f"{code} {format_val_for_output(qval, 3)}"
        # Check against expected
        # Expected might have different spacing, so split and compare
        exp_parts = expected[i].split()
        act_parts = line.split()
        
        if exp_parts[0] != act_parts[0]: # Code
            print(f"Mismatch at {i}: Code {act_parts[0]} != {exp_parts[0]}")
            passed = False
        
        # Value might have rounding diffs
        if abs(float(exp_parts[1]) - float(act_parts[1])) > 0.001:
            print(f"Mismatch at {i}: Val {act_parts[1]} != {exp_parts[1]}")
            passed = False
            
    if passed:
        print("Quan1 Passed!")
    else:
        print("Quan1 Failed!")

def test_quan2():
    print("Testing Quan2...")
    input_file = "Quan2_input.txt"
    expected_file = "Quan2_Out.txt"
    
    sig = read_file(input_file)
    L = 4
    
    q_sig, q_idx, errs = compute_quantization(sig, L, is_bits_mode=False)
    
    expected = read_expected(expected_file, False)
    
    bits_needed = 2
    
    passed = True
    for i in range(len(sig)):
        interval_idx = q_idx[i] + 1
        code = format(q_idx[i], f'0{bits_needed}b')
        qval = q_sig[i]
        err = errs[i]
        
        # Format: IntervalIndex Encoded Quantized Error
        # Expected: 1 00 -1.485 -0.265
        
        line = f"{interval_idx} {code} {format_val_for_output(qval, 3)} {format_val_for_output(err, 3)}"
        
        exp_parts = expected[i].split()
        act_parts = line.split()
        
        # Interval
        if exp_parts[0] != act_parts[0]:
            print(f"Mismatch at {i}: Interval {act_parts[0]} != {exp_parts[0]}")
            passed = False
            
        # Code
        if exp_parts[1] != act_parts[1]:
            print(f"Mismatch at {i}: Code {act_parts[1]} != {exp_parts[1]}")
            passed = False
            
        # Quantized
        if abs(float(exp_parts[2]) - float(act_parts[2])) > 0.001:
            print(f"Mismatch at {i}: Val {act_parts[2]} != {exp_parts[2]}")
            passed = False
            
        # Error
        if abs(float(exp_parts[3]) - float(act_parts[3])) > 0.001:
            print(f"Mismatch at {i}: Error {act_parts[3]} != {exp_parts[3]}")
            passed = False

    if passed:
        print("Quan2 Passed!")
    else:
        print("Quan2 Failed!")

if __name__ == "__main__":
    test_quan1()
    test_quan2()
