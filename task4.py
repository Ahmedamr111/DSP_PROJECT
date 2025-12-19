# task4.py - Convolution module

def convolution(indices1, values1, indices2, values2):
    """
    Compute convolution of two signals with arbitrary indices.
    Returns (result_indices, result_values)
    """
    res = {}
    for a_idx, a_val in zip(indices1, values1):
        for b_idx, b_val in zip(indices2, values2):
            n = a_idx + b_idx
            res[n] = res.get(n, 0.0) + a_val * b_val
    res_indices = sorted(res.keys())
    res_values = [res[k] for k in res_indices]
    return res_indices, res_values
