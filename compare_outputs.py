import h5py
import numpy as np
from skimage.metrics import mean_squared_error
import sys

def check_outputs():
    try:
        with h5py.File('python_output.hdf5', 'r') as f:
            vol_py = f['ReconstructedVolume'][()]
    except Exception as e:
        print(f"Missing python_output.hdf5: {e}")
        return
        
    try:
        with h5py.File('cpu_output.hdf5', 'r') as f:
            vol_cpu = f['ReconstructedVolume'][()]
    except Exception as e:
        print(f"Missing cpu_output.hdf5: {e}")
        vol_cpu = None
        
    try:
        with h5py.File('gpu_output.hdf5', 'r') as f:
            vol_gpu = f['ReconstructedVolume'][()]
    except Exception as e:
        print(f"Missing gpu_output.hdf5: {e}")
        vol_gpu = None

    if vol_cpu is not None:
        diff_cpu = np.abs(vol_py - vol_cpu)
        max_err_cpu = np.max(diff_cpu)
        mse_cpu = mean_squared_error(vol_py, vol_cpu)
        print(f"--- CPU vs Python ---")
        print(f"Max Absolute Error: {max_err_cpu:e}")
        print(f"Mean Squared Error: {mse_cpu:e}")
        
    if vol_gpu is not None:
        diff_gpu = np.abs(vol_py - vol_gpu)
        max_err_gpu = np.max(diff_gpu)
        mse_gpu = mean_squared_error(vol_py, vol_gpu)
        print(f"--- GPU vs Python ---")
        print(f"Max Absolute Error: {max_err_gpu:e}")
        print(f"Mean Squared Error: {mse_gpu:e}")
        
    if vol_cpu is not None and vol_gpu is not None:
        diff_cpugpu = np.abs(vol_cpu - vol_gpu)
        max_err = np.max(diff_cpugpu)
        print(f"--- GPU vs CPU ---")
        print(f"Max Absolute Error: {max_err:e}")

if __name__ == '__main__':
    check_outputs()
