import h5py
import numpy as np
import matplotlib.pyplot as plt

def normalize(vol):
    v_min, v_max = np.min(vol), np.max(vol)
    if v_max > v_min:
        return (vol - v_min) / (v_max - v_min)
    return vol

def load_vol(path):
    try:
        with h5py.File(path, 'r') as f:
            return f['ReconstructedVolume'][()]
    except Exception as e:
        print(f"Error loading {path}: {e}")
        return None

def plot_slice_comparison(slice_py, slice_cpu, slice_gpu, title_suffix, filename):
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    
    if slice_py is not None:
        axes[0].imshow(slice_py, cmap='gray')
        axes[0].set_title(f'Python - {title_suffix}')
        axes[0].axis('off')
        
    if slice_cpu is not None:
        axes[1].imshow(slice_cpu, cmap='gray')
        axes[1].set_title(f'C++ CPU - {title_suffix}')
        axes[1].axis('off')
        
    if slice_gpu is not None:
        axes[2].imshow(slice_gpu, cmap='gray')
        axes[2].set_title(f'OpenCL GPU - {title_suffix}')
        axes[2].axis('off')
        
    if slice_py is not None and slice_gpu is not None:
        diff = np.abs(slice_py - slice_gpu)
        im = axes[3].imshow(diff, cmap='hot')
        axes[3].set_title(f'Abs Diff (Python vs GPU)')
        axes[3].axis('off')
        fig.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved {filename}")

def generate_comparisons(idx=64):
    v_py = load_vol('python_output.hdf5')
    v_cpu = load_vol('cpu_output.hdf5')
    v_gpu = load_vol('gpu_output.hdf5')

    # Y-slice: x-z plane -> v[:, idx, :]
    slice_py_y = v_py[:, idx, :] if v_py is not None else None
    slice_cpu_y = v_cpu[:, idx, :] if v_cpu is not None else None
    slice_gpu_y = v_gpu[:, idx, :] if v_gpu is not None else None
    plot_slice_comparison(slice_py_y, slice_cpu_y, slice_gpu_y, "Y-Slice", "comparison_y_slice.png")

    # Z-slice: x-y plane -> v[:, :, idx]
    slice_py_z = v_py[:, :, idx] if v_py is not None else None
    slice_cpu_z = v_cpu[:, :, idx] if v_cpu is not None else None
    slice_gpu_z = v_gpu[:, :, idx] if v_gpu is not None else None
    plot_slice_comparison(slice_py_z, slice_cpu_z, slice_gpu_z, "Z-Slice", "comparison_z_slice.png")

if __name__ == '__main__':
    generate_comparisons(64)
