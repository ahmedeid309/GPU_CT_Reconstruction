# GPU CT Reconstruction

**Repository:** [https://github.com/AhmedSobeih/GPU_CT_Reconstruction](https://github.com/AhmedSobeih/GPU_CT_Reconstruction)

This project implements a highly optimized 3D Cone-Beam Computed Tomography (CBCT) mathematical reconstruction pipeline. Based on the Feldkamp, Davis, and Kress (FDK) algorithm, the architecture processes X-ray attenuation projection images and backprojects them into a unified volumetric representation.

To overcome the intensive $O(N^3)$ computational bottleneck of iterating through voxels over hundreds of projection angles, the project features three separate execution pipelines designed to benchmark scaling performance on a $128 \times 128 \times 128$ dataset:
1.  **Python Baseline**: A dense NumPy serial implementation referencing `scipy.interpolate` and mathematical analytical standards.
2.  **C++ CPU (`OpenMP`)**: A compiled scalar pipeline leveraging `#pragma omp` parallel loops distributed across multiple host cores.
3.  **OpenCL GPU (`C++ wrapper`)**: A massively parallelized pipeline dynamically deploying 2D and 3D NDRange threaded convolutions directly onto GPU hardware kernels.

---

## Benchmark Metrics
Using the `proj_shepplogan128.hdf5` phantom dataset natively embedded within this repository, benchmarking the implementations strictly on a single node demonstrates the massive necessity of dimensional hardware offloading via OpenCL. 

Specifically, the geometric **Backprojection** stage completes in $\sim 2.1$ seconds on the OpenCL hardware, accelerating the OpenMP CPU multi-threaded implementation ($6.4$ seconds) by essentially exactly **$3.0\times$**.

Numerical fidelity is perfectly maintained entirely, yielding a Mean Squared Error (MSE) of just $1.076 \times 10^{-7}$ against the Python `float64` standard due entirely to hardware casting definitions (`float32`).

---

## Dependencies
Ensure your environment supports compiled C++ dependencies:
*   GCC/G++ 12+ (OpenMP Supported)
*   **Meson & Ninja** (For OpenCL GPU building)
*   **CMake 3.12+** (For C++ CPU building)
*   **HDF5** (`libhdf5-dev`, `libhdf5-openmpi-dev`)
*   **FFTW3** (`libfftw3-dev`)
*   **OpenCL Headers and Drivers** (`ocl-icd-opencl-dev`)
*   **Python 3.10+** (Optional: for benchmarking validation)
    *   `h5py`, `numpy`, `matplotlib`, `scikit-image`

---

## Build & Execution Instructions

### 1. Building the OpenCL GPU Code
The primary OpenCL implementation targets the `.cl` kernels instantiated by a `meson` build graph. It outputs a native executable binary targeting the active device context.

```bash
# From the root directory:
meson setup builddir
meson compile -C builddir

# Execute:
./builddir/CTSVolumeReconstruction
```
*(The reconstructed output will securely export to `gpu_output.hdf5`)*

### 2. Building the C++ CPU Code
The structured C++ CPU architecture features its own independent CMake structure within the `src/cpu` framework.

```bash
# Navigate to the CPU source folder
cd src/cpu
mkdir -p build && cd build

# Map dependencies and compile
cmake .. 
make -j4

# Execute from the build folder:
./ct_reconstruction
```
*(The reconstructed output will securely export to `cpu_output.hdf5` in the root execution directory)*

### 3. Running the Python Baseline & Evaluation
To run the pure Python model and output its volume array:
```bash
python3 python_time.py
```

To compare all three execution models (CPU, GPU, and Python) and evaluate their Max Error and MSE, ensure all three `.hdf5` models have been executed and saved to disk. Then run:
```bash
python3 compare_outputs.py
```

### 4. Viewing The Comparison Array Images 
To render graphical cross-section arrays between the structures natively indicating heat-map differences:
```bash
python3 plot_slices.py
```
This utility auto-generates normalized `comparison_y_slice.png` and `comparison_z_slice.png` visuals for debugging.
