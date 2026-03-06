#include <H5Cpp.h>
#include <vector>
#include <cmath>
#include <omp.h>
#include <algorithm>
#include <fftw3.h>
#include <complex>

using namespace H5;
#include <chrono>
#include <iostream>

constexpr float PI = 3.14159265358979323846f;

struct CBParameters {
    float voxel_size, SDD, SOD, pixel_size;
    int volume_num_xz, volume_num_y, num_projs, detector_width, detector_height;
};

class HDF5Manager {
public:
    static CBParameters loadParameters(const std::string& filename) {
        H5File file(filename, H5F_ACC_RDONLY);
        CBParameters params;

        double val;
        DataSet(file.openDataSet("SDD")).read(&params.SDD, PredType::NATIVE_FLOAT);
        DataSet(file.openDataSet("SOD")).read(&params.SOD, PredType::NATIVE_FLOAT);
        DataSet(file.openDataSet("voxelSize")).read(&params.voxel_size, PredType::NATIVE_FLOAT);
        DataSet(file.openDataSet("pixelSize")).read(&params.pixel_size, PredType::NATIVE_FLOAT);
        
        DataSet(file.openDataSet("Volumen_num_xz")).read(&val, PredType::NATIVE_DOUBLE);
        params.volume_num_xz = static_cast<int>(val);
        DataSet(file.openDataSet("Volumen_num_y")).read(&val, PredType::NATIVE_DOUBLE);
        params.volume_num_y = static_cast<int>(val);
        DataSet(file.openDataSet("num_projs")).read(&val, PredType::NATIVE_DOUBLE);
        params.num_projs = static_cast<int>(val);
        DataSet(file.openDataSet("detector_width")).read(&val, PredType::NATIVE_DOUBLE);
        params.detector_width = static_cast<int>(val);
        DataSet(file.openDataSet("detector_height")).read(&val, PredType::NATIVE_DOUBLE);
        params.detector_height = static_cast<int>(val);

        file.close();
        return params;
    }

    static std::vector<float> loadProjections(const std::string& filename, const CBParameters& params) {
        H5File file(filename, H5F_ACC_RDONLY);
        DataSet proj_dataset = file.openDataSet("Projection");
        size_t total_size = (size_t)params.num_projs * params.detector_width * params.detector_height;
        std::vector<float> projections(total_size);
        proj_dataset.read(projections.data(), PredType::NATIVE_FLOAT);
        proj_dataset.close();
        file.close();
        return projections;
    }

    static void saveVolume(const std::string& filename, const std::vector<float>& volume, const CBParameters& params) {
        H5File file(filename, H5F_ACC_TRUNC);
        hsize_t dims[3] = {static_cast<hsize_t>(params.volume_num_xz), 
                           static_cast<hsize_t>(params.volume_num_xz), 
                           static_cast<hsize_t>(params.volume_num_y)};
        DataSpace dataspace(3, dims);
        DataSet dataset = file.createDataSet("ReconstructedVolume", PredType::NATIVE_FLOAT, dataspace);
        dataset.write(volume.data(), PredType::NATIVE_FLOAT);
        dataset.close();
        dataspace.close();
        file.close();
    }
};

class Preprocessing {
public:
    static std::vector<float> getPixelPosition(int width) {
        std::vector<float> positions(width);
        float center = (width - 1) / 2.0f;
        for (int i = 0; i < width; i++) positions[i] = i - center;
        return positions;
    }

    static std::vector<float> gradient(const std::vector<float>& x, float dx = 1.0f) {
        std::vector<float> grad(x.size());
        if (x.size() < 2) return grad;
        grad[0] = (x[1] - x[0]) / dx;
        for (size_t i = 1; i < x.size() - 1; i++) grad[i] = (x[i + 1] - x[i - 1]) / (2.0f * dx);
        grad[x.size() - 1] = (x[x.size() - 1] - x[x.size() - 2]) / dx;
        return grad;
    }

    static void applyWeight1AndDerivAndWeight2(std::vector<float>& projections, const CBParameters& params) {
        auto u_pos = getPixelPosition(params.detector_width);
        auto v_pos = getPixelPosition(params.detector_height);
        for (auto& u : u_pos) u *= -params.pixel_size;
        for (auto& v : v_pos) v *= -params.pixel_size;

        // Precompute weights to match Python logic
        std::vector<float> w1(params.detector_width * params.detector_height);
        std::vector<float> w2(params.detector_width * params.detector_height);
        for (int u_idx = 0; u_idx < params.detector_width; u_idx++) {
            for (int v_idx = 0; v_idx < params.detector_height; v_idx++) {
                float A = std::sqrt(params.SDD * params.SDD + u_pos[u_idx] * u_pos[u_idx] + v_pos[v_idx] * v_pos[v_idx]);
                w1[u_idx * params.detector_height + v_idx] = params.SOD / A;
                w2[u_idx * params.detector_height + v_idx] = A * A;
            }
        }

        #pragma omp parallel for
        for (int p = 0; p < params.num_projs; p++) {
            // Apply Weight 1
            for (int i = 0; i < params.detector_width * params.detector_height; i++) {
                projections[p * params.detector_width * params.detector_height + i] *= w1[i];
            }

            // Compute Derivative (along u/detector_width) for each v row
            for (int v = 0; v < params.detector_height; v++) {
                std::vector<float> line(params.detector_width);
                for (int u = 0; u < params.detector_width; u++) {
                    line[u] = projections[p * params.detector_width * params.detector_height + u * params.detector_height + v];
                }
                auto grad = gradient(line, 1.0f);
                for (int u = 0; u < params.detector_width; u++) {
                    projections[p * params.detector_width * params.detector_height + u * params.detector_height + v] = grad[u] / params.pixel_size;
                }
            }

            // Apply Weight 2
            for (int i = 0; i < params.detector_width * params.detector_height; i++) {
                projections[p * params.detector_width * params.detector_height + i] *= w2[i];
            }
        }
    }
};

class Interpolator {
public:
    // Bilinear interpolation that handles descending coordinate arrays (like Python's RegularGridInterpolator)
    // u_first/u_last are the actual first and last values in the u coordinate array (can be descending)
    static float bilinearInterpolate(const float* grid, int width, int height, 
                                      float u, float v, 
                                      float u_first, float u_last, 
                                      float v_first, float v_last) {
        // Check bounds (works for both ascending and descending)
        float u_min = std::min(u_first, u_last);
        float u_max = std::max(u_first, u_last);
        float v_min = std::min(v_first, v_last);
        float v_max = std::max(v_first, v_last);
        
        if (u < u_min || u > u_max || v < v_min || v > v_max) return 0.0f;
        
        // Map query coordinate to array index (handles descending arrays)
        // For descending: u_first=1.5, u_last=-1.5
        //   u=1.5 -> index 0
        //   u=-1.5 -> index (width-1)
        float u_norm = (u - u_first) / (u_last - u_first) * (width - 1);
        float v_norm = (v - v_first) / (v_last - v_first) * (height - 1);
        
        int u0 = std::max(0, std::min((int)std::floor(u_norm), width - 2));
        int v0 = std::max(0, std::min((int)std::floor(v_norm), height - 2));
        
        float du = u_norm - u0;
        float dv = v_norm - v0;
        
        float f00 = grid[u0 * height + v0];
        float f10 = grid[(u0 + 1) * height + v0];
        float f01 = grid[u0 * height + (v0 + 1)];
        float f11 = grid[(u0 + 1) * height + (v0 + 1)];
        
        return (1-du)*(1-dv)*f00 + du*(1-dv)*f10 + (1-du)*dv*f01 + du*dv*f11;
    }
};

class Backprojector {
public:
    static std::vector<float> reconstruct(const std::vector<float>& projections, const CBParameters& params) {
        int vol_xz = params.volume_num_xz;
        int vol_y = params.volume_num_y;
        int width = params.detector_width;
        int height = params.detector_height;
        
        std::vector<float> volume(vol_xz * vol_xz * vol_y, 0.0f);
        
        auto u_pos = Preprocessing::getPixelPosition(width);
        auto v_pos = Preprocessing::getPixelPosition(height);
        // Store first and last values of the coordinate arrays (may be descending)
        float u_first = u_pos[0] * (-params.pixel_size);
        float u_last = u_pos[width - 1] * (-params.pixel_size);
        float v_first = v_pos[0] * (-params.pixel_size);
        float v_last = v_pos[height - 1] * (-params.pixel_size);
        
        float radius_xz = vol_xz / 2.0f - 0.5f;
        float radius_y = vol_y / 2.0f - 0.5f;
        float angle_shift = -3.0f * PI / 2.0f;

        for (int p_idx = 0; p_idx < params.num_projs; p_idx++) {
            float theta = angle_shift + (2.0f * PI * p_idx) / params.num_projs;
            float cos_t = std::cos(theta);
            float sin_t = std::sin(theta);
            const float* proj_data = projections.data() + p_idx * width * height;

            #pragma omp parallel for collapse(2)
            for (int i = 0; i < vol_xz; i++) {
                for (int j = 0; j < vol_xz; j++) {
                    // Python: xpr,ypr,zpr = np.meshgrid((np.arange(N)-radius)*voxelSize, (np.arange(N)-radius)*voxelSize, ..., indexing='ij')
                    // With indexing='ij': i iterates over first arg (xpr), j iterates over second arg (ypr)
                    float xpr = (i - radius_xz) * params.voxel_size;
                    float ypr = (j - radius_xz) * params.voxel_size;  // No negative sign - matches Python
                    
                    float t = ypr * cos_t - xpr * sin_t;
                    float U = params.SOD + ypr * sin_t + cos_t * xpr;

                    for (int k = 0; k < vol_y; k++) {
                        float zpr = (k - radius_y) * params.voxel_size; // No negative sign - matches Python

                        float ai = params.SDD * t / U;
                        float bi = zpr * params.SDD / U;
                        
                        float weight_3 = U * U + t * t + zpr * zpr;
                        float weight_sin = (std::sin(theta + std::atan2(ai, params.SDD)) >= 0.0f) ? 1.0f : -1.0f;
                        
                        float sample = Interpolator::bilinearInterpolate(proj_data, width, height, ai, bi, u_first, u_last, v_first, v_last);
                        
                        // Indexing: (i, j, k) -> (x, y, z)
                        volume[i * vol_xz * vol_y + j * vol_y + k] += sample * weight_sin / weight_3;
                    }
                }
            }
        }
        return volume;
    }
};

class HilbertTransform {
public:
    // Apply discrete Hilbert transform along the x-axis (first dimension) of a 3D volume
    // Matches Python's hilbert_pad_simple with hilbert_fft_marple
    static void applyAlongX(std::vector<float>& volume, int vol_xz, int vol_y) {
        int n = vol_xz;
        // Padding: m_multi_size=1 means pad to 2*n (stat_length=1 means use edge values)
        int n_padded = 3 * n;  // original + padding on each side
        
        // Initialize FFTW threads
        fftwf_init_threads();
        
        // Create shared plan
        fftwf_complex* plan_buf = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * n_padded);
        fftwf_plan plan_fwd = fftwf_plan_dft_1d(n_padded, plan_buf, plan_buf, FFTW_FORWARD, FFTW_ESTIMATE);
        fftwf_plan plan_inv = fftwf_plan_dft_1d(n_padded, plan_buf, plan_buf, FFTW_BACKWARD, FFTW_ESTIMATE);
        fftwf_free(plan_buf);
        
        // Precompute the Marple filter h
        std::vector<float> h(n_padded, 0.0f);
        h[0] = 1.0f;
        for (int i = 1; i < n_padded / 2; i++) {
            h[i] = 2.0f;
        }
        if (n_padded % 2 == 0) {
            h[n_padded / 2] = 1.0f;
        }
        // h[n_padded/2+1 ... n_padded-1] = 0 (already zeroed)
        
        #pragma omp parallel
        {
            fftwf_complex* fft_buf = (fftwf_complex*)fftwf_malloc(sizeof(fftwf_complex) * n_padded);
            
            #pragma omp for collapse(2)
            for (int j = 0; j < vol_xz; j++) {
                for (int k = 0; k < vol_y; k++) {
                    // Extract the 1D line along x for fixed (j, k)
                    // Get edge values for padding (stat_length=1)
                    float left_edge = volume[0 * vol_xz * vol_y + j * vol_y + k];
                    float right_edge = volume[(n-1) * vol_xz * vol_y + j * vol_y + k];
                    
                    // Pad with edge values: [left_edge * n times] + [signal] + [right_edge * n times]
                    for (int i = 0; i < n; i++) {
                        fft_buf[i][0] = left_edge;
                        fft_buf[i][1] = 0.0f;
                    }
                    for (int i = 0; i < n; i++) {
                        fft_buf[n + i][0] = volume[i * vol_xz * vol_y + j * vol_y + k];
                        fft_buf[n + i][1] = 0.0f;
                    }
                    for (int i = 0; i < n; i++) {
                        fft_buf[2*n + i][0] = right_edge;
                        fft_buf[2*n + i][1] = 0.0f;
                    }
                    
                    // Forward FFT (in-place)
                    fftwf_execute_dft(plan_fwd, fft_buf, fft_buf);
                    
                    // Apply Marple filter: multiply by h
                    for (int i = 0; i < n_padded; i++) {
                        fft_buf[i][0] *= h[i];
                        fft_buf[i][1] *= h[i];
                    }
                    
                    // Inverse FFT (in-place)
                    fftwf_execute_dft(plan_inv, fft_buf, fft_buf);
                    
                    // Take imaginary part and normalize, then depad (extract middle n values)
                    for (int i = 0; i < n; i++) {
                        volume[i * vol_xz * vol_y + j * vol_y + k] = fft_buf[n + i][1] / n_padded;
                    }
                }
            }
            
            fftwf_free(fft_buf);
        }
        
        fftwf_destroy_plan(plan_fwd);
        fftwf_destroy_plan(plan_inv);
        fftwf_cleanup_threads();
    }
};

int main() {
    std::string path = "/lgrp/edu-2025-2-gpulab/Data/proj_shepplogan128.hdf5";
    CBParameters params = HDF5Manager::loadParameters(path);
    auto projections = HDF5Manager::loadProjections(path, params);
    
    auto start_time_total = std::chrono::high_resolution_clock::now();

    auto start_pre = std::chrono::high_resolution_clock::now();
    Preprocessing::applyWeight1AndDerivAndWeight2(projections, params);
    auto end_pre = std::chrono::high_resolution_clock::now();
    
    auto start_bp = std::chrono::high_resolution_clock::now();
    auto volume = Backprojector::reconstruct(projections, params);
    auto end_bp = std::chrono::high_resolution_clock::now();
    
    auto start_post = std::chrono::high_resolution_clock::now();
    // Python scaling: first multiply by -pi/N
    float scale1 = -PI / params.num_projs;
    #pragma omp parallel for
    for (size_t i = 0; i < volume.size(); i++) {
        volume[i] *= scale1;
    }
    
    // Apply Hilbert transform along x-axis (matches Python's dht_pad step)
    HilbertTransform::applyAlongX(volume, params.volume_num_xz, params.volume_num_y);
    
    // Python scaling: then divide by (-2*pi)
    float scale2 = 1.0f / (-2.0f * PI);
    #pragma omp parallel for
    for (size_t i = 0; i < volume.size(); i++) {
        volume[i] *= scale2;
    }
    auto end_post = std::chrono::high_resolution_clock::now();
    
    auto end_time_total = std::chrono::high_resolution_clock::now();
    
    std::chrono::duration<double, std::milli> dur_pre = end_pre - start_pre;
    std::chrono::duration<double, std::milli> dur_bp = end_bp - start_bp;
    std::chrono::duration<double, std::milli> dur_post = end_post - start_post;
    std::chrono::duration<double, std::milli> dur_total = end_time_total - start_time_total;
    
    std::cout << "CPU Time Preprocessing: " << dur_pre.count() << " ms\n";
    std::cout << "CPU Time Backprojection: " << dur_bp.count() << " ms\n";
    std::cout << "CPU Time Post-processing (DHT+Scale): " << dur_post.count() << " ms\n";
    std::cout << "Total CPU Execution Time: " << dur_total.count() << " ms" << std::endl;

    HDF5Manager::saveVolume("cpu_output.hdf5", volume, params);
    return 0;
}