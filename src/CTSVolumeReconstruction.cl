#ifndef __OPENCL_VERSION__
#include "../lib/OpenCL/OpenCLKernel.hpp"  // Hack to make syntax highlighting work
#endif

// Helper Functions
// TODO add out of bounds handling?
inline int proj_index(int proj, int x, int y, int width, int height ) {
    return (proj * width * height) + height * x + y;
}

inline int image_index(int x, int y, int height){
  return (height * x + y);
}


// 3D over projections (proj,x,y)
__kernel void Kernel_A_Array(__global float* d_A_Buffer,const float SDD, const float pixelSize) {
  int x_id = get_global_id(0); // Detector X-index
  int y_id = get_global_id(1); // Detector Y-index

  int width = get_global_size(0);
  int height = get_global_size(1);

  float u = -(x_id - (width - 1) * 0.5f) * pixelSize; // detector position width
  float v = -(y_id - (height - 1) * 0.5f) * pixelSize; // detector position height

  float A = sqrt(SDD * SDD + u * u + v * v);

  int index = image_index(x_id, y_id, height);
  d_A_Buffer[index] = A;

}

__kernel void Kernel_weight1(__global float* d_ProjectionData, __global const float* d_A_Matrix, float SOD) {
  int p_id = get_global_id(0); // Projection index
  int x_id = get_global_id(1); // Detector X-index
  int y_id = get_global_id(2); // Detector Y-index

  int width = get_global_size(1);
  int height = get_global_size(2);

  float A = d_A_Matrix[image_index(x_id,y_id,height) ];
  float cone_weight = SOD / A;

  int index = proj_index(p_id,x_id,y_id,width,height);  // flattened index
  d_ProjectionData[index] *= cone_weight;

}

__kernel void Kernel_derivative(__global float* d_ProjectionData, __global float* d_DerivativeProjectionData, float pixelSize) {
  int p_id = get_global_id(0); // Projection index
  int x_id = get_global_id(1); // Detector X-index
  int y_id = get_global_id(2); // Detector Y-index

  int width = get_global_size(1);
  int height = get_global_size(2);

  // float dx = 1.0f;
  float derivative;
  if (x_id == 0){
    
    derivative = d_ProjectionData[ proj_index(p_id,1,y_id,width,height) ] - d_ProjectionData[ proj_index(p_id,0,y_id,width,height) ];
  }
  else if (x_id == width-1 ){
    derivative = d_ProjectionData[ proj_index(p_id,x_id,y_id,width,height) ] - d_ProjectionData[ proj_index(p_id,x_id-1,y_id,width,height) ];
  }
  else{
    derivative = (d_ProjectionData[proj_index(p_id,x_id+1,y_id,width,height) ] - d_ProjectionData[ proj_index(p_id,x_id-1,y_id,width,height) ]) / 2.0f;
    
  }
  derivative /= pixelSize;
  int index = proj_index(p_id,x_id,y_id,width,height);
  d_DerivativeProjectionData[ index ] = derivative;

}

__kernel void Kernel_weight2(__global float* d_DerivativeProjectionData, __global const float* d_A_Matrix) {
  int p_id = get_global_id(0); // Projection index
  int x_id = get_global_id(1); // Detector X-index
  int y_id = get_global_id(2); // Detector Y-index

  int width = get_global_size(1);
  int height = get_global_size(2);

  int index_A = image_index(x_id,y_id,height);
  float A = d_A_Matrix[index_A];

  int index = proj_index(p_id,x_id,y_id,width,height);  // flattened index
  d_DerivativeProjectionData[index] *= A * A;

}


// Bilinear interpolation helper
inline float bilinearInterpolate(__global const float* grid, int width, int height, 
                                 float u, float v, 
                                 float u_first, float u_last, 
                                 float v_first, float v_last, int p_id) {
    float u_min = min(u_first, u_last);
    float u_max = max(u_first, u_last);
    float v_min = min(v_first, v_last);
    float v_max = max(v_first, v_last);
    
    if (u < u_min || u > u_max || v < v_min || v > v_max) return 0.0f;
    
    float u_norm = (u - u_first) / (u_last - u_first) * (width - 1);
    float v_norm = (v - v_first) / (v_last - v_first) * (height - 1);
    
    int u0 = max(0, min((int)floor(u_norm), width - 2));
    int v0 = max(0, min((int)floor(v_norm), height - 2));
    
    float du = u_norm - u0;
    float dv = v_norm - v0;
    
    int base_idx = p_id * width * height;
    float f00 = grid[base_idx + u0 * height + v0];
    float f10 = grid[base_idx + (u0 + 1) * height + v0];
    float f01 = grid[base_idx + u0 * height + (v0 + 1)];
    float f11 = grid[base_idx + (u0 + 1) * height + (v0 + 1)];
    
    return (1.0f - du)*(1.0f - dv)*f00 + du*(1.0f - dv)*f10 + (1.0f - du)*dv*f01 + du*dv*f11;
}

// 3D over volume (x, y, z)
__kernel void Kernel_backprojection(
    __global const float* d_ProjectionData, 
    __global float* d_volumeData,
    int p_id, float theta,
    float SDD, float SOD, float voxelSize, float pixelSize,
    int width, int height
) {
    int i = get_global_id(0);
    int j = get_global_id(1);
    int k = get_global_id(2);

    int vol_xz = get_global_size(0); // Assuming dim0 == dim1 == vol_xz
    int vol_y = get_global_size(2);

    float radius_xz = vol_xz / 2.0f - 0.5f;
    float radius_y = vol_y / 2.0f - 0.5f;

    // Matches Python indexing='ij': i=xpr, j=ypr, k=zpr
    float xpr = (i - radius_xz) * voxelSize;
    float ypr = (j - radius_xz) * voxelSize;
    float zpr = (k - radius_y) * voxelSize;

    float cos_t = cos(theta);
    float sin_t = sin(theta);

    float t = ypr * cos_t - xpr * sin_t;
    float U = SOD + ypr * sin_t + cos_t * xpr;

    float ai = SDD * t / U;
    float bi = zpr * SDD / U;

    float weight_3 = U * U + t * t + zpr * zpr;
    float weight_sin = sign(sin(theta + atan2(ai, SDD)));

    // Coordinates grid bounds mapped from pixel position
    // First pixel: i=0 -> u = -(0 - (width-1)/2)*pixelSize = (width-1)/2 * pixelSize
    // Last pixel: i=width-1 -> u = -(width-1 - (width-1)/2)*pixelSize = -(width-1)/2 * pixelSize
    float u_first = (width - 1) * 0.5f * pixelSize;
    float u_last = -(width - 1) * 0.5f * pixelSize;
    float v_first = (height - 1) * 0.5f * pixelSize;
    float v_last = -(height - 1) * 0.5f * pixelSize;

    float sample = bilinearInterpolate(d_ProjectionData, width, height, ai, bi, u_first, u_last, v_first, v_last, p_id);

    // Compute contribution
    float val = sample * weight_sin / weight_3;

    // Accumulate to global volume
    int idx = i * vol_xz * vol_y + j * vol_y + k;
    
    // Not using atomic_add because each thread handles a unique (i, j, k)
    d_volumeData[idx] += val;
}
// DHT Convolution 1D in the x-dimension
// We apply spatial convolutional weights `d_weights` mapping to `vol_xz`.
// And simultaneously scale the entire volume by division term `(-2 * PI * num_projs)`
// global space 2D over (y, z) which are the remaining two dimensions;
// For each (y, z), it processes the whole x-line (size vol_xz) locally
__kernel void Kernel_dht_scale(
    __global float* d_volumeData,
    __global const float* d_weights,
    int vol_xz, int vol_y, int n_padded, float final_scale
) {
    int j = get_global_id(0); // y dimension
    int k = get_global_id(1); // z dimension

    if (j >= vol_xz || k >= vol_y) return;

    int n = vol_xz;

    // Load line into private array if it's small, but we will just iterate to save registers.
    // Instead of local mem arrays, we can just do the direct accumulation algorithm
    // padding logic:
    // Left edge (x < 0) padded with x=0
    // Right edge (x >= n) padded with x=n-1
    // The padded size is 3*n.

    float left_edge = d_volumeData[0 * vol_xz * vol_y + j * vol_y + k];
    float right_edge = d_volumeData[(n - 1) * vol_xz * vol_y + j * vol_y + k];

    // We MUST cache the original line to prevent overwriting values we need to read
    // Maximum vol_xz is expected to be 512, which fits in private memory but might cause register pressure.
    // However, OpenCL usually spills to local/global. Let's do it directly.
    float local_line[512]; 
    for(int dst_x=0; dst_x<n; dst_x++) {
        local_line[dst_x] = d_volumeData[dst_x * vol_xz * vol_y + j * vol_y + k];
    }

    for (int dst_x = 0; dst_x < n; dst_x++) {
        float sum = 0.0f;
        int m = n + dst_x; // The index in the padded 3*n array
        
        // Convolve over all n_padded elements
        for (int idx = 0; idx < n_padded; idx++) {
            float val;
            if (idx < n) val = left_edge;
            else if (idx < 2 * n) val = local_line[idx - n];
            else val = right_edge;

            // Difference modulo n_padded
            int diff = m - idx;
            if (diff < 0) diff += n_padded;
            diff = diff % n_padded;

            sum += val * d_weights[diff];
        }

        d_volumeData[dst_x * vol_xz * vol_y + j * vol_y + k] = sum * final_scale;
    }
}
