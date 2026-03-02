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


// __attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) __kernel void
// Kernel1(/*...*/) {
//   //TODO
// }

// __attribute__((reqd_work_group_size(WG_SIZE, 1, 1))) __kernel void
// Kernel2(/*...*/) {
//   //TODO
// }
