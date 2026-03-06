// includes
#include <stdio.h>

#include <GL/glew.h>
// Note: GL/glew.h must be included before other OpenGL files
#include <GL/freeglut.h>
#include <GL/glx.h>

#include <CT/DataFiles.hpp>
#include <Core/Assert.hpp>
#include <Core/Image.hpp>
#include <Core/Time.hpp>
#include <OpenCL/Device.hpp>
#include <OpenCL/Event.hpp>
#include <OpenCL/Program.hpp>
#include <OpenCL/cl-patched.hpp>

#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>

#include <boost/lexical_cast.hpp>

#include <H5Cpp.h>
#include <vector>
#include <omp.h>

#include "io/HDF5IO.hpp"

/* --- OpenCL Variables --- */
cl::Context context;
cl::CommandQueue queue;
// cl::Image3D image;


// TODO remove: For debugging:
void print_vector(const std::vector<float>& vec)
{
    for (float v : vec) {
        std::cout << v << ", ";
    }
    std::cout << "\n\n";
}

#include <chrono>

int main() {
    auto start_time_total = std::chrono::high_resolution_clock::now();

    /* --- Load Data --- */
    CTProjectionData data = loadProjectionData("/lgrp/edu-2025-2-gpulab/Data/proj_shepplogan128.hdf5");

    std::size_t num_projs = data.num_projs;
    std::size_t detector_width = data.detector_width;
    std::size_t detector_height = data.detector_height;
    
    float SDD = data.SDD;
    float SOD = data.SOD;
    float pixelSize = data.pixelSize;
    float voxelSize = data.voxelSize;
    
    int Volumen_num_xz = data.Volumen_num_xz;
    int Volumen_num_y = data.Volumen_num_y;
    
    std::vector<float> angles = data.angles;
    std::vector<float> projection = data.projection;

    
    /* --- OpenCL --- */
    // --- Calculate some values
    // Input
    std::size_t countProjectionData = num_projs * detector_width * detector_height; // or projection.size()
    std::size_t sizeProjectionData = sizeof(float) * countProjectionData; 
    // Output
    std::size_t countABuffer = detector_width * detector_height;
    std::size_t sizeABuffer = countABuffer * sizeof(float);
    std::size_t countVolumeData = Volumen_num_xz * Volumen_num_y * Volumen_num_xz;
    std::size_t sizeVolumeData = countVolumeData * sizeof(float);
    std::vector<float> h_A_ArrayData(countABuffer); // Allocate space for output data from GPU on the host
    std::vector<float> h_volumeData(countVolumeData); // Allocate space for output data from GPU on the host

    // DEBUGGING
    std::vector<float> h_A_Array(countABuffer);
    std::vector<float> h_projection_k1(countProjectionData);
    std::vector<float> h_projection_k2(countProjectionData);
    // Create a context
    context = cl::Context(CL_DEVICE_TYPE_GPU);
    
    // Get a device of the context
    cl::Device device = context.getInfo<CL_CONTEXT_DEVICES>()[0];
    std::vector<cl::Device> devices;
    devices.push_back(device);
    OpenCL::printDeviceInfo(std::cout, device);
    
    // Create a command queue
    queue = cl::CommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE);
    
    // Load the source code
    extern unsigned char CTSVolumeReconstruction_cl[];
    extern unsigned int CTSVolumeReconstruction_cl_len;
    cl::Program program(
        context, std::string((const char*)CTSVolumeReconstruction_cl,
        CTSVolumeReconstruction_cl_len));
        // Compile the source code.
        OpenCL::buildProgram(program, devices);
        

    // --- Allocate Buffer space for input and output data on the device
    cl::Buffer d_A_Buffer(context, CL_MEM_READ_WRITE, sizeABuffer);
    cl::Buffer d_ProjectionData(context, CL_MEM_READ_WRITE, sizeProjectionData);
    cl::Buffer d_DerivativeProjectionData(context, CL_MEM_READ_WRITE, sizeProjectionData);
    cl::Buffer d_volumeData(context,CL_MEM_READ_WRITE,sizeVolumeData);

    // --- Create a kernel object
    //TODO
    cl::Kernel kernel_0(program, "Kernel_A_Array");
    kernel_0.setArg(0,d_A_Buffer);
    kernel_0.setArg(1,SDD);
    kernel_0.setArg(2,pixelSize);
    
    cl::Kernel kernel_1(program, "Kernel_weight1");
    kernel_1.setArg(0,d_ProjectionData);
    kernel_1.setArg(1,d_A_Buffer);
    kernel_1.setArg(2,SOD);
    
    cl::Kernel kernel_2(program, "Kernel_derivative");
    kernel_2.setArg(0,d_ProjectionData);
    kernel_2.setArg(1,d_DerivativeProjectionData);
    kernel_2.setArg(2,pixelSize);

    cl::Kernel kernel_3(program, "Kernel_weight2");
    kernel_3.setArg(0,d_DerivativeProjectionData);
    kernel_3.setArg(1,d_A_Buffer);

    // Copy input data to device
    //TODO
    cl::Event copyProjToDev;
    queue.enqueueWriteBuffer(d_ProjectionData, true, 0, sizeProjectionData, projection.data(), NULL, &copyProjToDev); // Copy Projection Data to Device
    
    cl::Kernel kernel_backprojection(program, "Kernel_backprojection");
    kernel_backprojection.setArg(0, d_DerivativeProjectionData);
    kernel_backprojection.setArg(1, d_volumeData);
    kernel_backprojection.setArg(4, SDD);
    kernel_backprojection.setArg(5, SOD);
    kernel_backprojection.setArg(6, voxelSize);
    kernel_backprojection.setArg(7, pixelSize);
    kernel_backprojection.setArg(8, static_cast<int>(detector_width));
    kernel_backprojection.setArg(9, static_cast<int>(detector_height));

    // --- Execute Kernels
    // kernel 0
    cl::Event execution_k0;
    cl::NDRange global_dim_k0 = cl::NDRange(detector_width, detector_height);
    queue.enqueueNDRangeKernel(
      kernel_0,
      cl::NullRange,
      global_dim_k0,
      cl::NullRange, // allow driver to choose wg size
      NULL,
      &execution_k0
    );
    // Kernel 1:
    cl::Event execution_k1;
    cl::NDRange global_dim_k1 = cl::NDRange(num_projs, detector_width, detector_height);
    queue.enqueueNDRangeKernel(
      kernel_1,
      cl::NullRange,
      global_dim_k1,
      cl::NullRange,
      NULL,
      &execution_k1
    );
    // Kernel 2:
    cl::Event execution_k2;
    cl::NDRange global_dim_k2 = cl::NDRange(num_projs, detector_width, detector_height);
    queue.enqueueNDRangeKernel(
      kernel_2,
      cl::NullRange,
      global_dim_k2,
      cl::NullRange,
      NULL,
      &execution_k2
    );
    // kernel 3
    cl::Event execution_k3;
    cl::NDRange global_dim_k3 = cl::NDRange(num_projs, detector_width, detector_height);
    queue.enqueueNDRangeKernel(
      kernel_3,
      cl::NullRange,
      global_dim_k3,
      cl::NullRange,
      NULL,
      &execution_k3
    );

    // Initial clear of volume memory to 0
    float zero = 0.0f;
    queue.enqueueFillBuffer(d_volumeData, zero, 0, sizeVolumeData);

    // Backprojection Loop
    // Create an event vector to wait for the projection loop
    std::vector<cl::Event> backproj_events(num_projs);
    float angle_shift = -3.0f * M_PI / 2.0f;
    
    cl::NDRange global_dim_bp = cl::NDRange(Volumen_num_xz, Volumen_num_xz, Volumen_num_y);
    std::size_t bp_wgSizeX = 8, bp_wgSizeY = 8, bp_wgSizeZ = 8;
    // ensure volume size is divisible by local sizes, otherwise pass NullRange for local size
    cl::NDRange local_dim_bp = cl::NullRange; 

    Core::TimeSpan bp_total_time(0);
    // Loop over projections
    for (int p_id = 0; p_id < num_projs; p_id++) {
        float theta = angle_shift + (2.0f * M_PI * p_id) / num_projs;
        
        kernel_backprojection.setArg(2, p_id);
        kernel_backprojection.setArg(3, theta);
        
        queue.enqueueNDRangeKernel(
            kernel_backprojection, cl::NullRange, global_dim_bp, local_dim_bp, NULL, &backproj_events[p_id]
        );
    }
    
    queue.finish(); // wait for kernels to complete
    for(int p_id = 0; p_id < num_projs; p_id++) {
        bp_total_time = bp_total_time + OpenCL::getElapsedTime(backproj_events[p_id]);
    }

    // --- DHT Pad and Final Scaling
    // Python scales by: (-pi/num_projs) then (-1/(2*pi))
    // Overall scale: 1.0 / (2.0 * num_projs)
    float final_scale = 1.0f / (2.0f * num_projs);

    int n = Volumen_num_xz;
    int n_padded = 3 * n;
    
    // CPU precompute of the Marple filter spatial weights
    std::vector<float> h_weights(n_padded, 0.0f);
    
    // We compute the IDFT of the Marple frequency response H.
    // H[0]=1, H[1..N/2-1]=2, H[N/2]=1 if even, else 0. Rest is 0.
    // The inverse DFT definition: h[m] = (1/N) * sum_{k=0}^{N-1} H[k] * exp(j * 2*pi*k*m / N)
    // We only need the imaginary part of h[m] for the DHT.
    for (int m = 0; m < n_padded; m++) {
        float sum_imag = 0.0f;
        // k = 0 term: H[0]=1. exp(0)=1. Imag part is 0.
        // k from 1 to n_padded/2 - 1
        for (int k = 1; k < n_padded / 2; k++) {
            sum_imag += 2.0f * std::sin(2.0f * M_PI * k * m / n_padded);
        }
        // k = n_padded/2 term (if even)
        if (n_padded % 2 == 0) {
            int k = n_padded / 2;
            sum_imag += 1.0f * std::sin(2.0f * M_PI * k * m / n_padded);
        }
        h_weights[m] = sum_imag / n_padded;
    }
    
    // Device buffers for DHT
    std::size_t sizeWeights = n_padded * sizeof(float);
    cl::Buffer d_weights(context, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, sizeWeights, h_weights.data());
    
    cl::Kernel kernel_dht_scale(program, "Kernel_dht_scale");
    // To avoid CL_MEM_OBJECT_ALLOCATION_FAILURE from allocating another identical volume buffer
    // we just use the original d_volumeData for both reading and writing since the convolution is done locally in lines inline inside the kernel 
    kernel_dht_scale.setArg(0, d_volumeData);
    kernel_dht_scale.setArg(1, d_weights);
    kernel_dht_scale.setArg(2, Volumen_num_xz);
    kernel_dht_scale.setArg(3, Volumen_num_y);
    kernel_dht_scale.setArg(4, n_padded);
    kernel_dht_scale.setArg(5, final_scale);

    cl::Event execution_dht;
    cl::NDRange global_dim_dht = cl::NDRange(Volumen_num_xz, Volumen_num_y);
    queue.enqueueNDRangeKernel(
        kernel_dht_scale,
        cl::NullRange,
        global_dim_dht,
        cl::NullRange,
        NULL,
        &execution_dht
    );

    queue.finish(); // wait for kernels to complete
    Core::TimeSpan dht_time = OpenCL::getElapsedTime(execution_dht);

    // --- Copy Data to Host
    cl::Event copyProjToHost;
    queue.enqueueReadBuffer(d_ProjectionData, true, 0, sizeProjectionData, h_projection_k1.data(), NULL, &copyProjToHost); // Copy Projection Data to Device
    queue.enqueueReadBuffer(d_DerivativeProjectionData, true, 0, sizeProjectionData, h_projection_k2.data(), NULL, &copyProjToHost); // Copy Projection Data to Device
    
    cl::Event copyVolumeToHost;
    queue.enqueueReadBuffer(d_volumeData, true, 0, sizeVolumeData, h_volumeData.data(), NULL, &copyVolumeToHost);
    queue.finish();

    /* --- Time Calculation ---*/
    Core::TimeSpan copyTime_0 = OpenCL::getElapsedTime(copyProjToDev);
    Core::TimeSpan gpuTime_k0 = OpenCL::getElapsedTime(execution_k0);
    Core::TimeSpan gpuTime_k1 = OpenCL::getElapsedTime(execution_k1);
    Core::TimeSpan gpuTime_k2 = OpenCL::getElapsedTime(execution_k2);
    Core::TimeSpan gpuTime_k3 = OpenCL::getElapsedTime(execution_k3);
    std::string strTimeCopy0 = copyTime_0.toString();
    std::string strTime0 = gpuTime_k0.toString();
    std::string strTime1 = gpuTime_k1.toString();
    std::string strTime2 = gpuTime_k2.toString();
    std::string strTime3 = gpuTime_k3.toString();
    std::string strTimeBP = bp_total_time.toString();
    std::string strTimeDHT = dht_time.toString();
    // Remove the trailing 's'
    if (!strTimeCopy0.empty() && strTimeCopy0.back() == 's')
        strTimeCopy0.pop_back();  // removes last character
    if (!strTime0.empty() && strTime0.back() == 's')
        strTime0.pop_back();  // removes last character
    if (!strTime1.empty() && strTime1.back() == 's')
        strTime1.pop_back();  // removes last character
    if (!strTime2.empty() && strTime2.back() == 's')
        strTime2.pop_back();  // removes last character
    if (!strTime3.empty() && strTime3.back() == 's')
        strTime3.pop_back();  // removes last character
    if (!strTimeBP.empty() && strTimeBP.back() == 's')
        strTimeBP.pop_back();  // removes last character
    if (!strTimeDHT.empty() && strTimeDHT.back() == 's')
        strTimeDHT.pop_back();

    // Convert to float
    float copyTimeSec0 = std::stof(strTimeCopy0);
    float timeSec0 = std::stof(strTime0);
    float timeSec1 = std::stof(strTime1);
    float timeSec2 = std::stof(strTime2);
    float timeSec3 = std::stof(strTime3);
    float timeSecBP = std::stof(strTimeBP);
    float timeSecDHT = std::stof(strTimeDHT);
    // Convert to milliseconds
    float copyTimeMs0 = copyTimeSec0 * 1000.0f;
    float timeMs0 = timeSec0 * 1000.0f;
    float timeMs1 = timeSec1 * 1000.0f;
    float timeMs2 = timeSec2 * 1000.0f;
    float timeMs3 = timeSec3 * 1000.0f;
    float timeMsBP = timeSecBP * 1000.0f;
    float timeMsDHT = timeSecDHT * 1000.0f;
    std::cout << "Projection memory copy to Device: " << copyTimeMs0 <<  " ms" << std::endl ;
    std::cout << "GPU Time K0 w/o memory copy: " << timeMs0 <<  " ms" << std::endl ;
    std::cout << "GPU Time K1 w/o memory copy: " << timeMs1 <<  " ms" << std::endl ;
    std::cout << "GPU Time K2 w/o memory copy: " << timeMs2 <<  " ms" << std::endl ;
    std::cout << "GPU Time K3 w/o memory copy: " << timeMs3 <<  " ms" << std::endl ;
    std::cout << "GPU Time Backprojection: " << timeMsBP <<  " ms" << std::endl ;
    std::cout << "GPU Time DHT Pad + Scaling: " << timeMsDHT <<  " ms" << std::endl ;

    auto end_time_total = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double, std::milli> duration_total = end_time_total - start_time_total;
    std::cout << "Total OpenCL Host/Device Execution Time: " << duration_total.count() << " ms" << std::endl;

    // Save final volume to HDF5
    try {
        H5::H5File file("gpu_output.hdf5", H5F_ACC_TRUNC);
        hsize_t dims[3] = {static_cast<hsize_t>(Volumen_num_xz), 
                           static_cast<hsize_t>(Volumen_num_xz), 
                           static_cast<hsize_t>(Volumen_num_y)};
        H5::DataSpace dataspace(3, dims);
        H5::DataSet dataset = file.createDataSet("ReconstructedVolume", H5::PredType::NATIVE_FLOAT, dataspace);
        dataset.write(h_volumeData.data(), H5::PredType::NATIVE_FLOAT);
        dataset.close();
        dataspace.close();
        file.close();
        std::cout << "Saved volume to gpu_output.hdf5 successfully." << std::endl;
    } catch(H5::Exception& error) {
        std::cerr << "Formatting error while saving HDF5: " << error.getCDetailMsg() << std::endl;
    }

    return 0;
}
