import importlib.util
import sys
import h5py
import numpy as np

spec = importlib.util.spec_from_file_location("Topic4", "Topic4_CTreconstruction_3 2.py")
topic4 = importlib.util.module_from_spec(spec)
sys.modules["Topic4"] = topic4
spec.loader.exec_module(topic4)

path_data='/lgrp/edu-2025-2-gpulab/Data/proj_shepplogan128.hdf5'

with h5py.File(path_data,'r') as f:
    voxelSize=f['voxelSize'][()] 
    Volumen_num_xz=int(f['Volumen_num_xz'][()] )
    Volumen_num_y=int(f['Volumen_num_y'][()] )
    SDD = f['SDD'][()] 
    SOD =f['SOD'][()]  
    pixelSize =f['pixelSize'][()] 
    num_projs=int(f['num_projs'][()] )
    detector_width=int(f['detector_width'][()] )
    detector_height=int(f['detector_height'][()] )

    cb_para={
        'num_projs' :num_projs,
        'pixelSize' :pixelSize ,
        'voxelSize' : voxelSize,  
        'Volumen_num_xz':Volumen_num_xz, 
        'Volumen_num_y':Volumen_num_y, 
        'SDD':  SDD,   
        'SOD' :SOD,   
        'detector_width':detector_width,
        'detector_height':detector_height,
    }
    projection=f['Projection'][:,:,:]
    print("Running Python Recon...")
    python_vol = topic4.recon_3(projection,cb_para)

with h5py.File('python_output.hdf5', 'w') as out_f:
    out_f.create_dataset('ReconstructedVolume', data=python_vol)
    
print("Saved python_output.hdf5")
