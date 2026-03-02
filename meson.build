project(
    'CTSVolumeReconstruction',
    ['cpp', 'c'],
    default_options: [
        'buildtype=debugoptimized',
        'optimization=3',
        'cpp_std=c++14',
        'warning_level=3',
    ],
)

subdir('lib')

cc = meson.get_compiler('cpp')

# Include directories
inc_dirs = include_directories('src')  # your source folder
hdf5_inc = include_directories('/usr/include/hdf5/openmpi')

# HDF5 libraries
hdf5_inc = include_directories('/usr/lib/x86_64-linux-gnu/hdf5/serial/include')
hdf5_cpp_lib = cc.find_library('hdf5_cpp', dirs: ['/usr/lib/x86_64-linux-gnu/hdf5/serial'])
hdf5_c_lib   = cc.find_library('hdf5', dirs: ['/usr/lib/x86_64-linux-gnu/hdf5/serial'])
hdf5_hl_cpp  = cc.find_library('hdf5_hl_cpp', dirs: ['/usr/lib/x86_64-linux-gnu/hdf5/serial'])
hdf5_hl      = cc.find_library('hdf5_hl', dirs: ['/usr/lib/x86_64-linux-gnu/hdf5/serial'])

# Main executable
executable('CTSVolumeReconstruction',
    [
        'src/CTSVolumeReconstruction.cpp',
        'src/io/HDF5IO.cpp',
        xxd.process('src/CTSVolumeReconstruction.cl'),
    ],
    include_directories: [inc_dirs, hdf5_inc],
    dependencies: [
        hdf5_cpp_lib,
        hdf5_c_lib,
        hdf5_hl_cpp,
        hdf5_hl,
        meson.get_compiler('c').find_library('glut'),
        meson.get_compiler('c').find_library('GLEW'),
        meson.get_compiler('c').find_library('GL'),
        core_dep,
        opencl_dep,
        ct_dep,
    ],
)

configure_file(
    input: 'proj_shepplogan128.hdf5',
    output: 'proj_shepplogan128.hdf5',
    copy: true,
)
