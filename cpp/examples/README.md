# Libcudf Examples

This folder contains examples to demonstrate libcudf use cases. Running `build.sh` builds all
examples except [Vortex](vortex/README.md), which has its own build script.

Current examples:

- Basic: demonstrates a basic use case with libcudf and building a custom application with libcudf
- Strings: demonstrates using libcudf for accessing and creating strings columns and for building custom kernels for strings
- Nested Types: demonstrates using libcudf for some operations on nested types
- Pack/Unpack: demonstrates packing and unpacking cuDF tables to and from device and host memory
- Vortex: demonstrates scanning selected columns from Vortex files on the GPU with libcudf
