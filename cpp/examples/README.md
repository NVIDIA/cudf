# Libcudf Examples

This folder contains examples to demonstrate libcudf use cases. Running `build.sh` builds the examples that require only libcudf.

Current examples:

- Basic: demonstrates a basic use case with libcudf and building a custom application with libcudf
- Strings: demonstrates using libcudf for accessing and creating strings columns and for building custom kernels for strings
- Nested Types: demonstrates using libcudf for some operations on nested types
- Pack/Unpack: demonstrates packing and unpacking cuDF tables to and from device and host memory
- [Vortex](vortex/README.md): convert Parquet to Vortex and read it on the GPU. Run `./cpp/examples/vortex/run.sh` from the cuDF root.
