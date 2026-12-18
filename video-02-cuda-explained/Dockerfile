# Build stage: compiler and headers
FROM nvidia/cuda:12.4.1-devel-ubuntu22.04 AS build
WORKDIR /src
COPY vector-add.cu .
RUN nvcc -O2 \
    -gencode arch=compute_75,code=sm_75 \
    -gencode arch=compute_80,code=sm_80 \
    -gencode arch=compute_86,code=sm_86 \
    -gencode arch=compute_90,code=sm_90 \
    -gencode arch=compute_75,code=compute_75 \
    -o /vector-add vector-add.cu

# Runtime stage: no compiler required
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04
COPY --from=build /vector-add /usr/local/bin/vector-add
CMD ["/usr/local/bin/vector-add"]
