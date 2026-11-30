using CUDA
using Test

include("../src/gpu/vector_add_gpu.jl")

CUDA.allowscalar(false)

N = 1000

# CPU reference data
a_cpu = fill(2.0, N)
b_cpu = fill(3.0, N)
c_cpu = a_cpu + b_cpu

# Transfer input data to GPU
a_gpu = CuArray(a_cpu)
b_gpu = CuArray(b_cpu)
c_gpu = similar(a_gpu)

# Kernel launch configuration
threads = 256
blocks = cld(N, threads)

# Launch custom CUDA kernel
CUDA.@sync begin
    @cuda threads=threads blocks=blocks vector_add_kernel!(
        c_gpu, a_gpu, b_gpu
    )
end

# Transfer result back to CPU
result = Array(c_gpu)

# Validate
@testset "Custom CUDA Vector Addition" begin
    @test result == c_cpu
end

println("GPU: ", CUDA.name(CUDA.device()))
println("Vector size: ", N)
println("Threads per block: ", threads)
println("Number of blocks: ", blocks)
println("Total GPU threads: ", threads * blocks)
println("Maximum error: ", maximum(abs.(result - c_cpu)))