
# test_residual_gpu.jl
# M2.4.3: Validate fused CUDA residual calculation

using CUDA
using Test
using Random

include("../src/cpu/residual_inplace.jl")
include("../src/gpu/residual_gpu.jl")

CUDA.allowscalar(false)

Random.seed!(1234)

@testset "CUDA Fused Residual" begin

    for N in (1, 3, 15, 63, 127, 255, 511, 1023)

        @testset "N = $N" begin

            h = 1.0 / (N + 1)

            # Initialize solution and forcing function
            # Include nonzero boundary values
            u_cpu = randn(Float64, N+2, N+2)
            f_cpu = randn(Float64, N, N)

            r_cpu = zeros(Float64, N, N)

            # CPU reference
            compute_residual!(r_cpu, u_cpu, f_cpu, h)

            # Transfer arrays to GPU
            u_gpu = CuArray(u_cpu)
            f_gpu = CuArray(f_cpu)

            # Preallocate GPU residual
            r_gpu = CUDA.fill(NaN, N, N)

            # GPU residual calculation
            CUDA.@sync compute_residual_gpu!(
                r_gpu, u_gpu, f_gpu, h
            )

            result = Array(r_gpu)

            # Numerical equivalence
            @test isapprox(
                result, r_cpu;
                rtol=1e-12, atol=1e-12
            )

            # Verify every output element was written
            @test all(isfinite, result)

            # Verify input arrays were not modified
            @test Array(u_gpu) == u_cpu
            @test Array(f_gpu) == f_cpu

            max_error = maximum(abs.(result - r_cpu))

            println(
                "N = ", N,
                " | Maximum error = ", max_error
            )

        end

    end

end
