
# test_restriction_gpu.jl
# M2.4.3: Validate CUDA full-weighting restriction

using CUDA
using Test
using Random

include("../src/cpu/restriction_inplace.jl")
include("../src/gpu/restriction_gpu.jl")

CUDA.allowscalar(false)

Random.seed!(1234)

@testset "CUDA Full-Weighting Restriction" begin

    for N in (3, 7, 15, 63, 127, 255, 511, 1023)

        @testset "N = $N" begin

            Nc = (N - 1) ÷ 2

            # Fine-grid residual
            r_cpu = randn(Float64, N, N)

            # Preallocate coarse-grid residual
            rc_cpu = zeros(Float64, Nc, Nc)

            # CPU reference
            restrict_full_weighting!(rc_cpu, r_cpu)

            # GPU arrays
            r_gpu = CuArray(r_cpu)
            rc_gpu = CUDA.fill(NaN, Nc, Nc)

            # GPU restriction
            CUDA.@sync restrict_full_weighting_gpu!(
                rc_gpu, r_gpu
            )

            result = Array(rc_gpu)

            # Numerical equivalence
            @test isapprox(
                result, rc_cpu;
                rtol=1e-12, atol=1e-12
            )

            # Verify all output elements were written
            @test all(isfinite, result)

            # Verify input preservation
            @test Array(r_gpu) == r_cpu

            # Verify coarse-grid dimensions
            @test size(result) == (Nc, Nc)

            max_error = maximum(abs.(result - rc_cpu))

            println(
                "N = ", N,
                " | Nc = ", Nc,
                " | Maximum error = ", max_error
            )

        end

    end

end
