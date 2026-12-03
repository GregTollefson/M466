
# test_prolongation_gpu.jl
# M2.4.3: Validate CUDA bilinear prolongation

using CUDA
using Test
using Random

include("../src/cpu/prolongation_inplace.jl")
include("../src/gpu/prolongation_gpu.jl")

CUDA.allowscalar(false)

Random.seed!(1234)

@testset "CUDA Bilinear Prolongation" begin

    for Nc in (1, 3, 7, 31, 63, 127, 255, 511)

        @testset "Nc = $Nc" begin

            Nf = 2*Nc + 1

            # Coarse-grid correction including boundaries
            ec_cpu = randn(Float64, Nc+2, Nc+2)

            # Preallocate fine-grid correction
            ef_cpu = zeros(Float64, Nf, Nf)

            # CPU reference
            prolong_bilinear!(ef_cpu, ec_cpu)

            # GPU arrays
            ec_gpu = CuArray(ec_cpu)
            ef_gpu = CUDA.fill(NaN, Nf, Nf)

            # GPU prolongation
            CUDA.@sync prolong_bilinear_gpu!(
                ef_gpu, ec_gpu
            )

            result = Array(ef_gpu)

            # Numerical equivalence
            @test isapprox(
                result, ef_cpu;
                rtol=1e-12, atol=1e-12
            )

            # Verify all output elements were written
            @test all(isfinite, result)

            # Verify input preservation
            @test Array(ec_gpu) == ec_cpu

            # Verify fine-grid dimensions
            @test size(result) == (Nf, Nf)

            max_error = maximum(abs.(result - ef_cpu))

            println(
                "Nc = ", Nc,
                " | Nf = ", Nf,
                " | Maximum error = ", max_error
            )

        end

    end

end
