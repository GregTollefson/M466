using CUDA
using Test
using Random

include("../src/cpu/operator_inplace.jl")
include("../src/gpu/operator_gpu.jl")

CUDA.allowscalar(false)

Random.seed!(1234)

@testset "CUDA Poisson Operator" begin

    for N in (3, 15, 63, 127, 255, 511, 1023)

        h = 1.0 / (N + 1)

        # CPU input with zero boundary conditions
        u_cpu = zeros(Float64, N+2, N+2)
        u_cpu[2:N+1, 2:N+1] .= randn(N, N)

        # CPU reference
        Au_cpu = zeros(Float64, N, N)
        apply_operator!(Au_cpu, u_cpu, h)

        # GPU arrays
        u_gpu = CuArray(u_cpu)
        Au_gpu = CuArray{Float64}(undef, N, N)

        # Execute GPU kernel
        CUDA.@sync apply_operator_gpu!(Au_gpu, u_gpu, h)

        # Transfer result back to CPU
        result = Array(Au_gpu)

        # Error analysis
        max_error = maximum(abs.(result - Au_cpu))

        relative_error =
            max_error / maximum(abs.(Au_cpu))

        @test isapprox(result, Au_cpu; rtol=1e-12, atol=1e-12)

        println(
            "N = ", N,
            " | Maximum error = ", max_error,
            " | Relative error = ", relative_error
        )

    end

end