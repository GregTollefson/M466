
using CUDA
using Test
using Random

include("../src/cpu/redblack.jl")
include("../src/gpu/redblack_gpu.jl")

CUDA.allowscalar(false)

Random.seed!(1234)

@testset "CUDA Red-Black Gauss-Seidel" begin

    for N in (3, 15, 63, 127, 255, 511, 1023)

        @testset "N = $N" begin

            h = 1.0 / (N + 1)

            # Initial solution and forcing function
            u_initial = zeros(Float64, N+2, N+2)
            u_initial[2:N+1, 2:N+1] .= randn(N, N)

            f_cpu = randn(N, N)
            u_cpu = copy(u_initial)

            # Transfer arrays to GPU
            u_gpu = CuArray(u_initial)
            f_gpu = CuArray(f_cpu)

            for sweep in 1:10

                # CPU reference
                redblack_step!(u_cpu, f_cpu, h)

                # GPU implementation
                CUDA.@sync redblack_step_gpu!(
                    u_gpu, f_gpu, h
                )

                result = Array(u_gpu)

                # Numerical equivalence
                @test isapprox(
                    result, u_cpu;
                    rtol=1e-12, atol=1e-12
                )

                # Boundary preservation
                @test result[1, :] == u_initial[1, :]
                @test result[end, :] == u_initial[end, :]
                @test result[:, 1] == u_initial[:, 1]
                @test result[:, end] == u_initial[:, end]

                if sweep in (1, 10)

                    max_error = maximum(
                        abs.(result - u_cpu)
                    )

                    println(
                        "N = ", N,
                        " | Sweep = ", sweep,
                        " | Maximum error = ", max_error
                    )

                end

            end

        end

    end

end
