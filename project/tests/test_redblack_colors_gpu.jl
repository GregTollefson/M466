
using CUDA
using Test
using Random

include("../src/cpu/redblack.jl")
include("../src/gpu/redblack_gpu.jl")

CUDA.allowscalar(false)

Random.seed!(1234)

@testset "CUDA Individual Color Passes" begin

    for N in (3, 16, 63, 127, 255)

        @testset "N = $N" begin

            h = 1.0 / (N + 1)

            # Random values, including nonzero boundaries
            u_initial = randn(N+2, N+2)
            f_cpu = randn(N, N)

            u_cpu = copy(u_initial)
            u_gpu = CuArray(u_initial)
            f_gpu = CuArray(f_cpu)

            threads = (32, 8)
            blocks = (
                cld(N, threads[1]),
                cld(N, threads[2])
            )

            for color in (0, 1)

                previous = copy(u_cpu)

                # CPU reference for individual color
                for j in 1:N, i in 1:N

                    if (i+j) % 2 == color

                        ii = i + 1
                        jj = j + 1

                        u_cpu[ii,jj] = (
                            u_cpu[ii-1,jj] +
                            u_cpu[ii+1,jj] +
                            u_cpu[ii,jj-1] +
                            u_cpu[ii,jj+1] +
                            h^2 * f_cpu[i,j]
                        ) / 4

                    end

                end

                # Execute individual GPU color pass
                CUDA.@sync begin
                    @cuda threads=threads blocks=blocks redblack_kernel!(
                        u_gpu, f_gpu, h^2, N, color
                    )
                end

                result = Array(u_gpu)

                # Numerical equivalence
                @test isapprox(
                    result, u_cpu;
                    rtol=1e-12, atol=1e-12
                )

                # Verify opposite color was not modified
                @test all(
                    result[i+1,j+1] == previous[i+1,j+1]
                    for j in 1:N for i in 1:N
                    if (i+j) % 2 != color
                )

                # Verify nonzero boundary preservation
                @test result[1,:] == u_initial[1,:]
                @test result[end,:] == u_initial[end,:]
                @test result[:,1] == u_initial[:,1]
                @test result[:,end] == u_initial[:,end]

            end

            # Compare complete sweep against CPU smoother
            reference = copy(u_initial)
            redblack_step!(reference, f_cpu, h)

            @test isapprox(
                Array(u_gpu), reference;
                rtol=1e-12, atol=1e-12
            )

        end

    end

end
