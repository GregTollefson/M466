# test_vcycle_threaded.jl

using LinearAlgebra
using Random
using Test

include("../src/cpu/operator.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/redblack_static.jl")
include("../src/cpu/redblack_adaptive.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/multigrid.jl")

Random.seed!(42)

println("Julia threads: ", Threads.nthreads())

@testset "Adaptive V-cycle equivalence" begin

    for N in [31, 63, 127, 255, 511, 1023, 2047]

        h = 1.0 / (N + 1)
        f = rand(N, N)

        u_seq = zeros(N+2, N+2)
        u_thr = copy(u_seq)

        # Perform five V-cycles
        for k in 1:5
            vcycle!(u_seq, f, h;
                    smoother=redblack_step!)

            vcycle!(u_thr, f, h;
                    smoother=redblack_step_adaptive!)
        end

        # Compare solutions
        err = maximum(abs.(u_seq - u_thr))

        # Compare relative residuals
        res_seq = relative_residual(u_seq, f, h)
        res_thr = relative_residual(u_thr, f, h)

        println("\nN = ", N)
        println("Maximum difference:   ", err)
        println("Sequential residual:  ", res_seq)
        println("Threaded residual:    ", res_thr)

        @test u_seq == u_thr
        @test res_seq == res_thr

    end
end