using LinearAlgebra
using Random
using Test

include("../src/cpu/redblack.jl")
include("../src/cpu/redblack_threaded.jl")

Random.seed!(42)

println("Julia threads: ", Threads.nthreads())

@testset "Threaded red-black equivalence" begin

    for N in [31, 63, 127, 255, 511]

        h = 1.0 / (N + 1)
        f = rand(N, N)

        u_initial = zeros(N+2, N+2)

        u_seq = copy(u_initial)
        u_thr = copy(u_initial)

        for k in 1:10
            redblack_step!(u_seq, f, h)
            redblack_step_threaded!(u_thr, f, h)
        end

        err = maximum(abs.(u_seq - u_thr))

        println("N = ", N,
                ", maximum difference = ", err)

        @test u_seq == u_thr

    end
end