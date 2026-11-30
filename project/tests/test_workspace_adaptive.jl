# test_workspace_adaptive.jl
# Validate combined memory and threading optimizations

using LinearAlgebra
using Random
using Test

include("../src/cpu/operator.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/redblack_static.jl")
include("../src/cpu/redblack_adaptive.jl")
include("../src/cpu/multigrid.jl")

include("../src/cpu/operator_inplace.jl")
include("../src/cpu/residual_inplace.jl")
include("../src/cpu/restriction_inplace.jl")
include("../src/cpu/prolongation_inplace.jl")
include("../src/cpu/multigrid_workspace.jl")
include("../src/cpu/multigrid_inplace.jl")

BLAS.set_num_threads(1)
Random.seed!(42)

println("Julia threads: ", Threads.nthreads())

@testset "Adaptive workspace V-cycle" begin

    for N in (31, 63, 127, 255, 511, 1023, 2047)

        h = 1.0 / (N + 1)
        f = rand(N, N)

        u_ref = zeros(Float64, N+2, N+2)
        u_seq = copy(u_ref)
        u_adp = copy(u_ref)

        ws_seq = MGWorkspace(N)
        ws_adp = MGWorkspace(N)

        # Compare five consecutive V-cycles
        for k in 1:5

            vcycle!(u_ref, f, h;
                    smoother=redblack_step!)

            vcycle_workspace!(
                u_seq, f, h, ws_seq;
                smoother=redblack_step!)

            vcycle_workspace!(
                u_adp, f, h, ws_adp;
                smoother=redblack_step_adaptive!)

            @test u_ref ≈ u_seq
            @test u_seq == u_adp

        end

        # Compare relative residuals
        res_ref = relative_residual(u_ref, f, h)
        res_seq = relative_residual(u_seq, f, h)
        res_adp = relative_residual(u_adp, f, h)

        @test isapprox(res_ref, res_seq; atol=1e-12)
        @test res_seq == res_adp

        # Measure allocations after warm-up
        alloc_seq = @allocated vcycle_workspace!(
            u_seq, f, h, ws_seq;
            smoother=redblack_step!)

        alloc_adp = @allocated vcycle_workspace!(
            u_adp, f, h, ws_adp;
            smoother=redblack_step_adaptive!)

        println("\nN = ", N)
        println("Reference residual:  ", res_ref)
        println("Workspace residual:  ", res_seq)
        println("Adaptive residual:   ", res_adp)
        println("Sequential allocation: ", alloc_seq, " bytes")
        println("Adaptive allocation:   ", alloc_adp, " bytes")

    end
end