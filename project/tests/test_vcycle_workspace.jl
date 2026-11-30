using Test
using Random
using LinearAlgebra

include("../src/cpu/operator.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/multigrid.jl")

include("../src/cpu/operator_inplace.jl")
include("../src/cpu/residual_inplace.jl")
include("../src/cpu/restriction_inplace.jl")
include("../src/cpu/prolongation_inplace.jl")
include("../src/cpu/multigrid_workspace.jl")
include("../src/cpu/multigrid_inplace.jl")

Random.seed!(42)

@testset "Workspace V-cycle" begin

    for N in (1, 3, 7, 63, 255, 1023, 2047)

        h = 1.0 / (N + 1)

        f = rand(N, N)

        u_ref = zeros(Float64, N+2, N+2)
        u_opt = zeros(Float64, N+2, N+2)

        workspace = MGWorkspace(N)

        # Compare multiple V-cycles to verify workspace reuse
        for cycle in 1:5

            vcycle!(u_ref, f, h)

            vcycle_workspace!(
                u_opt, f, h, workspace
            )

            @test u_ref ≈ u_opt

        end

        # Compare relative residuals
        rr_ref = relative_residual(u_ref, f, h)
        rr_opt = relative_residual(u_opt, f, h)

        @test isapprox(rr_ref, rr_opt; atol=1e-12)

        # Measure allocations after compilation
        alloc_ref = @allocated vcycle!(u_ref, f, h)

        alloc_opt = @allocated vcycle_workspace!(
            u_opt, f, h, workspace
        )

        @test alloc_opt == 0

        println("N = $N")
        println("  Reference allocation: $alloc_ref bytes")
        println("  Workspace allocation: $alloc_opt bytes")
        println("  Solution difference: ",
                norm(u_ref - u_opt))
        println()

    end

end