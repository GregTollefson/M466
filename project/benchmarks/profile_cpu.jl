
# profile_cpu.jl
# M2.1c - CPU multigrid profiling

using LinearAlgebra
using Profile
using Printf

include("../src/cpu/operator.jl")
include("../src/cpu/redblack.jl")
include("../src/cpu/residual.jl")
include("../src/cpu/multigrid.jl")

BLAS.set_num_threads(1)

function solve_multigrid!(u, f, h)

    cycles = 0
    res = relative_residual(u, f, h)

    while res > 1e-8 && cycles < 50
        vcycle!(u, f, h)
        cycles += 1
        res = relative_residual(u, f, h)
    end

    return cycles, res
end

function main()

    N = 2047
    h = 1.0 / (N + 1)

    u = zeros(Float64, N+2, N+2)
    f = ones(Float64, N, N)

    # Warm-up to exclude compilation overhead
    solve_multigrid!(u, f, h)

    GC.gc()
    Profile.clear()

    # Collect profiling samples
    @profile for k in 1:10
        fill!(u, 0.0)
        solve_multigrid!(u, f, h)
    end

    # Display profiling results
    println("\nCPU Multigrid Profile")
    println("Grid size: ", N)
    println("Unknowns:  ", N^2)

    Profile.print(
        format=:tree,
        mincount=50,
        maxdepth=12
    )
end

main()
