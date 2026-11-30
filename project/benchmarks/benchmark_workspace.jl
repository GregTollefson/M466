# benchmark_workspace.jl
# M2.3 - Comparative multigrid workspace benchmark

using LinearAlgebra
using Statistics
using Printf
using Random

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

const REPEATS = 10

const GRID_SIZES = [63, 127, 255, 511, 1023, 2047]


# Dispatch to reference or workspace V-cycle
function run_cycle!(::Val{false}, u, f, h, ws, smoother::F) where {F}

    vcycle!(u, f, h; smoother=smoother)

end


function run_cycle!(::Val{true}, u, f, h, ws, smoother::F) where {F}

    vcycle_workspace!(u, f, h, ws; smoother=smoother)

end


# Specialized timing function
function measure_cycle!(mode::M, u, f, h, ws,
                        smoother::F) where {M,F}

    result = @timed run_cycle!(
        mode, u, f, h, ws, smoother
    )

    return result.time * 1000, result.bytes

end


function benchmark_grid(N)

    h = 1.0 / (N + 1)

    f = rand(N, N)
    u = zeros(Float64, N+2, N+2)

    ws = MGWorkspace(N)

    methods = (
        ("Baseline",  Val(false), redblack_step!),
        ("Adaptive",  Val(false), redblack_step_adaptive!),
        ("Workspace", Val(true),  redblack_step!),
        ("Combined",  Val(true),  redblack_step_adaptive!)
    )

    m = length(methods)

    times = zeros(REPEATS, m)
    allocations = zeros(Int, REPEATS, m)

    # Warm up all implementations
    for (_, mode, smoother) in methods

        fill!(u, 0.0)

        measure_cycle!(
            mode, u, f, h, ws, smoother
        )

    end

    # Rotate execution order
    for k in 1:REPEATS
        for j in 1:m

            idx = mod1(j + k - 1, m)

            _, mode, smoother = methods[idx]

            GC.gc()
            fill!(u, 0.0)

            times[k, idx], allocations[k, idx] =
                measure_cycle!(
                    mode, u, f, h, ws, smoother
                )

        end
    end

    baseline = median(times[:, 1])

    println("\nGrid size N = ", N)
    println("Number of unknowns = ", N^2)

    @printf("%-12s %14s %14s %14s %12s\n",
            "Method", "Median(ms)", "Min(ms)",
            "Allocated(MB)", "Speedup")

    println("-"^72)

    for j in eachindex(methods)

        med = median(times[:, j])
        minval = minimum(times[:, j])
        bytes = median(allocations[:, j])

        @printf("%-12s %14.6f %14.6f %14.6f %11.3fx\n",
                methods[j][1],
                med,
                minval,
                bytes / 1e6,
                baseline / med)

    end

    return methods, times, allocations

end


function main()

    println("M2.3 Multigrid Workspace Benchmark")
    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads:  ", BLAS.get_num_threads())
    println("Repetitions:   ", REPEATS)

    mkpath("results")

    filename = joinpath(@__DIR__, "..", "results", "m23_workspace_t$(Threads.nthreads()).csv")

    open(filename, "w") do io

        println(io,
            "threads,N,unknowns,method,median_ms,min_ms," *
            "allocated_bytes,speedup")

        for N in GRID_SIZES

            methods, times, allocations = benchmark_grid(N)

            baseline = median(times[:, 1])

            for j in eachindex(methods)

                med = median(times[:, j])

                println(io, join((
                    Threads.nthreads(),
                    N,
                    N^2,
                    methods[j][1],
                    med,
                    minimum(times[:, j]),
                    median(allocations[:, j]),
                    baseline / med
                ), ","))

            end
        end
    end

    println("\nResults saved to: ", filename)

end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end