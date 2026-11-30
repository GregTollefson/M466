# benchmark_workspace_solver.jl
# M2.3 - Complete multigrid solver benchmark

include("benchmark_workspace.jl")

const TOL = 1e-8
const MAXCYCLES = 50
const SOLVER_REPEATS = 5


# Reference residual calculation
function solver_residual(::Val{false}, u, f, h, ws)

    return relative_residual(u, f, h)

end


# Workspace-based residual calculation
function solver_residual(::Val{true}, u, f, h, ws)

    r = ws.levels[1].r

    compute_residual!(r, u, f, h)

    return norm(r) / norm(f)

end


# Complete solve to convergence
function solve_benchmark!(mode::M, u, f, h, ws,
                          smoother::F) where {M,F}

    cycles = 0

    res = solver_residual(mode, u, f, h, ws)

    while res > TOL && cycles < MAXCYCLES

        run_cycle!(mode, u, f, h, ws, smoother)

        cycles += 1

        res = solver_residual(mode, u, f, h, ws)

    end

    return cycles, res

end


# Specialized solver timing
function measure_solver!(mode::M, u, f, h, ws,
                         smoother::F) where {M,F}

    return @timed solve_benchmark!(
        mode, u, f, h, ws, smoother
    )

end


function benchmark_solver_grid(N, io)

    h = 1.0 / (N + 1)

    f = ones(Float64, N, N)
    u = zeros(Float64, N+2, N+2)

    # Warm up workspace construction
    ws = MGWorkspace(N)

    setup_times = zeros(SOLVER_REPEATS)
    setup_bytes = zeros(Int, SOLVER_REPEATS)

    # Measure workspace initialization separately
    for k in 1:SOLVER_REPEATS

        GC.gc()

        result = @timed MGWorkspace(N)

        ws = result.value

        setup_times[k] = result.time
        setup_bytes[k] = result.bytes

    end

    methods = (
        ("Baseline",  Val(false), redblack_step!),
        ("Adaptive",  Val(false), redblack_step_adaptive!),
        ("Workspace", Val(true),  redblack_step!),
        ("Combined",  Val(true),  redblack_step_adaptive!)
    )

    m = length(methods)

    times = zeros(SOLVER_REPEATS, m)
    allocations = zeros(Int, SOLVER_REPEATS, m)
    cycles = zeros(Int, SOLVER_REPEATS, m)
    residuals = zeros(SOLVER_REPEATS, m)

    # Warm up complete solves
    for (_, mode, smoother) in methods

        fill!(u, 0.0)

        measure_solver!(
            mode, u, f, h, ws, smoother
        )

    end

    # Rotating execution order
    for k in 1:SOLVER_REPEATS
        for j in 1:m

            idx = mod1(j + k - 1, m)

            _, mode, smoother = methods[idx]

            GC.gc()
            fill!(u, 0.0)

            result = measure_solver!(
                mode, u, f, h, ws, smoother
            )

            cycles[k, idx], residuals[k, idx] =
                result.value

            times[k, idx] = result.time
            allocations[k, idx] = result.bytes

            @assert residuals[k, idx] < TOL

        end
    end

    baseline = median(times[:, 1])

    println("\nGrid size N = ", N)

    @printf("Workspace setup time: %.6f s\n",
            median(setup_times))

    @printf("Workspace setup allocation: %.6f MB\n",
            median(setup_bytes) / 1e6)

    @printf("%-12s %8s %14s %12s %12s %14s %10s\n",
            "Method", "Cycles", "Residual",
            "Median(s)", "Min(s)", "Allocated(MB)",
            "Speedup")

    println("-"^95)

    for j in eachindex(methods)

        med = median(times[:, j])
        minval = minimum(times[:, j])
        bytes = median(allocations[:, j])
        nc = maximum(cycles[:, j])
        res = maximum(residuals[:, j])

        speedup = baseline / med

        @printf(
            "%-12s %8d %14.4e %12.6f %12.6f %14.6f %9.3fx\n",
            methods[j][1], nc, res,
            med, minval, bytes / 1e6, speedup
        )

        uses_workspace = j >= 3

        println(io, join((
            Threads.nthreads(),
            N,
            N^2,
            methods[j][1],
            nc,
            res,
            med,
            minval,
            bytes,
            speedup,
            uses_workspace ? median(setup_times) : 0.0,
            uses_workspace ? median(setup_bytes) : 0
        ), ","))

    end

end


function solver_main()

    println("M2.3 Complete Multigrid Solver Benchmark")
    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads:  ", BLAS.get_num_threads())
    println("Tolerance:     ", TOL)
    println("Repetitions:   ", SOLVER_REPEATS)

    mkpath("results")

    filename =
        joinpath(@__DIR__, "..", "results", "m23_solver_t$(Threads.nthreads()).csv")

    open(filename, "w") do io

        println(io,
            "threads,N,unknowns,method,cycles,residual," *
            "median_s,min_s,allocated_bytes,speedup," *
            "setup_s,setup_bytes")

        for N in GRID_SIZES

            benchmark_solver_grid(N, io)

        end

    end

    println("\nResults saved to: ", filename)

end

solver_main()