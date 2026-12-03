# M2.4.6: Complete CPU/GPU multigrid solver benchmark.
# Reuse the M2.4.5 imports, component includes, settings and method names.
include(joinpath(@__DIR__, "benchmark_vcycle_gpu.jl"))
include(joinpath(@__DIR__, "..", "src", "gpu", "solver_gpu.jl"))

const SOLVER_TOL = 1e-8
const SOLVER_MAXCYCLES = 50
const SETUP_REPEATS = 3

# Match the stopping criterion and residual evaluation of the GPU solver.
function cpu_solver_residual(::Val{false}, u, f, h, ws, scale)
    return norm(compute_residual(u, f, h)) / scale
end

function cpu_solver_residual(::Val{true}, u, f, h, ws, scale)
    r = ws.levels[1].r
    compute_residual!(r, u, f, h)
    return norm(r) / scale
end

function cpu_solver_cycle!(::Val{false}, u, f, h, ws, smoother)
    vcycle!(u, f, h; nu1=2, nu2=2, smoother=smoother)
    return nothing
end

function cpu_solver_cycle!(::Val{true}, u, f, h, ws, smoother)
    vcycle_workspace!(u, f, h, ws; nu1=2, nu2=2, smoother=smoother)
    return nothing
end

function solve_cpu_benchmark!(mode::M, u, f, h, ws, smoother::F) where {M,F}
    fnorm = norm(f)
    scale = iszero(fnorm) ? 1.0 : fnorm
    rho = cpu_solver_residual(mode, u, f, h, ws, scale)
    cycles = 0
    while isfinite(rho) && rho >= SOLVER_TOL && cycles < SOLVER_MAXCYCLES
        cpu_solver_cycle!(mode, u, f, h, ws, smoother)
        cycles += 1
        rho = cpu_solver_residual(mode, u, f, h, ws, scale)
    end
    return (cycles=cycles, residual=rho,
            converged=isfinite(fnorm) && isfinite(rho) && rho < SOLVER_TOL)
end

function run_solver!(method, u, f, h, ws, ug, fg, wg, u0)
    if method == 1
        return solve_cpu_benchmark!(Val(false), u, f, h, ws, redblack_step!)
    elseif method == 2
        return solve_cpu_benchmark!(Val(true), u, f, h, ws, redblack_step!)
    elseif method == 3
        return solve_cpu_benchmark!(Val(true), u, f, h, ws, redblack_step_adaptive!)
    elseif method == 4
        stats = solve_multigrid_gpu!(ug, fg, h, wg; tol=SOLVER_TOL,
                    maxcycles=SOLVER_MAXCYCLES, nu1=2, nu2=2, threads=BLOCK)
        CUDA.synchronize()
        return stats
    elseif method == 5
        # Preallocated buffers. Include one upload of each input and one
        # download of the converged solution, NOT transfers every V-cycle.
        copyto!(ug, u0)
        copyto!(fg, f)
        stats = solve_multigrid_gpu!(ug, fg, h, wg; tol=SOLVER_TOL,
                    maxcycles=SOLVER_MAXCYCLES, nu1=2, nu2=2, threads=BLOCK)
        copyto!(u, ug)
        CUDA.synchronize()
        return stats
    else
        error("Unknown benchmark method: $method")
    end
end

function check_convergence(stats, method, N)
    @assert stats.converged "Failed to converge: $(METHODS[method]), N=$N, stats=$stats"
    @assert 0 < stats.cycles <= SOLVER_MAXCYCLES
    @assert isfinite(stats.residual) && stats.residual < SOLVER_TOL
    return nothing
end

# Measure one-time workspace/buffer preparation separately from solve times.
# GPU setup includes allocating the two top-level device arrays and uploading
# the initial guess and RHS. It is not added to transfer-inclusive solve time.
function make_gpu_setup(u0, f, N)
    ug = CuArray(u0)
    fg = CuArray(f)
    wg = MGWorkspaceGPU(N)
    CUDA.synchronize()
    return ug, fg, wg
end

function measure_solver_setup(u0, f, N)
    cpu_times = zeros(SETUP_REPEATS)
    gpu_times = zeros(SETUP_REPEATS)
    for k in 1:SETUP_REPEATS
        GC.gc()
        cpu_times[k] = 1000 * @elapsed begin
            ws = MGWorkspace(N)
        end
        ws = nothing
        GC.gc()
        CUDA.synchronize()
        gpu_times[k] = 1000 * @elapsed begin
            gpu_setup = make_gpu_setup(u0, f, N)
        end
        gpu_setup = nothing
        GC.gc()
    end
    return median(cpu_times), median(gpu_times)
end

function benchmark_solver_grid(N)
    h = 1.0 / (N + 1)
    f = ones(Float64, N, N) # Same problem as M2.3 complete solver benchmark.
    u0 = zeros(Float64, N+2, N+2)
    u = similar(u0)
    ws = MGWorkspace(N)
    ug, fg, wg = make_gpu_setup(u0, f, N)

    m = length(METHODS)
    times = zeros(REPEATS, m)
    cycles = zeros(Int, REPEATS, m)
    residuals = zeros(REPEATS, m)
    checked_residuals = zeros(m)
    errors = zeros(m)
    reference_cycles = 0
    reference = similar(u0)
    r = similar(f)
    fnorm = norm(f)

    # Warm up every method and validate each converged solution on the CPU,
    # outside the timing region. The first method is the numerical reference.
    for method in 1:m
        reset_state!(method, u, ug)
        stats = run_solver!(method, u, f, h, ws, ug, fg, wg, u0)
        check_convergence(stats, method, N)
        result = method == 4 ? Array(ug) : u
        @assert all(isfinite, result) "Nonfinite solution: $(METHODS[method]), N=$N"
        if method == 1
            copyto!(reference, result)
            reference_cycles = stats.cycles
        end
        compute_residual!(r, result, f, h)
        checked_residuals[method] = norm(r) / fnorm
        # Independent CPU check allows a small margin for roundoff differences.
        @assert checked_residuals[method] < 1.1 * SOLVER_TOL "Independent residual check failed: $(METHODS[method]), N=$N"
        errors[method] = maximum(abs, result .- reference)
        # Different stopping cycles may legitimately produce slightly different
        # solutions; require agreement at a tolerance appropriate to the solve.
        @assert isapprox(result, reference; rtol=1e-7, atol=1e-10) "Solution mismatch: $(METHODS[method]), N=$N"
        if stats.cycles != reference_cycles
            println("  Note: $(METHODS[method]) used $(stats.cycles) cycles; baseline used $reference_cycles")
        end
    end

    # Rotate method order. Allocation, GC and reset are excluded from solve
    # timing, except for baseline algorithm allocations and the timed transfers.
    for k in 1:REPEATS
        for j in 1:m
            method = mod1(j+k-1, m)
            GC.gc()
            reset_state!(method, u, ug)
            times[k, method] = 1000 * @elapsed begin
                stats = run_solver!(method, u, f, h, ws, ug, fg, wg, u0)
            end
            check_convergence(stats, method, N)
            cycles[k, method] = stats.cycles
            residuals[k, method] = stats.residual
        end
    end

    med = [median(view(times, :, j)) for j in 1:m]
    mins = [minimum(view(times, :, j)) for j in 1:m]
    cycle_min = [minimum(view(cycles, :, j)) for j in 1:m]
    cycle_max = [maximum(view(cycles, :, j)) for j in 1:m]
    res_max = [maximum(view(residuals, :, j)) for j in 1:m]
    bestcpu = minimum(med[1:3])

    # Release the timed workspaces before measuring new allocations.
    ws = nothing
    ug = fg = wg = nothing
    GC.gc()
    cpu_setup_ms, gpu_setup_ms = measure_solver_setup(u0, f, N)

    println("\nN = $N, unknowns = $(N^2)")
    @printf("Setup median (ms): CPU workspace %.6f | GPU buffers + workspace + initial upload %.6f\n",
            cpu_setup_ms, gpu_setup_ms)
    @printf("%-15s %8s %12s %12s %11s %11s %13s %12s\n",
            "Method", "Cycles", "Median(ms)", "Min(ms)", "vs Base", "vs BestCPU", "Rel residual", "Max error")
    println("-"^103)
    for j in 1:m
        cycle_label = cycle_min[j] == cycle_max[j] ? string(cycle_max[j]) : "$(cycle_min[j])-$(cycle_max[j])"
        @printf("%-15s %8s %12.6f %12.6f %10.3fx %10.3fx %13.5e %12.4e\n",
                METHODS[j], cycle_label, med[j], mins[j], med[1]/med[j],
                bestcpu/med[j], res_max[j], errors[j])
    end
    return (; med, mins, cycle_min, cycle_max, res_max, checked_residuals,
             errors, cpu_setup_ms, gpu_setup_ms)
end

function solver_main()
    println("M2.4.6 Complete CUDA Multigrid Solver Benchmark")
    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("BLAS threads:  ", BLAS.get_num_threads())
    println("GPU:           ", CUDA.name(CUDA.device()))
    println("Precision:     Float64")
    println("RHS:           ones(N,N)")
    println("Tolerance:     ", SOLVER_TOL)
    println("Max cycles:    ", SOLVER_MAXCYCLES)
    println("Repetitions:   ", REPEATS)
    println("Setup repeats: ", SETUP_REPEATS)
    println("CUDA block:    ", BLOCK)
    println("Smoothing:     2 pre, 2 post")
    filename = joinpath(@__DIR__, "..", "results", "m246_solver_gpu_t$(Threads.nthreads()).csv")
    mkpath(dirname(filename))
    open(filename, "w") do io
        println(io, "threads,N,unknowns,method,cycles_min,cycles_max,median_ms,min_ms,speedup_baseline,speedup_best_cpu,relative_residual,checked_relative_residual,max_abs_error,setup_median_ms,setup_repetitions,block_x,block_y,repetitions,tolerance,maxcycles")
        for N in GRID_SIZES
            b = benchmark_solver_grid(N)
            bestcpu = minimum(b.med[1:3])
            for j in eachindex(METHODS)
                setup_ms = j == 1 ? 0.0 : j <= 3 ? b.cpu_setup_ms : b.gpu_setup_ms
                println(io, join((Threads.nthreads(), N, N^2, METHODS[j],
                    b.cycle_min[j], b.cycle_max[j], b.med[j], b.mins[j],
                    b.med[1]/b.med[j], bestcpu/b.med[j], b.res_max[j],
                    b.checked_residuals[j], b.errors[j], setup_ms,
                    j == 1 ? 0 : SETUP_REPEATS, BLOCK[1], BLOCK[2], REPEATS,
                    SOLVER_TOL, SOLVER_MAXCYCLES), ","))
            end
            flush(io)
        end
    end
    println("\nResults saved to: ", normpath(filename))
end

if abspath(PROGRAM_FILE) == @__FILE__
    solver_main()
end
