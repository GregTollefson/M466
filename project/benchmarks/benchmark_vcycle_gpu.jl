# M2.4.5: CPU/GPU complete V-cycle benchmark
using CUDA
using LinearAlgebra
using Random
using Statistics
using Printf

for file in ("operator", "residual", "redblack", "redblack_static",
             "redblack_adaptive", "multigrid", "operator_inplace",
             "residual_inplace", "restriction_inplace", "prolongation_inplace",
             "multigrid_workspace", "multigrid_inplace")
    include(joinpath(@__DIR__, "..", "src", "cpu", file * ".jl"))
end
for file in ("redblack_gpu", "residual_gpu", "restriction_gpu",
             "prolongation_gpu", "multigrid_workspace_gpu", "multigrid_gpu")
    include(joinpath(@__DIR__, "..", "src", "gpu", file * ".jl"))
end

CUDA.allowscalar(false)
BLAS.set_num_threads(1)
const REPEATS = 10
const GRID_SIZES = (3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047)
const BLOCK = (32, 8)
const METHODS = ("CPU Baseline", "CPU Workspace", "CPU Combined",
                 "GPU Resident", "GPU Transfer")

function run_cycle!(method, u, f, h, ws, ug, fg, wg, u0)
    if method == 1
        vcycle!(u, f, h; nu1=2, nu2=2)
    elseif method == 2
        vcycle_workspace!(u, f, h, ws; nu1=2, nu2=2)
    elseif method == 3
        vcycle_workspace!(u, f, h, ws; nu1=2, nu2=2,
                          smoother=redblack_step_adaptive!)
    elseif method == 4
        CUDA.@sync vcycle_workspace_gpu!(ug, fg, h, wg;
                                        nu1=2, nu2=2, threads=BLOCK)
    elseif method == 5
        # Preallocated buffers; includes both input transfers and output copy.
        CUDA.@sync begin
            copyto!(ug, u0)
            copyto!(fg, f)
            vcycle_workspace_gpu!(ug, fg, h, wg;
                                  nu1=2, nu2=2, threads=BLOCK)
            copyto!(u, ug)
        end
    else
        error("Unknown benchmark method")
    end
    return nothing
end

function reset_state!(method, u, ug)
    if method <= 3
        fill!(u, 0.0)
    elseif method == 4
        CUDA.@sync fill!(ug, 0.0)
    end
    # Transfer method resets ug from u0 inside its timed region.
    return nothing
end

function benchmark_grid(N)
    h = 1.0 / (N + 1)
    rng = MersenneTwister(42 + N)
    f = rand(rng, Float64, N, N)
    u0 = zeros(Float64, N+2, N+2)
    u = similar(u0)
    ws = MGWorkspace(N)
    ug = CuArray(u0)
    fg = CuArray(f)
    wg = MGWorkspaceGPU(N)
    CUDA.synchronize()

    m = length(METHODS)
    times = zeros(REPEATS, m)
    residuals = zeros(m)
    errors = zeros(m)
    reference = copy(u0)
    vcycle!(reference, f, h; nu1=2, nu2=2)
    r = zeros(Float64, N, N)
    fnorm = norm(f)

    # Warm up every method, then validate on identical input.
    for method in 1:m
        reset_state!(method, u, ug)
        run_cycle!(method, u, f, h, ws, ug, fg, wg, u0)
        result = method == 4 ? Array(ug) : u
        @assert all(isfinite, result) "Nonfinite result: $(METHODS[method]), N=$N"
        @assert isapprox(result, reference; rtol=1e-11, atol=1e-12) "CPU/GPU mismatch: $(METHODS[method]), N=$N"
        errors[method] = maximum(abs, result .- reference)
        compute_residual!(r, result, f, h)
        residuals[method] = norm(r) / fnorm
    end

    # Rotate order to reduce systematic timing bias.
    # Allocate workspaces, collect garbage and reset state outside timing.
    for k in 1:REPEATS
        for j in 1:m
            method = mod1(j+k-1, m)
            GC.gc()
            reset_state!(method, u, ug)
            times[k, method] = 1000 * @elapsed run_cycle!(
                method, u, f, h, ws, ug, fg, wg, u0)
        end
    end

    med = [median(view(times, :, j)) for j in 1:m]
    mins = [minimum(view(times, :, j)) for j in 1:m]
    bestcpu = minimum(med[1:3])
    println("\nN = $N, unknowns = $(N^2)")
    @printf("%-15s %12s %12s %11s %11s %13s %12s\n",
            "Method", "Median(ms)", "Min(ms)", "vs Base", "vs BestCPU", "Rel residual", "Max error")
    println("-"^95)
    for j in 1:m
        @printf("%-15s %12.6f %12.6f %10.3fx %10.3fx %13.5e %12.4e\n",
                METHODS[j], med[j], mins[j], med[1]/med[j],
                bestcpu/med[j], residuals[j], errors[j])
    end
    return med, mins, residuals, errors
end

function main()
    println("M2.4.5 Complete CUDA V-cycle Benchmark")
    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("GPU:           ", CUDA.name(CUDA.device()))
    println("Precision:     Float64")
    println("Repetitions:   ", REPEATS)
    println("CUDA block:    ", BLOCK)
    println("Smoothing:     2 pre, 2 post")
    filename = joinpath(@__DIR__, "..", "results", "m245_vcycle_gpu_t$(Threads.nthreads()).csv")
    mkpath(dirname(filename))
    open(filename, "w") do io
        println(io, "threads,N,unknowns,method,median_ms,min_ms,speedup_baseline,speedup_best_cpu,relative_residual,max_abs_error,block_x,block_y,repetitions")
        for N in GRID_SIZES
            med, mins, residuals, errors = benchmark_grid(N)
            bestcpu = minimum(med[1:3])
            for j in eachindex(METHODS)
                println(io, join((Threads.nthreads(), N, N^2, METHODS[j],
                    med[j], mins[j], med[1]/med[j], bestcpu/med[j],
                    residuals[j], errors[j], BLOCK[1], BLOCK[2], REPEATS), ","))
            end
            flush(io)
        end
    end
    println("\nResults saved to: ", normpath(filename))
end

if abspath(PROGRAM_FILE) == @__FILE__
    main()
end
