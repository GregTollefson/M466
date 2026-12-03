
# benchmark_launch_config_gpu.jl
# M2.4.4: Comparative CUDA launch configuration benchmark

using CUDA
using Statistics
using Printf
using Random

include("../src/gpu/operator_gpu.jl")
include("../src/gpu/redblack_gpu.jl")
include("../src/gpu/residual_gpu.jl")
include("../src/gpu/restriction_gpu.jl")
include("../src/gpu/prolongation_gpu.jl")

CUDA.allowscalar(false)

Random.seed!(1234)

const BLOCK_CONFIGS = (
    (8, 8),
    (16, 8),
    (32, 4),
    (16, 16),
    (32, 8),
    (64, 4),
    (32, 16)
)

const BASELINE = (32, 8)

const GRID_SIZES = (
    3, 31, 127, 255,
    511, 1023, 2047, 4095
)

const REPS = 10


# ============================================================
# Benchmark a component across all block configurations
# ============================================================

function benchmark_component(
    component, N, output,
    operation, reset,
    io, raw_io
)

    nconfigs = length(BLOCK_CONFIGS)

    times = zeros(Float64, REPS, nconfigs)

    # --------------------------------------------------------
    # Establish reference output
    # --------------------------------------------------------

    reset()

    operation(BASELINE)

    CUDA.synchronize()

    reference = Array(output)

    @assert all(isfinite, reference)

    # --------------------------------------------------------
    # Warm up and validate each configuration
    # --------------------------------------------------------

    for threads in BLOCK_CONFIGS

        reset()

        operation(threads)

        CUDA.synchronize()

        result = Array(output)

        @assert all(isfinite, result)

        @assert isapprox(
            result, reference;
            rtol=1e-12, atol=1e-12
        )

    end

    # --------------------------------------------------------
    # Measure configurations in rotating order
    # --------------------------------------------------------

    for k in 1:REPS

        for j in 1:nconfigs

            idx = mod1(j + k - 1, nconfigs)

            threads = BLOCK_CONFIGS[idx]

            # Reset outside the timed region
            reset()

            CUDA.synchronize()

            t0 = time_ns()

            operation(threads)

            CUDA.synchronize()

            elapsed = (time_ns() - t0) / 1e6

            times[k, idx] = elapsed

            println(raw_io, join((
                N,
                component,
                threads[1],
                threads[2],
                k,
                j,
                elapsed
            ), ","))

        end

    end

    # --------------------------------------------------------
    # Analyze results
    # --------------------------------------------------------

    medians = [
        median(times[:, j])
        for j in 1:nconfigs
    ]

    baseline_idx = findfirst(
        ==(BASELINE), BLOCK_CONFIGS
    )

    baseline_ms = medians[baseline_idx]

    best_idx = argmin(medians)

    best_threads = BLOCK_CONFIGS[best_idx]

    best_ms = medians[best_idx]

    speedup = baseline_ms / best_ms

    improvement = 100 * (1 - best_ms / baseline_ms)

    # --------------------------------------------------------
    # Save aggregate results
    # --------------------------------------------------------

    for j in 1:nconfigs

        threads = BLOCK_CONFIGS[j]

        println(io, join((
            N,
            component,
            length(output),
            threads[1],
            threads[2],
            prod(threads),
            medians[j],
            minimum(times[:, j]),
            maximum(times[:, j]),
            std(times[:, j]),
            baseline_ms / medians[j]
        ), ","))

    end

    # Display winning configuration
    @printf(
        "%6d %-14s %-10s %12.6f %12.6f %9.2fx %9.2f%%\n",
        N,
        component,
        string(best_threads),
        baseline_ms,
        best_ms,
        speedup,
        improvement
    )

    flush(io)
    flush(raw_io)

    return nothing

end


# ============================================================
# Benchmark individual grid size
# ============================================================

function benchmark_grid(N, io, raw_io)

    h = 1.0 / (N + 1)

    Nc = (N - 1) ÷ 2

    # Device-resident input arrays
    u_initial = CuArray(randn(Float64, N+2, N+2))

    u = similar(u_initial)

    f = CuArray(randn(Float64, N, N))

    ec = CuArray(randn(Float64, Nc+2, Nc+2))

    # Preallocated output arrays
    Au = CUDA.zeros(Float64, N, N)

    r = CUDA.zeros(Float64, N, N)

    rc = CUDA.zeros(Float64, Nc, Nc)

    ef = CUDA.zeros(Float64, N, N)

    CUDA.synchronize()

    # No reset required for non-mutating inputs
    no_reset = () -> nothing

    # --------------------------------------------------------
    # 1. Poisson operator
    # --------------------------------------------------------

    benchmark_component(
        "Operator", N, Au,

        threads -> apply_operator_gpu!(
            Au, u_initial, h;
            threads=threads
        ),

        no_reset,

        io, raw_io
    )

    # --------------------------------------------------------
    # 2. Red-black Gauss-Seidel
    # --------------------------------------------------------

    benchmark_component(
        "Red-black", N, u,

        threads -> redblack_step_gpu!(
            u, f, h;
            threads=threads
        ),

        () -> copyto!(u, u_initial),

        io, raw_io
    )

    # --------------------------------------------------------
    # 3. Fused residual
    # --------------------------------------------------------

    benchmark_component(
        "Residual", N, r,

        threads -> compute_residual_gpu!(
            r, u_initial, f, h;
            threads=threads
        ),

        no_reset,

        io, raw_io
    )

    # --------------------------------------------------------
    # 4. Full-weighting restriction
    # --------------------------------------------------------

    benchmark_component(
        "Restriction", N, rc,

        threads -> restrict_full_weighting_gpu!(
            rc, r;
            threads=threads
        ),

        no_reset,

        io, raw_io
    )

    # --------------------------------------------------------
    # 5. Bilinear prolongation
    # --------------------------------------------------------

    benchmark_component(
        "Prolongation", N, ef,

        threads -> prolong_bilinear_gpu!(
            ef, ec;
            threads=threads
        ),

        no_reset,

        io, raw_io
    )

    return nothing

end


# ============================================================
# Main benchmark
# ============================================================

function main()

    println("\nM2.4.4 CUDA Launch Configuration Benchmark")

    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("GPU:           ", CUDA.name(CUDA.device()))
    println("Precision:     Float64")
    println("Repetitions:   ", REPS)
    println("Baseline:      ", BASELINE)
    println("Configurations:", BLOCK_CONFIGS)
    println()

    results_dir = joinpath(
        @__DIR__, "..", "results"
    )

    mkpath(results_dir)

    filename = joinpath(
        results_dir,
        "m244_launch_config_gpu.csv"
    )

    raw_filename = joinpath(
        results_dir,
        "m244_launch_config_gpu_raw.csv"
    )

    @printf(
        "%6s %-14s %-10s %12s %12s %10s %10s\n",
        "N",
        "Component",
        "Best block",
        "Base(ms)",
        "Best(ms)",
        "Speedup",
        "Reduction"
    )

    println("-"^84)

    open(filename, "w") do io

        open(raw_filename, "w") do raw_io

            println(io,
                "N,component,output_points," *
                "block_x,block_y,threads_per_block," *
                "median_ms,min_ms,max_ms,std_ms," *
                "speedup_vs_baseline"
            )

            println(raw_io,
                "N,component,block_x,block_y," *
                "repetition,execution_position,time_ms"
            )

            for N in GRID_SIZES

                benchmark_grid(N, io, raw_io)

                GC.gc()

            end

        end

    end

    println("-"^84)

    println("\nAll numerical validation checks passed.")

    println("Results saved to: ", filename)
    println("Raw timings saved to: ", raw_filename)

end

main()
