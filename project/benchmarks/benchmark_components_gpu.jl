
# benchmark_components_gpu.jl
# M2.4.4: CPU versus GPU component benchmarks

using CUDA
using Statistics
using Printf
using Random

include("../src/cpu/residual_inplace.jl")
include("../src/cpu/restriction_inplace.jl")
include("../src/cpu/prolongation_inplace.jl")

include("../src/gpu/residual_gpu.jl")
include("../src/gpu/restriction_gpu.jl")
include("../src/gpu/prolongation_gpu.jl")

CUDA.allowscalar(false)

const GRID_SIZES = (
    3, 7, 15, 31, 63, 127, 255,
    511, 1023, 2047, 4095
)

const REPS = 10

Random.seed!(1234)


# ============================================================
# Timing utility
# ============================================================

function measure_ms(f, reps)

    # Warm-up: exclude compilation
    f()

    times = zeros(Float64, reps)

    for k in 1:reps

        t0 = time_ns()
        f()
        times[k] = (time_ns() - t0) / 1e6

    end

    return times

end


# ============================================================
# Compare CPU and GPU implementations
# ============================================================

function compare_component(
    component, N, output_cpu, output_gpu,
    cpu_operation, gpu_operation,
    io, raw_io
)

    cpu_times = measure_ms(cpu_operation, REPS)

    gpu_times = measure_ms(REPS) do

        gpu_operation()
        CUDA.synchronize()

    end

    # Numerical validation
    result = Array(output_gpu)

    @assert all(isfinite, result)

    @assert isapprox(
        result, output_cpu;
        rtol=1e-12, atol=1e-12
    )

    max_error = maximum(abs, result .- output_cpu)

    cpu_ms = median(cpu_times)
    gpu_ms = median(gpu_times)

    speedup = cpu_ms / gpu_ms

    # Number of output points
    points = length(output_cpu)

    cpu_MUPS = points / (1000 * cpu_ms)
    gpu_MUPS = points / (1000 * gpu_ms)

    @printf(
        "%6d %-14s %12.6f %12.6f %10.2fx %12.3e\n",
        N, component, cpu_ms, gpu_ms,
        speedup, max_error
    )

    println(io, join((
        N,
        component,
        points,
        cpu_ms,
        gpu_ms,
        minimum(cpu_times),
        minimum(gpu_times),
        speedup,
        cpu_MUPS,
        gpu_MUPS,
        max_error
    ), ","))

    # Preserve individual timing measurements
    for k in 1:REPS

        println(raw_io, join((
            N, component, k,
            cpu_times[k], gpu_times[k]
        ), ","))

    end

end


# ============================================================
# Benchmark individual grid size
# ============================================================

function benchmark_grid(N, io, raw_io)

    h = 1.0 / (N + 1)
    Nc = (N - 1) ÷ 2

    # CPU arrays
    u = randn(Float64, N+2, N+2)
    f = randn(Float64, N, N)

    r = zeros(Float64, N, N)
    rc = zeros(Float64, Nc, Nc)

    ec = randn(Float64, Nc+2, Nc+2)
    ef = zeros(Float64, N, N)

    # GPU arrays
    ug = CuArray(u)
    fg = CuArray(f)

    rg = CUDA.zeros(Float64, N, N)
    rcg = CUDA.zeros(Float64, Nc, Nc)

    ecg = CuArray(ec)
    efg = CUDA.zeros(Float64, N, N)

    CUDA.synchronize()

    # --------------------------------------------------------
    # Fused residual
    # --------------------------------------------------------

    compare_component(
        "Residual", N, r, rg,
        () -> compute_residual!(r, u, f, h),
        () -> compute_residual_gpu!(rg, ug, fg, h),
        io, raw_io
    )

    # Ensure identical restriction inputs
    copyto!(rg, r)
    CUDA.synchronize()

    # --------------------------------------------------------
    # Full-weighting restriction
    # --------------------------------------------------------

    compare_component(
        "Restriction", N, rc, rcg,
        () -> restrict_full_weighting!(rc, r),
        () -> restrict_full_weighting_gpu!(rcg, rg),
        io, raw_io
    )

    # --------------------------------------------------------
    # Bilinear prolongation
    # --------------------------------------------------------

    compare_component(
        "Prolongation", N, ef, efg,
        () -> prolong_bilinear!(ef, ec),
        () -> prolong_bilinear_gpu!(efg, ecg),
        io, raw_io
    )

    flush(io)
    flush(raw_io)

    return nothing

end


# ============================================================
# Main benchmark
# ============================================================

function main()

    println("\nM2.4.4 CPU vs GPU Component Benchmark")

    println("Julia version: ", VERSION)
    println("Julia threads: ", Threads.nthreads())
    println("GPU:           ", CUDA.name(CUDA.device()))
    println("Precision:     Float64")
    println("Repetitions:   ", REPS)
    println("CUDA block:    (32, 8)")
    println()

    results_dir = joinpath(@__DIR__, "..", "results")
    mkpath(results_dir)

    filename = joinpath(
        results_dir, "m244_components_gpu.csv"
    )

    raw_filename = joinpath(
        results_dir, "m244_components_gpu_raw.csv"
    )

    @printf(
        "%6s %-14s %12s %12s %11s %12s\n",
        "N", "Component", "CPU(ms)", "GPU(ms)",
        "Speedup", "Max Error"
    )

    println("-"^76)

    open(filename, "w") do io

        open(raw_filename, "w") do raw_io

            println(io,
                "N,component,output_points," *
                "cpu_median_ms,gpu_median_ms," *
                "cpu_min_ms,gpu_min_ms,speedup," *
                "cpu_MUPS,gpu_MUPS,max_error"
            )

            println(raw_io,
                "N,component,repetition,cpu_ms,gpu_ms"
            )

            for N in GRID_SIZES

                benchmark_grid(N, io, raw_io)

                GC.gc()

            end

        end

    end

    println("-"^76)
    println("\nAll numerical validation checks passed.")
    println("Results saved to: ", filename)
    println("Raw timings saved to: ", raw_filename)

end

main()
