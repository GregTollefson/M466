# benchmark_operator_gpu.jl
# M2.4.1: CPU versus CUDA Poisson operator benchmark

using CUDA
using Statistics
using Printf
using Random

include("../src/cpu/operator_inplace.jl")
include("../src/gpu/operator_gpu.jl")

CUDA.allowscalar(false)

const GRID_SIZES = (
    63, 127, 255, 511, 1023, 2047, 4095, 8191
)

const REPS = 10

Random.seed!(1234)


# ============================================================
# Timing utility
# ============================================================

function median_ms(f, reps)

    # Warm-up: exclude JIT compilation
    f()

    times = zeros(Float64, reps)

    for k in 1:reps
        t0 = time_ns()
        f()
        times[k] = (time_ns() - t0) / 1e6
    end

    return median(times)
end


# ============================================================
# Benchmark individual grid size
# ============================================================

function benchmark_grid(N, reps)

    h = 1.0 / (N + 1)

    # CPU arrays
    u_cpu = zeros(Float64, N+2, N+2)
    u_cpu[2:N+1, 2:N+1] .= randn(N, N)

    Au_cpu = zeros(Float64, N, N)
    result = similar(Au_cpu)

    # GPU arrays
    u_gpu = CuArray(u_cpu)
    Au_gpu = CuArray{Float64}(undef, N, N)

    CUDA.synchronize()

    # --------------------------------------------------------
    # CPU: preallocated, in-place operator
    # --------------------------------------------------------

    cpu_ms = median_ms(reps) do
        apply_operator!(Au_cpu, u_cpu, h)
    end

    # --------------------------------------------------------
    # GPU: device-resident execution
    # --------------------------------------------------------

    gpu_ms = median_ms(reps) do
        apply_operator_gpu!(Au_gpu, u_gpu, h)
        CUDA.synchronize()
    end

    # --------------------------------------------------------
    # GPU: execution including memory transfers
    # --------------------------------------------------------

    gpu_e2e_ms = median_ms(reps) do
        copyto!(u_gpu, u_cpu)

        apply_operator_gpu!(Au_gpu, u_gpu, h)

        copyto!(result, Au_gpu)
        CUDA.synchronize()
    end

    # --------------------------------------------------------
    # Numerical validation
    # --------------------------------------------------------

    max_error = 0.0
    max_reference = 0.0

    @inbounds for i in eachindex(result, Au_cpu)
        max_error = max(
            max_error,
            abs(result[i] - Au_cpu[i])
        )

        max_reference = max(
            max_reference,
            abs(Au_cpu[i])
        )
    end

    relative_error =
        max_error / max(max_reference, eps(Float64))

    @assert relative_error <= 1e-12

    # --------------------------------------------------------
    # Performance metrics
    # --------------------------------------------------------

    unknowns = N^2

    gpu_speedup = cpu_ms / gpu_ms
    e2e_speedup = cpu_ms / gpu_e2e_ms

    # Five Float64 reads + one Float64 write
    logical_bytes = unknowns * 6 * sizeof(Float64)

    cpu_bandwidth = logical_bytes / (cpu_ms * 1e6)
    gpu_bandwidth = logical_bytes / (gpu_ms * 1e6)

    return (
        N = N,
        unknowns = unknowns,
        cpu_ms = cpu_ms,
        gpu_ms = gpu_ms,
        gpu_e2e_ms = gpu_e2e_ms,
        gpu_speedup = gpu_speedup,
        e2e_speedup = e2e_speedup,
        cpu_bandwidth = cpu_bandwidth,
        gpu_bandwidth = gpu_bandwidth,
        max_error = max_error,
        relative_error = relative_error
    )

end


# ============================================================
# Main benchmark
# ============================================================

function main()

    println("\nCPU vs GPU Poisson Operator Benchmark")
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
        results_dir,
        "m241_operator_gpu.csv"
    )

    @printf(
        "%6s %12s %12s %12s %12s %10s %10s\n",
        "N",
        "Unknowns",
        "CPU(ms)",
        "GPU(ms)",
        "E2E(ms)",
        "Speedup",
        "E2E Speed"
    )

    println("-"^82)

    open(filename, "w") do io

        println(io, join((
            "N",
            "unknowns",
            "cpu_ms",
            "gpu_ms",
            "gpu_e2e_ms",
            "gpu_speedup",
            "e2e_speedup",
            "cpu_bandwidth_GBs",
            "gpu_bandwidth_GBs",
            "max_error",
            "relative_error"
        ), ","))

        for N in GRID_SIZES

            r = benchmark_grid(N, REPS)

            @printf(
                "%6d %12d %12.6f %12.6f %12.6f %9.2fx %9.2fx\n",
                r.N,
                r.unknowns,
                r.cpu_ms,
                r.gpu_ms,
                r.gpu_e2e_ms,
                r.gpu_speedup,
                r.e2e_speedup
            )

            println(io, join(values(r), ","))
            flush(io)

        end
    end

    println("-"^82)
    println("\nAll numerical validation checks passed.")
    println("Results saved to: ", filename)

end

main()