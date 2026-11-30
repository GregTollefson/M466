
# benchmark_redblack_gpu.jl
# M2.4.2: CPU versus CUDA red-black Gauss-Seidel

using CUDA
using Statistics
using Printf
using Random

include("../src/cpu/redblack.jl")
include("../src/cpu/redblack_static.jl")
include("../src/cpu/redblack_adaptive.jl")
include("../src/gpu/redblack_gpu.jl")

CUDA.allowscalar(false)

const GRID_SIZES = (
    63, 127, 255, 511, 1023, 2047, 4095
)

const REPS = 10

Random.seed!(1234)


# ============================================================
# Timing utility
# ============================================================

function measure_ms(f, reps)

    # Warm-up: exclude JIT compilation
    f()

    times = zeros(Float64, reps)

    for k in 1:reps

        t0 = time_ns()
        f()
        times[k] = (time_ns() - t0) / 1e6

    end

    return (
        median = median(times),
        minimum = minimum(times)
    )

end


# ============================================================
# Benchmark individual grid size
# ============================================================

function benchmark_grid(N, reps)

    h = 1.0 / (N + 1)

    # Common initial conditions
    u_initial = zeros(Float64, N+2, N+2)
    u_initial[2:N+1, 2:N+1] .= randn(N, N)

    f_cpu = randn(N, N)

    # Independent solution arrays
    u_serial = copy(u_initial)
    u_static = copy(u_initial)
    u_adaptive = copy(u_initial)

    # Device-resident arrays
    u_gpu = CuArray(u_initial)
    f_gpu = CuArray(f_cpu)

    CUDA.synchronize()

    # --------------------------------------------------------
    # Serial CPU
    # --------------------------------------------------------

    serial = measure_ms(reps) do

        redblack_step!(u_serial, f_cpu, h)

    end

    # --------------------------------------------------------
    # Static threaded CPU
    # --------------------------------------------------------

    static = measure_ms(reps) do

        redblack_step_static!(u_static, f_cpu, h)

    end

    # --------------------------------------------------------
    # Adaptive CPU
    # --------------------------------------------------------

    adaptive = measure_ms(reps) do

        redblack_step_adaptive!(u_adaptive, f_cpu, h)

    end

    # --------------------------------------------------------
    # CUDA GPU
    # --------------------------------------------------------

    gpu = measure_ms(reps) do

        redblack_step_gpu!(u_gpu, f_gpu, h)
        CUDA.synchronize()

    end

    # --------------------------------------------------------
    # Numerical validation
    # All implementations executed REPS + 1 sweeps
    # --------------------------------------------------------

    result = Array(u_gpu)

    @assert isapprox(
        u_static, u_serial;
        rtol=1e-12, atol=1e-12
    )

    @assert isapprox(
        u_adaptive, u_serial;
        rtol=1e-12, atol=1e-12
    )

    @assert isapprox(
        result, u_serial;
        rtol=1e-12, atol=1e-12
    )

    max_error = maximum(abs.(result - u_serial))

    relative_error = max_error /
        max(maximum(abs, u_serial), eps(Float64))

    # --------------------------------------------------------
    # Performance metrics
    # --------------------------------------------------------

    unknowns = N^2

    return (
        N = N,
        unknowns = unknowns,

        serial_ms = serial.median,
        static_ms = static.median,
        adaptive_ms = adaptive.median,
        gpu_ms = gpu.median,

        serial_min_ms = serial.minimum,
        static_min_ms = static.minimum,
        adaptive_min_ms = adaptive.minimum,
        gpu_min_ms = gpu.minimum,

        static_speedup = serial.median / static.median,
        adaptive_speedup = serial.median / adaptive.median,
        gpu_serial_speedup = serial.median / gpu.median,
        gpu_static_speedup = static.median / gpu.median,
        gpu_adaptive_speedup = adaptive.median / gpu.median,

        serial_MUPS = unknowns / (serial.median * 1000),
        static_MUPS = unknowns / (static.median * 1000),
        adaptive_MUPS = unknowns / (adaptive.median * 1000),
        gpu_MUPS = unknowns / (gpu.median * 1000),

        max_error = max_error,
        relative_error = relative_error
    )

end


# ============================================================
# Main benchmark
# ============================================================

function main()

    println("\nCPU vs GPU Red-Black Gauss-Seidel Benchmark")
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
        "m242_redblack_gpu_t$(Threads.nthreads()).csv"
    )

    @printf(
        "%6s %12s %12s %12s %12s %12s %12s %12s\n",
        "N",
        "Unknowns",
        "Serial(ms)",
        "Static(ms)",
        "Adaptive(ms)",
        "GPU(ms)",
        "GPU/Serial",
        "GPU/Adapt"
    )

    println("-"^104)

    open(filename, "w") do io

        for (k, N) in enumerate(GRID_SIZES)

            r = benchmark_grid(N, REPS)

            if k == 1
                println(io, join(keys(r), ","))
            end

            @printf(
                "%6d %12d %12.6f %12.6f %12.6f %12.6f %11.2fx %11.2fx\n",
                r.N,
                r.unknowns,
                r.serial_ms,
                r.static_ms,
                r.adaptive_ms,
                r.gpu_ms,
                r.gpu_serial_speedup,
                r.gpu_adaptive_speedup
            )

            println(io, join(values(r), ","))
            flush(io)

        end

    end

    println("-"^104)
    println("\nAll numerical validation checks passed.")
    println("Results saved to: ", filename)

end

main()
