using Statistics
using Printf

function thread_overhead()

    Threads.@threads :static for j in 1:2047
        nothing
    end

end

function run_benchmark(; reps=100)

    # Warm-up
    thread_overhead()

    times = zeros(reps)

    for k in 1:reps
        times[k] = @elapsed thread_overhead()
    end

    println("Julia threads: ", Threads.nthreads())

    @printf("Minimum: %.6f ms\n", 1000 * minimum(times))
    @printf("Median:  %.6f ms\n", 1000 * median(times))
    @printf("Maximum: %.6f ms\n", 1000 * maximum(times))

end

run_benchmark()