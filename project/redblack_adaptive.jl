# redblack_adaptive.jl
# Adaptive red-black Gauss-Seidel smoothing

function redblack_step_adaptive!(u, f, h)

    N = size(f, 1)
    p = Threads.nthreads()

    # Determine threading threshold
    threshold = if p == 1
        typemax(Int)
    elseif p <= 2
        2047
    elseif p <= 8
        255
    elseif p <= 16
        1023
    else
        2047
    end

    # Select smoothing implementation
    if N >= threshold
        redblack_step_static!(u, f, h)
    else
        redblack_step!(u, f, h)
    end

    return u
end