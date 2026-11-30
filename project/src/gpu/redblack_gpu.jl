
# redblack_gpu.jl
# Phase 2: CUDA red-black Gauss-Seidel smoother

using CUDA

function redblack_kernel!(u, f, h2, N, color)

    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if i <= N && j <= N

        # Select red or black grid points
        if (i + j) % 2 == color

            # Account for boundary points in u
            ii = i + 1
            jj = j + 1

            @inbounds u[ii,jj] = (
                u[ii-1,jj] + u[ii+1,jj] +
                u[ii,jj-1] + u[ii,jj+1] +
                h2 * f[i,j]
            ) / 4

        end

    end

    return nothing
end


function redblack_step_gpu!(u, f, h)

    N = size(f, 1)

    @assert size(f) == (N, N)
    @assert size(u) == (N+2, N+2)

    h2 = h^2

    threads = (32, 8)

    blocks = (
        cld(N, threads[1]),
        cld(N, threads[2])
    )

    # Red pass: even parity
    @cuda threads=threads blocks=blocks redblack_kernel!(
        u, f, h2, N, 0
    )

    # Black pass: odd parity
    @cuda threads=threads blocks=blocks redblack_kernel!(
        u, f, h2, N, 1
    )

    return u
end
