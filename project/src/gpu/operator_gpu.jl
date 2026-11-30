# operator_gpu.jl
# Phase 2: CUDA five-point finite-difference operator

using CUDA

function apply_operator_kernel!(Au, u, invh2, N)

    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if i <= N && j <= N

        # Account for the boundary points in u
        ii = i + 1
        jj = j + 1

        @inbounds Au[i,j] = (
            4*u[ii,jj]
            - u[ii-1,jj]
            - u[ii+1,jj]
            - u[ii,jj-1]
            - u[ii,jj+1]
        ) * invh2

    end

    return nothing
end


function apply_operator_gpu!(Au, u, h)

    N = size(u, 1) - 2

    @assert size(u) == (N+2, N+2)
    @assert size(Au) == (N, N)

    invh2 = 1 / h^2

    threads = (32, 8)
    blocks = (
        cld(N, threads[1]),
        cld(N, threads[2])
    )

    @cuda threads=threads blocks=blocks apply_operator_kernel!(
        Au, u, invh2, N
    )

    return Au
end