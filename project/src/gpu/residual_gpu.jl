
# residual_gpu.jl
# M2.4.3: Fused CUDA residual calculation

using CUDA

function residual_kernel!(r, u, f, invh2, N)

    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if i <= N && j <= N

        # Account for boundary points in u
        ii = i + 1
        jj = j + 1

        @inbounds r[i,j] = f[i,j] - (
            4*u[ii,jj]
            - u[ii-1,jj]
            - u[ii+1,jj]
            - u[ii,jj-1]
            - u[ii,jj+1]
        ) * invh2

    end

    return nothing
end


function compute_residual_gpu!(r, u, f, h)

    N = size(f, 1)

    @assert size(f) == (N, N)
    @assert size(r) == (N, N)
    @assert size(u) == (N+2, N+2)

    invh2 = 1 / h^2

    threads = (32, 8)

    blocks = (
        cld(N, threads[1]),
        cld(N, threads[2])
    )

    @cuda threads=threads blocks=blocks residual_kernel!(
        r, u, f, invh2, N
    )

    return r
end
