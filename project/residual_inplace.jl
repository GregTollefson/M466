# residual_inplace.jl
# Phase 2: Fused in-place residual calculation

function compute_residual!(r, u, f, h)

    N = size(f, 1)

    @assert size(f) == (N, N)
    @assert size(r) == (N, N)
    @assert size(u) == (N+2, N+2)

    invh2 = 1 / h^2

    @inbounds for j in 2:N+1
        for i in 2:N+1

            r[i-1, j-1] = f[i-1, j-1] - (
                4*u[i,j]
                - u[i-1,j]
                - u[i+1,j]
                - u[i,j-1]
                - u[i,j+1]
            ) * invh2

        end
    end

    return r
end