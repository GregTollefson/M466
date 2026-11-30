# operator_inplace.jl
# Phase 2: In-place five-point finite-difference operator

function apply_operator!(Au, u, h)

    N = size(u, 1) - 2

    @assert size(u) == (N+2, N+2)
    @assert size(Au) == (N, N)

    invh2 = 1 / h^2

    @inbounds for j in 2:N+1
        for i in 2:N+1

            Au[i-1, j-1] = (
                4*u[i,j]
                - u[i-1,j]
                - u[i+1,j]
                - u[i,j-1]
                - u[i,j+1]
            ) * invh2

        end
    end

    return Au
end