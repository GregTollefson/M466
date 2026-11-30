# restriction_inplace.jl
# Phase 2: In-place full-weighting restriction

function restrict_full_weighting!(rc, r)

    N = size(r, 1)
    Nc = (N - 1) ÷ 2

    @assert N >= 3 && isodd(N)
    @assert size(r) == (N, N)
    @assert size(rc) == (Nc, Nc)

    @inbounds for J in 1:Nc
        for I in 1:Nc

            i = 2*I
            j = 2*J

            rc[I,J] = (
                4*r[i,j] +
                2*(r[i-1,j] + r[i+1,j] +
                   r[i,j-1] + r[i,j+1]) +
                r[i-1,j-1] + r[i-1,j+1] +
                r[i+1,j-1] + r[i+1,j+1]
            ) / 16

        end
    end

    return rc
end