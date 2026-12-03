
# restriction_gpu.jl
# M2.4.3: CUDA full-weighting restriction

using CUDA

function restriction_kernel!(rc, r, Nc)

    I = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    J = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if I <= Nc && J <= Nc

        # Map coarse-grid indices to fine-grid indices
        i = 2*I
        j = 2*J

        @inbounds rc[I,J] = (
            4*r[i,j] +
            2*(r[i-1,j] + r[i+1,j] +
               r[i,j-1] + r[i,j+1]) +
            r[i-1,j-1] + r[i-1,j+1] +
            r[i+1,j-1] + r[i+1,j+1]
        ) / 16

    end

    return nothing
end


function restrict_full_weighting_gpu!(rc, r)

    N = size(r, 1)
    Nc = (N - 1) ÷ 2

    @assert N >= 3 && isodd(N)
    @assert size(r) == (N, N)
    @assert size(rc) == (Nc, Nc)

    threads = (32, 8)

    blocks = (
        cld(Nc, threads[1]),
        cld(Nc, threads[2])
    )

    @cuda threads=threads blocks=blocks restriction_kernel!(
        rc, r, Nc
    )

    return rc
end
