
# prolongation_gpu.jl
# M2.4.3: CUDA bilinear prolongation

using CUDA

function prolongation_kernel!(ef, ec, Nf)

    i = (blockIdx().x - 1) * blockDim().x + threadIdx().x
    j = (blockIdx().y - 1) * blockDim().y + threadIdx().y

    if i <= Nf && j <= Nf

        # Map fine-grid indices to coarse-grid indices
        I = i ÷ 2 + 1
        J = j ÷ 2 + 1

        @inbounds begin

            if iseven(i) && iseven(j)

                # Direct copy
                ef[i,j] = ec[I,J]

            elseif isodd(i) && iseven(j)

                # First-coordinate interpolation
                ef[i,j] = (
                    ec[I,J] + ec[I+1,J]
                ) / 2

            elseif iseven(i) && isodd(j)

                # Second-coordinate interpolation
                ef[i,j] = (
                    ec[I,J] + ec[I,J+1]
                ) / 2

            else

                # Bilinear interpolation
                a = (ec[I,J] + ec[I+1,J]) / 2
                b = (ec[I,J+1] + ec[I+1,J+1]) / 2

                ef[i,j] = (a + b) / 2

            end

        end

    end

    return nothing
end


function prolong_bilinear_gpu!(ef, ec)

    Nc = size(ec, 1) - 2
    Nf = 2*Nc + 1

    @assert Nc >= 1
    @assert size(ec) == (Nc+2, Nc+2)
    @assert size(ef) == (Nf, Nf)

    threads = (32, 8)

    blocks = (
        cld(Nf, threads[1]),
        cld(Nf, threads[2])
    )

    @cuda threads=threads blocks=blocks prolongation_kernel!(
        ef, ec, Nf
    )

    return ef
end
