# prolongation_inplace.jl
# Phase 2: In-place bilinear prolongation
#
# ec includes coarse-grid boundary points.
# ef contains only fine-grid interior points.

function prolong_bilinear!(ef, ec)

    Nc = size(ec, 1) - 2
    Nf = 2*Nc + 1

    @assert Nc >= 1
    @assert size(ec) == (Nc+2, Nc+2)
    @assert size(ef) == (Nf, Nf)

    @inbounds for j in 1:Nf
        for i in 1:Nf

            I = i ÷ 2 + 1
            J = j ÷ 2 + 1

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

    return ef
end