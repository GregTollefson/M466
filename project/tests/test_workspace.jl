using Test

include("../src/cpu/multigrid_workspace.jl")

@testset "Multigrid workspace" begin

    for (N, expected_levels) in (
        (1, 0),
        (3, 1),
        (7, 2),
        (63, 5),
        (255, 7),
        (1023, 9),
        (2047, 10)
    )

        workspace = MGWorkspace(N)

        @test workspace.N == N
        @test length(workspace.levels) == expected_levels

        n = N

        for level in workspace.levels

            nc = (n - 1) ÷ 2

            @test size(level.r) == (n, n)
            @test size(level.rc) == (nc, nc)
            @test size(level.ec) == (nc+2, nc+2)
            @test size(level.ef) == (n, n)

            @test all(iszero, level.ec)

            n = nc

        end

        @test n == 1

        println(
            "N = $N",
            " | Workspace levels: $(length(workspace.levels))"
        )

    end

    # Reject invalid grid sizes
    @test_throws AssertionError MGWorkspace(0)
    @test_throws AssertionError MGWorkspace(2)
    @test_throws AssertionError MGWorkspace(5)
    @test_throws AssertionError MGWorkspace(9)

end