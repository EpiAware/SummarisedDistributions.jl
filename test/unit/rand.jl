@testitem "A draw summarises the values of n people" begin
    using Distributions, Random, StableRNGs, Statistics
    for law in (LogNormal(1.0, 0.5), Poisson(3.0))
        drawn = rand(StableRNG(1), summarised(law; n = 9))
        people = rand(StableRNG(1), law, 9)
        @test drawn.mean ≈ mean(people)
        @test drawn.sd ≈ std(people)
        @test drawn.median ≈ median(people)
        @test [drawn.q25, drawn.q75] ≈ quantile(people, [0.25, 0.75])
    end
    @test keys(rand(summarised(Poisson(3.0); n = 9))) ==
        (:mean, :sd, :median, :q25, :q75)
end

@testitem "A table draws each study from its own law and size" begin
    using Distributions, StableRNGs
    laws = [LogNormal(1.0, 0.5), Poisson(3.0), Poisson(9.0)]
    n = [9, 40, 80]
    drawn = rand(StableRNG(1), summarised(laws; n))
    rng = StableRNG(1)
    for i in 1:3
        one_study = rand(rng, summarised(laws[i]; n = n[i]))
        @test map(column -> column[i], drawn) == one_study
    end
    shared = rand(StableRNG(1), summarised(laws[1]; n))
    @test all(column -> length(column) == 3, shared)
end
