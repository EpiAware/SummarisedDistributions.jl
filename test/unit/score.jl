@testsnippet Laws begin
    using Distributions, LinearAlgebra, StableRNGs, Statistics
    laws = (
        LogNormal(1.0, 0.5), Gamma(2.0, 1.5), Normal(3.0, 2.0),
        NegativeBinomial(0.8, 0.3), Poisson(3.0), Weibull(1.5, 3.0),
    )
end

@testitem "The mean is scored by its own normal" setup = [Laws] begin
    for law in laws, n in (2, 9, 400), m in (2.1, 3.4)
        want = logpdf(Normal(mean(law), std(law) / sqrt(n)), m)
        @test logpdf(summarised(law; n), (; mean = m)) ≈ want
    end
end

@testitem "The mean and sd together match MvNormal" setup = [Laws] begin
    for law in laws, n in (2, 9, 400), m in (2.1, 3.4), s in (1.2, 2.5)
        σ = std(law)
        q = kurtosis(law) + 3 - (n - 3) / (n - 1)
        a, b = σ / sqrt(n), σ * sqrt(q / 4n)
        c = skewness(law) / sqrt(q) * a * b
        both = MvNormal([mean(law), σ], Symmetric([a^2 c; c b^2]))
        study = summarised(law; n)
        @test logpdf(study, (mean = m, sd = s)) ≈ logpdf(both, [m, s])
        @test logpdf(study, (; sd = s)) ≈ logpdf(Normal(σ, b), s)
    end
end

@testitem "Simulated studies spread as the score says" setup = [Laws] begin
    rng = StableRNG(1)
    for law in (Gamma(2.0, 1.5), Poisson(3.0), NegativeBinomial(2.0, 0.4))
        n = 400
        drawn = rand(rng, summarised(law; n = fill(n, 20_000)))
        q = kurtosis(law) + 3 - (n - 3) / (n - 1)
        @test mean(drawn.mean) ≈ mean(law) rtol = 0.005
        @test std(drawn.mean) ≈ std(law) / sqrt(n) rtol = 0.03
        @test mean(drawn.sd) ≈ std(law) rtol = 0.01
        @test std(drawn.sd) ≈ std(law) * sqrt(q / 4n) rtol = 0.03
        @test cor(drawn.mean, drawn.sd) ≈ skewness(law) / sqrt(q) atol = 0.03
    end
end

@testitem "A table adds up its studies" setup = [Laws] begin
    using DataFrames
    n = [40, 80, 25, 60]
    table = (
        n = n, mean = [3.2, 2.9, missing, missing],
        sd = [1.7, missing, 2.1, missing], median = fill(missing, 4),
    )
    rows = [
        (mean = 3.2, sd = 1.7), (mean = 2.9, sd = missing),
        (mean = missing, sd = 2.1), (mean = missing, sd = missing),
    ]
    for law in laws
        want = sum(
            logpdf(summarised(law; n = n[i]), rows[i]) for i in 1:4
        )
        @test logpdf(summarised(law; n), table) ≈ want
        @test logpdf(summarised(law; n), DataFrame(table)) ≈ want
        @test logpdf(summarised(fill(law, 4); n), table) ≈ want
        @test iszero(logpdf(summarised(law; n = 60), rows[4]))
    end
    mixed = [laws[1], laws[2], laws[4], laws[5]]
    want = sum(
        logpdf(summarised(mixed[i]; n = n[i]), rows[i]) for i in 1:4
    )
    @test logpdf(summarised(mixed; n), table) ≈ want
end

@testitem "What cannot be reported scores -Inf" setup = [Laws] begin
    study = summarised(LogNormal(1.0, 0.5); n = 40)
    @test logpdf(study, (; mean = -1.0)) == -Inf
    @test logpdf(summarised(Uniform(0, 3); n = 40), (; mean = 3.1)) == -Inf
    # Moments that overflow or are not finite.
    for law in (LogNormal(1.0, 30.0), Cauchy(), TDist(3.0))
        @test logpdf(summarised(law; n = 40), (mean = 3.0, sd = 1.7)) == -Inf
    end
    @test isfinite(logpdf(summarised(TDist(3.0); n = 40), (; mean = 0.3)))
end

@testitem "A NaN parameter stays NaN" setup = [Laws] begin
    nan_laws = (
        LogNormal(NaN, 0.5; check_args = false),
        LogNormal(1.0, NaN; check_args = false),
        TDist(NaN; check_args = false),
        Uniform(NaN, 9.0; check_args = false),
        2.0 + 3.0 * TDist(NaN; check_args = false),
        DiscreteNonParametric([1.0, 2.0], [NaN, NaN]; check_args = false),
    )
    for law in nan_laws, study in ((; mean = 1.5), (mean = 1.5, sd = 0.5))
        @test isnan(logpdf(summarised(law; n = 40), study))
        table = map(value -> [missing, value], study)
        @test isnan(logpdf(summarised(law; n = [40, 80]), table))
        @test isnan(logpdf(summarised([laws[1], law]; n = [40, 80]), table))
    end
end

@testitem "The score has one type and does not allocate" setup = [Laws] begin
    table = (mean = [3.2, 2.9], sd = [1.7, missing])
    score(law, table) = logpdf(summarised(law; n = 40), table)
    function allocated(law, table)
        score(law, table)
        return @allocated score(law, table)
    end
    for law in laws
        study, studies = summarised(law; n = 40), summarised(law; n = [40, 80])
        @test @inferred(logpdf(study, (; mean = 3.2))) isa Float64
        @test @inferred(logpdf(study, (mean = 3.2, sd = 1.7))) isa Float64
        @test @inferred(logpdf(studies, table)) isa Float64
        @test iszero(allocated(law, (mean = 3.2, sd = 1.7)))
    end
end

@testitem "Errors on a score say what to write" setup = [Laws] begin
    study = summarised(Poisson(2.0); n = 40)
    table = summarised(Poisson(2.0); n = [40, 80])
    @test_throws "name what was reported" logpdf(study, (; centre = 2.0))
    @test_throws "(; study.mean, study.sd)" logpdf(
        study, (mean = 2.0, median = 2.0)
    )
    @test_throws "one study reports one" logpdf(study, (; mean = [2.0, 1.0]))
    @test_throws "mean = [3.2, missing]" logpdf(table, (; mean = 2.0))
    @test_throws DimensionMismatch logpdf(table, (; mean = [2.0]))
    # A name that means one of the five is not dropped beside a right one.
    @test_throws "call it `sd`" logpdf(study, (mean = 2.0, std = 1.0))
    @test_throws "call it `q25`" logpdf(study, (median = 2.0, Q1 = 1.0))
    @test_throws "call it `mean`" logpdf(study, (; Mean = 2.0))
    @test logpdf(study, (mean = 2.0, author = "A", n = 40)) ==
        logpdf(study, (; mean = 2.0))
    @test logpdf(study, (mean = 2.0, Mean = 9.0)) ==
        logpdf(study, (; mean = 2.0))
    @test_throws "use `missing`" logpdf(study, (; mean = NaN))
    @test_throws "use `missing`" logpdf(table, (; sd = [1.0, NaN]))
    cut = summarised(truncated(LogNormal(1.0, 0.5); upper = 9.0); n = 40)
    @test_throws "does not have both; score its quantiles" logpdf(
        cut, (; mean = 1.0)
    )
    @test_throws "does not have both; score its quantiles" logpdf(
        cut, (; sd = 1.0)
    )
    # It has a mean and no variance.
    cut = summarised(truncated(Exponential(2.0); upper = 9.0); n = 40)
    @test_throws "does not have both" logpdf(cut, (; mean = 1.0))
    mixed = MixtureModel([Gamma(2.0, 1.0), Gamma(3.0, 1.0)])
    @test_throws "has no `skewness`; score its quantiles" logpdf(
        summarised(mixed; n = 40), (; sd = 1.0)
    )
    @test isfinite(logpdf(summarised(mixed; n = 40), (; mean = 2.5)))
    @test_throws "below zero" logpdf(study, (mean = 2.0, sd = -1.0))
    # It could be a mistake, so it is not taken as one not reported.
    for law in (LogNormal(1.0, 0.5), Poisson(3.0)),
            name in (:mean, :sd, :q25, :median, :q75)
        @test_throws "`$name` is NaN; use `missing`" logpdf(
            summarised(law; n = 40), NamedTuple{(name,)}((NaN,))
        )
    end
end

# The truth is drawn from the prior, so 90% intervals hold it 90% of the time.
@testitem "Intervals hold the truth as often as they say" setup = [Laws] begin
    function coverage(rng, prior, law, grid, sims)
        n = [60, 100, 200]
        prior_score = logpdf.(prior, grid)
        held = count(1:sims) do _
            truth = rand(rng, prior)
            drawn = rand(rng, summarised(law(truth); n))
            reported = (; drawn.mean, drawn.sd)
            score = prior_score .+
                [logpdf(summarised(law(x); n), reported) for x in grid]
            below = cumsum(exp.(score .- maximum(score)))
            below ./= last(below)
            lower = grid[searchsortedfirst(below, 0.05)]
            upper = grid[searchsortedfirst(below, 0.95)]
            lower <= truth <= upper
        end
        return held / sims
    end
    rng = StableRNG(2)
    # The standard error of each is about 0.007.
    shape = coverage(
        rng, LogNormal(0.7, 0.4), a -> Gamma(a, 1.5), 0.2:0.01:10, 2000
    )
    @test shape ≈ 0.9 atol = 0.025
    rate = coverage(rng, LogNormal(0.7, 0.4), Poisson, 0.2:0.01:9, 2000)
    @test rate ≈ 0.9 atol = 0.025
end

# Such as one with unknown parameters, whose own error is the clearer one.
@testitem "A law can say why it has no mean" setup = [Laws] begin
    struct Unknown <: ContinuousUnivariateDistribution end
    Statistics.mean(::Unknown) = throw(ArgumentError("its mean is unknown"))
    s = summarised(Unknown(); n = 40)
    @test_throws "its mean is unknown" logpdf(s, (; mean = 1.0))
    @test_throws "its mean is unknown" logpdf(s, (mean = 1.0, sd = 1.0))
end
