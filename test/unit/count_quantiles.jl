# The chance of every set of quantiles that `n` people can give, by going
# through every way to share the values out, with none of the package's code.
@testsnippet EverySample begin
    using Distributions, Statistics
    function every_sample(law, n, at)
        lowest, chances = minimum(law), pdf.(law, support(law))
        total = Dict{Vector{Float64}, Float64}()
        function share(i, left, counts)
            if i == length(chances)
                counts = [counts; left]
                people = reduce(
                    vcat, fill(lowest + v - 1, c) for (v, c) in pairs(counts)
                )
                reported = quantile(people, at)
                total[reported] = get(total, reported, 0.0) +
                    pdf(Multinomial(n, chances), counts)
                return nothing
            end
            foreach(m -> share(i + 1, left - m, [counts; m]), 0:left)
            return nothing
        end
        share(1, n, Int[])
        return total
    end
    chance(s, study) = exp(logpdf(s, study))
end

@testitem "Counts match every possible sample" setup = [EverySample] begin
    names = (
        ([0.25, 0.5, 0.75], (:q25, :median, :q75)), ([0.5], (:median,)),
        ([0.25, 0.75], (:q25, :q75)), ([0.75], (:q75,)),
    )
    # These sizes have quantiles on a person, halfway and at each quarter, and
    # laws this wide often leave a gap between two people.
    for law in (Binomial(4, 0.4), DiscreteUniform(2, 7)), n in 4:9
        s = summarised(law; n)
        for (at, name) in names
            possible = every_sample(law, n, at)
            got = [chance(s, NamedTuple{name}(x)) for x in keys(possible)]
            @test got ≈ collect(values(possible)) rtol = 1.0e-10
            @test sum(got) ≈ 1
        end
    end
end

@testitem "Counts and whole days match simulation" setup = [EverySample] begin
    using CensoredDistributions, StableRNGs
    days = double_interval_censored(
        LogNormal(1.4, 0.6), Uniform(0.0, 1.0); interval = 1.0
    )
    rng = StableRNG(1)
    sims = 20_000
    laws = (NegativeBinomial(0.8, 0.3), Poisson(4.0), days)
    # Weeks, and months of uneven length, where a value is the start of one.
    weeks = double_interval_censored(
        LogNormal(2.5, 0.6), Uniform(0.0, 7.0); interval = 7
    )
    months = interval_censored(LogNormal(3.5, 0.6), [0, 31, 59, 90, 120])
    laws = (laws..., weeks, truncated(weeks; upper = 35), months)
    mixed = MixtureModel([weeks, interval_censored(Gamma(2.0, 6.0), 7)])
    laws = (laws..., mixed, truncated(mixed; upper = 35))
    # Nobody can have a value of 1.
    @test logpdf(summarised(mixed; n = 10), (; q25 = 0.25)) == -Inf
    for law in laws, n in (9, 10, 40)
        s = summarised(law; n)
        seen = Dict{NTuple{3, Float64}, Int}()
        for _ in 1:sims
            x = rand(rng, s)
            key = (x.q25, x.median, x.q75)
            seen[key] = get(seen, key, 0) + 1
        end
        chances = Dict(
            key => chance(s, (q25 = key[1], median = key[2], q75 = key[3]))
                for key in keys(seen)
        )
        # Those not seen have what is left, which is little.
        @test 0.93 < sum(values(chances)) < 1 + 1.0e-9
        for key in first(sort(collect(keys(seen)); by = k -> -seen[k]), 5)
            p = chances[key]
            @test seen[key] / sims ≈ p atol = 4.5 * sqrt(p * (1 - p) / sims)
        end
    end
end

@testitem "Counts far from the data keep their score" setup = [EverySample] begin
    # Everyone has 50, or 49 or less, from a law with nearly all its mass at 0.
    s = summarised(Poisson(0.01); n = 9)
    @test -2.0e4 < logpdf(s, (q25 = 40.0, median = 50.0, q75 = 60.0)) < -1.0e3
    s = summarised(Poisson(500.0); n = 9)
    @test -2.0e4 < logpdf(s, (q25 = 1.0, median = 2.0, q75 = 4.0)) < -1.0e3
end

# At both ends of the law, against every way to share 9 people out over the
# values below, at and above the quartiles. It only adds, so it keeps its
# digits.
@testitem "Weeks far from the data keep their score" setup = [EverySample] begin
    using CensoredDistributions
    for location in (0.5, 2.5, 6.0)
        weeks = double_interval_censored(
            LogNormal(location, 0.4), Uniform(0.0, 7.0); interval = 7
        )
        at(values) = sum(x -> pdf(weeks, x), values)
        groups = [at(0:7:7), at(14), at(21), at(28), at(35:7:10_500)]
        want = 0.0
        for four in Iterators.product(0:9, 0:9, 0:9, 0:9)
            sum(four) <= 9 || continue
            counts = [four..., 9 - sum(four)]
            upto = cumsum(counts)
            # The 3rd, 5th and 7th of them have 14, 21 and 28.
            agrees = upto[1] < 3 <= upto[2] < 5 <= upto[3] < 7 <= upto[4]
            agrees || continue
            ways = factorial(9) / prod(factorial, counts)
            want += ways * prod(groups .^ counts)
        end
        study = (q25 = 14.0, median = 21.0, q75 = 28.0)
        got = logpdf(summarised(weeks; n = 9), study)
        @test got ≈ log(want) rtol = 1.0e-10
    end
end

@testitem "Counts that a law cannot give score -Inf" setup = [EverySample] begin
    s = summarised(Poisson(3.0); n = 41)
    @test logpdf(s, (; median = -1.0)) == -Inf
    @test logpdf(summarised(Binomial(4, 0.5); n = 9), (; median = 5.0)) == -Inf
    # Equal quartiles are common for counts.
    @test isfinite(logpdf(s, (q25 = 3.0, median = 3.0, q75 = 3.0)))
    law = Poisson(NaN; check_args = false)
    @test isnan(logpdf(summarised(law; n = 41), (; median = 3.0)))
end

@testitem "The score of counts has one type" setup = [EverySample] begin
    table = (q25 = [1.0, missing], median = [2.0, 2.5], q75 = [missing, 4.0])
    for law in (Poisson(3.0), NegativeBinomial(0.8, 0.3))
        s = summarised(law; n = [41, 40])
        @test @inferred(logpdf(s, table)) isa Float64
        @test @inferred(logpdf(summarised(law; n = 41), (; median = 2.0))) isa
            Float64
    end
end

@testitem "Errors on counts say what to write" setup = [EverySample] begin
    halves = DiscreteNonParametric([0.0, 0.5, 1.0], [0.2, 0.3, 0.5])
    @test_throws "change the unit" logpdf(
        summarised(halves; n = 9), (; median = 1.0)
    )
    @test_throws "change the unit" logpdf(
        summarised(halves; n = 9), (; median = 0.5)
    )
    using CensoredDistributions
    half_days = interval_censored(LogNormal(1.4, 0.6), 0.5)
    @test_throws "change the unit" logpdf(
        summarised(half_days; n = 9), (; median = 4.0)
    )
    # Of 41 people the 21st has the median, and of 40 it is between two.
    s = summarised(Poisson(3.0); n = [40, 41])
    @test_throws "study 2, of 41 people, has a `median` of 2.5" logpdf(
        s, (; median = [2.5, 2.5])
    )
    @test_throws "before rounding" logpdf(s, (; median = [2.3, missing]))
    # Of 43 people the q75 is halfway between two, so it ends in a half at most.
    @test_throws "has a `q75` of 7.25" logpdf(
        summarised(Poisson(exp(1.0)); n = 43), (median = 0.0, q75 = 7.25)
    )
    @test isfinite(
        logpdf(summarised(Poisson(exp(1.0)); n = 43), (; q75 = 3.5))
    )
    @test_throws "no lowest value" logpdf(
        summarised(Skellam(2.0, 1.0); n = 9), (; median = 1.0)
    )
    @test_throws "too few people for both a `median` and a `q75`" logpdf(
        summarised(Poisson(2.0); n = 3), (median = 1.0, q75 = 1.0)
    )
end

@testitem "Intervals from counts hold the truth" setup = [EverySample] begin
    using StableRNGs
    rng = StableRNG(2)
    n, prior, grid = [10, 21, 40], LogNormal(1.0, 0.4), 0.4:0.02:10
    prior_score = logpdf.(prior, grid)
    held = count(1:1000) do _
        truth = rand(rng, prior)
        drawn = rand(rng, summarised(Poisson(truth); n))
        quartiles = (; drawn.q25, drawn.median, drawn.q75)
        score = prior_score .+
            [logpdf(summarised(Poisson(m); n), quartiles) for m in grid]
        below = cumsum(exp.(score .- maximum(score)))
        below ./= last(below)
        grid[searchsortedfirst(below, 0.05)] <= truth <=
            grid[searchsortedfirst(below, 0.95)]
    end
    # The standard error is about 0.009.
    @test held / 1000 ≈ 0.9 atol = 0.035
end
