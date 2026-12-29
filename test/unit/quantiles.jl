@testsnippet SmoothLaws begin
    using Distributions, StableRNGs, Statistics
    smooth = (
        LogNormal(1.0, 0.5), Gamma(2.0, 1.5), Normal(3.0, 2.0),
        Weibull(1.5, 3.0), truncated(LogNormal(1.0, 0.5); upper = 9.0),
    )
end

@testitem "On people they match JointOrderStatistics" setup = [SmoothLaws] begin
    sizes = ((5, [2, 3, 4]), (9, [3, 5, 7]), (41, [11, 21, 31]))
    for (n, ranks) in sizes, law in smooth
        x = [2.1, 2.9, 4.2]
        study = (q25 = x[1], median = x[2], q75 = x[3])
        s = summarised(law; n)
        @test logpdf(s, study) ≈ logpdf(JointOrderStatistics(law, n, ranks), x)
        @test logpdf(s, (; study.median)) ≈
            logpdf(JointOrderStatistics(law, n, ranks[2:2]), x[2:2])
        @test logpdf(s, (; study.q25, median = missing, study.q75)) ≈
            logpdf(JointOrderStatistics(law, n, ranks[[1, 3]]), x[[1, 3]])
    end
end

# The shares of the law below, between and above the quantiles are Dirichlet.
@testitem "Between people they follow a Dirichlet" setup = [SmoothLaws] begin
    x = [2.1, 2.9, 4.2]
    for n in (6, 7, 8, 40), law in smooth
        position = 1 .+ (n - 1) .* [0.25, 0.5, 0.75]
        for used in ([1, 2, 3], [2], [1, 3], [3])
            shares = diff([0.0; cdf.(law, x[used]); 1.0])
            gaps = diff([0.0; position[used]; n + 1.0])
            want = logpdf(Dirichlet(gaps), shares) + sum(logpdf.(law, x[used]))
            values = [i in used ? x[i] : missing for i in 1:3]
            study = (q25 = values[1], median = values[2], q75 = values[3])
            @test logpdf(summarised(law; n), study) ≈ want
        end
    end
end

# At the truth the slope of the score is zero on average. Its mean, in units of
# its sd, is how far off many studies put an estimate, in units of the error of
# one study. The nearest person in place of the position gives up to 0.6.
@testitem "Many studies agree on the truth" setup = [SmoothLaws] begin
    using ForwardDiff
    rng = StableRNG(4)
    laws = (
        θ -> Normal(θ[1], exp(θ[2])), θ -> LogNormal(θ[1], exp(θ[2])),
    )
    for law in laws, n in (6, 7, 8, 15, 40)
        slopes = map(1:10_000) do _
            x = rand(rng, summarised(law([0.0, 0.0]); n))
            study = (; x.q25, x.median, x.q75)
            ForwardDiff.gradient(
                θ -> logpdf(summarised(law(θ); n), study), [0.0, 0.0]
            )
        end
        # The standard error of each is 0.01.
        off = mean(slopes) ./ std(slopes)
        @test all(abs.(off) .< 0.15)
    end
end

# Both tails of a law cut on both sides, far from the data, where a difference
# of cdfs loses every digit. The reference is the closed form in high precision.
@testitem "Quantiles of a cut law keep their digits" setup = [SmoothLaws] begin
    using ForwardDiff
    log_factorial(k) = sum(i -> log(big(i)), 1:k; init = big(0.0))
    function reference(scale, lower, upper, x)
        s = big(scale)
        above(t) = exp(-big(t) / s) * (1 + big(t) / s)
        share(a, b) =
            log(above(a) - above(b)) - log(above(lower) - above(upper))
        density = sum(
            t -> log(big(t)) - t / s - 2 * log(s) -
                log(above(lower) - above(upper)), x
        )
        # 41 people, with the quartiles at ranks 11, 21 and 31.
        return density + log_factorial(41) +
            10 * share(lower, x[1]) - log_factorial(10) +
            9 * share(x[1], x[2]) - log_factorial(9) +
            9 * share(x[2], x[3]) - log_factorial(9) +
            10 * share(x[3], upper) - log_factorial(10)
    end
    x = (2.0, 2.9, 4.1)
    study = (q25 = x[1], median = x[2], q75 = x[3])
    for scale in (0.05, 0.1, 0.5, 2.0, 50.0)
        cut(s) = truncated(Gamma(2.0, s); lower = 0.5, upper = 12.0)
        score(s) = logpdf(summarised(cut(s); n = 41), study)
        want(s) = Float64(reference(s, 0.5, 12.0, x))
        @test score(scale) ≈ want(scale) rtol = 1.0e-10
        step = 1.0e-5 * scale
        slope = (want(scale + step) - want(scale - step)) / 2step
        got = ForwardDiff.derivative(score, scale)
        @test got ≈ slope rtol = 1.0e-5 atol = 1.0e-6
    end
end

# Counted from simulated studies, with none of the package's code in the count.
@testitem "Simulated quartiles match the score" setup = [SmoothLaws] begin
    rng = StableRNG(1)
    law, n = Gamma(2.0, 1.5), 9
    low, high = 2.0, 4.0
    drawn = [rand(rng, summarised(law; n)) for _ in 1:100_000]
    share = mean(x -> x.q25 < low && x.q75 > high, drawn)
    # The chance by summing the density over a grid of both quartiles.
    step = 0.05
    chance = sum(
        exp(logpdf(summarised(law; n), (; q25, q75))) * step^2
            for q25 in (step / 2):step:low, q75 in (high + step / 2):step:25
    )
    @test share ≈ chance atol = 0.006
end

@testitem "A table can mix what its studies report" setup = [SmoothLaws] begin
    n = [40, 9, 80, 25]
    table = (
        mean = [3.2, missing, missing, missing],
        sd = [1.7, missing, missing, missing],
        q25 = [missing, 2.0, missing, missing],
        median = [missing, 2.9, 2.7, missing],
        q75 = [missing, 4.1, missing, missing],
    )
    rows = [
        (mean = 3.2, sd = 1.7), (q25 = 2.0, median = 2.9, q75 = 4.1),
        (; median = 2.7), (; median = missing),
    ]
    for law in smooth[1:4]
        want = sum(logpdf(summarised(law; n = n[i]), rows[i]) for i in 1:4)
        @test logpdf(summarised(law; n), table) ≈ want
        @test logpdf(summarised(fill(law, 4); n), table) ≈ want
    end
    # Quantiles need no moments, which this law does not have.
    cut = summarised(smooth[5]; n)
    @test isfinite(logpdf(cut, (; table.q25, table.median, table.q75)))
end

@testitem "Quantiles that cannot be score -Inf" setup = [SmoothLaws] begin
    s = summarised(LogNormal(1.0, 0.5); n = 40)
    @test logpdf(s, (; median = -1.0)) == -Inf
    @test logpdf(s, (q25 = -2.0, q75 = -1.0)) == -Inf
    law = LogNormal(1.0, NaN; check_args = false)
    @test isnan(logpdf(summarised(law; n = 40), (; median = 2.0)))
    @test isnan(logpdf(summarised(law; n = 40), (q25 = 1.0, q75 = 2.0)))
end

@testitem "Errors on quantiles say what to write" setup = [SmoothLaws] begin
    s = summarised(LogNormal(1.0, 0.5); n = 40)
    @test_throws "score one kind" logpdf(s, (mean = 3.0, median = 2.5))
    @test_throws "score one kind" logpdf(s, (sd = 3.0, q75 = 2.5))
    @test_throws "study 2, of 80 people, has a mean" logpdf(
        summarised(LogNormal(1.0, 0.5); n = [40, 80]),
        (mean = [3.0, 2.9], median = [missing, 2.5])
    )
    @test_throws "study 2, of 4 people, has too few people" logpdf(
        summarised(LogNormal(1.0, 0.5); n = [40, 4]),
        (q25 = [2.0, 2.0], median = [2.5, 2.5])
    )
    @test_throws "`median` below its `q25`" logpdf(s, (q25 = 3.0, median = 2.0))
    @test_throws "whole days" logpdf(s, (q25 = 3.0, median = 3.0))
    @test_throws "study has the same `q25` and `median`" logpdf(
        s, (q25 = 0.0, median = 0.0, q75 = 2.0)
    )
    # Some backends prepare a gradient with the data set to zero.
    @test logpdf(s, (q25 = 0.0, median = 0.0, q75 = 0.0)) == -Inf
    # With 5 people nobody is between the two.
    @test isfinite(
        logpdf(
            summarised(LogNormal(1.0, 0.5); n = 5), (q25 = 3.0, median = 3.0)
        )
    )
end

# The truth is drawn from the prior, so 90% intervals hold it 90% of the time.
@testitem "Intervals from quartiles hold the truth" setup = [SmoothLaws] begin
    rng = StableRNG(2)
    n, prior = [15, 41, 80], LogNormal(-0.7, 0.4)
    grid = 0.05:0.005:3
    prior_score = logpdf.(prior, grid)
    held = count(1:2000) do _
        truth = rand(rng, prior)
        drawn = rand(rng, summarised(LogNormal(1.0, truth); n))
        quartiles = (; drawn.q25, drawn.median, drawn.q75)
        score = prior_score .+ [
            logpdf(summarised(LogNormal(1.0, σ); n), quartiles) for σ in grid
        ]
        below = cumsum(exp.(score .- maximum(score)))
        below ./= last(below)
        grid[searchsortedfirst(below, 0.05)] <= truth <=
            grid[searchsortedfirst(below, 0.95)]
    end
    # The standard error is about 0.007.
    @test held / 2000 ≈ 0.9 atol = 0.025
end
