@doc raw"""
Draw what each study reports: its mean, sd, median and quartiles.

It draws a value for each person from the law and summarises them, so it makes no use of a normal approximation.
Quantiles are those of `quantile` in Statistics, which is also the default in R.

# Arguments
- `rng`: the random number generator, or none for the default.
- `s`: from [`summarised`](@ref).

# Returns
A named tuple of `mean`, `sd`, `median`, `q25` and `q75`.
For a table of studies, each is a vector with a value for each study.

# Examples

```jldoctest
julia> using SummarisedDistributions, Distributions, Random

julia> studies = summarised(Poisson(2.0); n = [40, 80, 20]);

julia> drawn = rand(Xoshiro(1), studies);

julia> keys(drawn)
(:mean, :sd, :median, :q25, :q75)

julia> length(drawn.mean)
3
```

# See also
- `logpdf(s, study)`: score what was reported.
"""
rand(rng::AbstractRNG, s::Summarised) = _draw(rng, s.law, s.n)
rand(s::Summarised) = rand(default_rng(), s)

function _draw(rng, law::UnivariateDistribution, n::Integer)
    people = sort!(rand(rng, law, n))
    return (;
        mean = mean(people), sd = std(people),
        median = quantile(people, 0.5; sorted = true),
        q25 = quantile(people, 0.25; sorted = true),
        q75 = quantile(people, 0.75; sorted = true),
    )
end
function _draw(rng, law, n::AbstractVector)
    studies = [_draw(rng, _law(law, i), n[i]) for i in eachindex(n)]
    return (;
        mean = map(study -> study.mean, studies),
        sd = map(study -> study.sd, studies),
        median = map(study -> study.median, studies),
        q25 = map(study -> study.q25, studies),
        q75 = map(study -> study.q75, studies),
    )
end

_law(law::UnivariateDistribution, i) = law
_law(laws::AbstractVector, i) = laws[i]
