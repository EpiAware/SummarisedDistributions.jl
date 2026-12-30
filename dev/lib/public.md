# Public API — SummarisedDistributions.jl

The law of what a published study reports, such as a mean and a standard
deviation from `n` people, built from Distributions.jl objects.

# Examples

```julia
using SummarisedDistributions, Distributions
studies = summarised(LogNormal(1.0, 0.5); n = [40, 80])
logpdf(studies, (mean = [3.2, 2.9], sd = [1.7, missing]))
```

## `Summarised`

What one study, or each study in a table, reports about a law, as [`summarised`](@ref) gives it.

# Fields
- `law`: the law of one person's value, or a vector with a law for each study.
- `n`: the number of people, or a vector with a number for each study.

# Examples

```jldoctest
julia> using SummarisedDistributions, Distributions

julia> summarised(Poisson(2.0); n = 40).n
40
```

## `summarised`

Give the law of what a study of `n` people reports, when each person's value follows `law`.

Use it to estimate `law` from published summaries, such as the mean and standard deviation, or the median and quartiles, of an incubation period.
It assumes that:

- the `n` people are independent, and all follow `law`.
- `n` is the number behind the reported summary, and not the size of the whole study.
- the sd is the one that divides by `n - 1`, and not a standard error.

`logpdf` scores what was reported and `rand` draws it.

# Arguments
- `law`: a univariate distribution from Distributions.jl or a package that builds on it.
  For a table where studies differ, give a vector with a law for each study.

# Keyword Arguments
- `n`: the number of people in the study, at least 2.
  For a table of studies, give a vector with a number for each study.

# Returns
A [`SummarisedDistributions.Summarised`](@ref).

# Examples

One study of 40 people reports a mean of 3.2 and an sd of 1.7.

```jldoctest
julia> using SummarisedDistributions, Distributions

julia> study = summarised(LogNormal(1.0, 0.5); n = 40)
summarised(LogNormal(1.0, 0.5); n = 40): 1 study, 40 people

julia> round(logpdf(study, (mean = 3.2, sd = 1.7)); digits = 3)
0.64
```

Two studies share the law, and the second gives no sd.

```jldoctest
julia> using SummarisedDistributions, Distributions

julia> studies = summarised(LogNormal(1.0, 0.5); n = [40, 80])
summarised(LogNormal(1.0, 0.5); n = [40, 80]): 2 studies, 120 people

julia> table = (mean = [3.2, 2.9], sd = [1.7, missing]);

julia> round(logpdf(studies, table); digits = 3)
0.934
```

# See also
- `logpdf(s, study)`: score what was reported.
- `rand(rng, s)`: draw what each study reports.
