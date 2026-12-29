@doc raw"""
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
"""
struct Summarised{L, N}
    "The law of one person's value, or a vector with a law for each study."
    law::L
    "The number of people, or a vector with a number for each study."
    n::N

    global function _summarised(law::L, n::N) where {L, N}
        return new{L, N}(law, n)
    end
end

@doc raw"""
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
"""
function summarised(law::UnivariateDistribution; n)
    _check_people(n)
    return _summarised(law, n)
end
function summarised(laws::AbstractVector{<:UnivariateDistribution}; n)
    n isa AbstractVector || throw(
        ArgumentError(
            "with a law for each study, give `n` a number of people for " *
                "each too, such as `n = $(fill(40, length(laws)))`; got " *
                "`n = $(repr(n))`"
        )
    )
    _check_people(n)
    length(laws) == length(n) || throw(
        DimensionMismatch(
            "give a law and a number of people for each study; got " *
                "$(length(laws)) laws and $(length(n)) numbers"
        )
    )
    return _summarised(laws, n)
end
function summarised(law; n = nothing)
    throw(
        ArgumentError(
            "give the law of one person's value, such as " *
                "`summarised(LogNormal(1.0, 0.5); n = 40)`, or a vector " *
                "of them; got a $(typeof(law))"
        )
    )
end

@doc raw"""
Stop unless every number of people is a whole number of at least 2.
"""
function _check_people(n::Integer)
    n >= 2 || throw(
        ArgumentError(
            "a summary needs at least 2 people; got $n. For one person, " *
                "score their value with `logpdf(law, value)`"
        )
    )
    return nothing
end
function _check_people(n::AbstractVector{<:Integer})
    isempty(n) && throw(ArgumentError("`n` has no studies in it"))
    foreach(_check_people, n)
    return nothing
end
function _check_people(n)
    throw(
        ArgumentError(
            "`n` is the number of people, such as `n = 40`, or a vector " *
                "with a whole number for each study, such as " *
                "`n = [40, 80]`; got $(repr(n))"
        )
    )
end

function Base.show(io::IO, s::Summarised)
    print(io, "summarised(")
    _show_some(io, s.law)
    print(io, "; n = ")
    _show_some(io, s.n)
    studies = length(s.n)
    return print(
        io, "): ", studies, studies == 1 ? " study, " : " studies, ",
        sum(s.n), " people"
    )
end

# The first few of a vector, so that a long table prints on one line.
_show_some(io::IO, x) = print(io, x)
function _show_some(io::IO, xs::AbstractVector)
    print(io, "[")
    join(io, first(xs, 3), ", ")
    length(xs) > 3 && print(io, ", …")
    return print(io, "]")
end
