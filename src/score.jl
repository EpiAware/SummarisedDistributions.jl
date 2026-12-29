@doc raw"""
Score what a study, or each study in a table, reports.

With ``\mu``, ``\sigma``, ``\gamma`` and ``k`` the mean, sd, skewness and kurtosis of the law (``k = 3`` for a normal), a study of ``n`` people reports

```math
\begin{aligned}
\text{mean} &\sim \operatorname{Normal}\left(\mu,\; \frac{\sigma}{\sqrt{n}}\right), \\
\text{sd} &\sim \operatorname{Normal}\left(\sigma,\; \sigma \sqrt{\frac{q}{4n}}\right),
\quad q = k - \frac{n - 3}{n - 1}.
\end{aligned}
```

The two are jointly normal with correlation ``\gamma / \sqrt{q}``, as a skewed law gives a high mean and a high sd together.
These hold for large ``n``, and need a larger ``n`` the more skewed the law is.

The spread of a log normal is hard to learn from a mean and an sd unless thousands of people are behind them.
A few long values set its sd, so a much wider law can give the same one.
Give the spread a prior.
With fewer than 100 people, expect intervals for it that are somewhat too narrow.

The mean and sd are scored as in the [epidist](https://epidist.epinowcast.org/) R package, by Adam Howes, Sang Woo Park and Sam Abbott, with Sebastian Funk.

# Arguments
- `s`: from [`summarised`](@ref).
- `study`: what was reported, by name, such as `(mean = 3.2, sd = 1.7)`.
  Names other than `mean`, `sd`, `median`, `q25` and `q75` are ignored, and so is a value of `missing`.
  For a table of studies, give a vector for each name, as a named tuple or a data frame.

# Returns
The log density, summed over the studies.

It is `-Inf` for a mean that the law cannot give and for an sd below zero.
It is also `-Inf` for a law with no spread, and for one without a finite moment that the score needs, such as the sd of a `TDist(3)`.
A parameter that is NaN gives NaN.

# Examples

```jldoctest
julia> using SummarisedDistributions, Distributions

julia> law = Gamma(2.0, 1.5);

julia> logpdf(summarised(law; n = 40), (; mean = 3.2)) ≈
           logpdf(Normal(mean(law), std(law) / sqrt(40)), 3.2)
true

julia> logpdf(summarised(law; n = 40), (; mean = -1.0))
-Inf
```

# See also
- [`summarised`](@ref): build `s`, and what it assumes.
"""
function logpdf(s::Summarised, study)
    _check_names(study)
    means = _reported(s.n, study, :mean)
    sds = _reported(s.n, study, :sd)
    return _score(s.law, _each(s.n), means, sds)
end

const _NAMES = (:mean, :sd, :median, :q25, :q75)

# One study is scored as a table with one row.
_each(n::Integer) = (n,)
_each(n::AbstractVector) = n

function _check_names(study)
    any(name -> hasproperty(study, name), _NAMES) || throw(
        ArgumentError(
            "nothing to score: name what was reported `mean` or `sd`, " *
                "such as `(mean = 3.2, sd = 1.7)`; got a $(typeof(study))"
        )
    )
    for name in (:median, :q25, :q75)
        hasproperty(study, name) || continue
        value = getproperty(study, name)
        _all_missing(value) || throw(
            ArgumentError(
                "only a mean and an sd can be scored, and this has a " *
                    "`$name`; score `(; study.mean, study.sd)`"
            )
        )
    end
    return nothing
end

_all_missing(::Nothing) = true
_all_missing(value) = ismissing(value)
function _all_missing(values::Union{Tuple, AbstractVector})
    for value in values
        ismissing(value) || return false
    end
    return true
end

@doc raw"""
The values reported under `name`, one for each study, or `nothing` where there are none.
"""
function _reported(n, study, name)
    hasproperty(study, name) || return nothing
    values = getproperty(study, name)
    _check_values(n, values, name)
    return _each_value(values)
end

_each_value(value) = (value,)
_each_value(values::AbstractVector) = values

_check_values(::Integer, value::Union{Missing, Real}, name) =
    _check_value(value, name)
function _check_values(::Integer, value, name)
    throw(
        ArgumentError(
            "one study reports one `$name`; for a table, give a number " *
                "of people for each study, such as `n = [40, 80]`"
        )
    )
end
function _check_values(n::AbstractVector, values::AbstractVector, name)
    length(values) == length(n) || throw(
        DimensionMismatch(
            "`n` has $(length(n)) studies and `$name` has " *
                "$(length(values)); use `missing` for a study without one"
        )
    )
    for value in values
        _check_value(value, name)
    end
    return nothing
end
function _check_values(::AbstractVector, value, name)
    throw(
        ArgumentError(
            "for a table, give a `$name` for each study, such as " *
                "`$name = [3.2, missing]`; got $(repr(value))"
        )
    )
end

function _check_value(value, name)
    ismissing(value) || !isnan(value) || throw(
        ArgumentError("a `$name` is NaN; use `missing` for one not reported")
    )
    return nothing
end

function _score(law::UnivariateDistribution, n, means, sds)
    return _again_on_replay(_table, law, n, means, sds)
end

# The moments and the choice between a finite score and `-Inf` are worked out in
# one call, which a compiled ReverseDiff tape makes again on every replay. A law
# held in plain bits is not on a tape, and is faster to differentiate directly.
function _again_on_replay(f::F, law, n, means, sds) where {F}
    isbits(law) && return f(law, n, means, sds)
    return forward_differentiated(
        f, law, Constant(n), Constant(means), Constant(sds)
    )
end

# A plain loop, as strict Enzyme rejects a closure that holds the laws, which
# are fitted, next to the data.
function _score(laws::AbstractVector, n, means, sds)
    total = _score_row(laws, n, means, sds, 1)
    for i in 2:length(laws)
        total += _score_row(laws, n, means, sds, i)
    end
    return total
end
function _score_row(laws, n, means, sds, i)
    return _again_on_replay(_row, laws[i], n[i], _at(means, i), _at(sds, i))
end

# One law for all of the studies, whose moments are worked out once. Those for
# the sd are left out when no study has one, as some laws do not have them.
function _table(law, n, means, sds)
    # The shape comes first, as its error is the clearer one.
    _all_missing(sds) &&
        return _total(law, _location(law), nothing, n, means, nothing)
    shape = _shape(law)
    return _total(law, _location(law), shape, n, means, sds)
end

function _row(law, n, mean, sd)
    ismissing(sd) && return _study(law, _location(law), nothing, n, mean, sd)
    shape = _shape(law)
    return _study(law, _location(law), shape, n, mean, sd)
end

function _total(law, location, shape, n, means, sds)
    total = zero(location.sd)
    for i in eachindex(n)
        total += _study(law, location, shape, n[i], _at(means, i), _at(sds, i))
    end
    return total
end

_at(::Nothing, i) = missing
_at(values, i) = values[i]

_location(law) = (; mean = mean(law), sd = sqrt(var(law)))

function _shape(law)
    return (;
        skewness = _moment(skewness, law),
        kurtosis = 3 + _moment(kurtosis, law),
    )
end

function _moment(moment::F, law::L) where {F, L}
    hasmethod(moment, Tuple{L}) || throw(
        ArgumentError(
            "an sd is scored from the skewness and kurtosis of the law, " *
                "and a $(nameof(L)) has no `$(nameof(moment))`; score the " *
                "mean alone, with `(; study.mean)`"
        )
    )
    return moment(law)
end

@doc raw"""
The score of one study, as that of the mean times that of the sd given the mean.

With ``u = \sqrt{n}\,(\text{mean} - \mu) / \sigma`` and ``w = 2\sqrt{n}\,(\text{sd} - \sigma) / \sigma``, the joint normal is ``u \sim \operatorname{Normal}(0, 1)`` and ``w \mid u \sim \operatorname{Normal}(\gamma u, \sqrt{q - \gamma^2})``.
Without a mean, ``w \sim \operatorname{Normal}(0, \sqrt{q})``.
"""
function _study(law, location, shape, n, reported_mean, reported_sd)
    (; mean, sd) = location
    none = zero(sd)
    root = sqrt(n)
    # The score is `-squares / 2 - log(scale)`, which takes one logarithm.
    u, squares, scale = none, none, one(sd)
    if !ismissing(reported_mean)
        _can_be(law, reported_mean) || return _no_score(law, none)
        u = root * (reported_mean - mean) / sd
        squares += u^2
        scale *= sd * _ROOT_2PI / root
    end
    if !ismissing(reported_sd)
        reported_sd >= 0 || return _no_score(law, none)
        w = 2 * root * (reported_sd - sd) / sd
        q = shape.kurtosis - (n - 3) / (n - 1)
        given, variance = ismissing(reported_mean) ? (zero(u), q) :
            (shape.skewness * u, q - shape.skewness^2)
        variance > 0 || return _no_score(law, none)
        squares += (w - given)^2 / variance
        scale *= sd * sqrt(variance) * _ROOT_2PI / (2 * root)
    end
    total = -squares / 2 - log(scale)
    return isfinite(total) ? total : _no_score(law, none)
end

# Where there is no finite score. A moment can be infinite or undefined at good
# parameters, which scores `-Inf`, but NaN parameters are an error in the model
# and are passed on.
_no_score(law, none) = _has_nan(law) ? none * NaN : oftype(none, -Inf)

_has_nan(x::Real) = isnan(x)
_has_nan(xs::AbstractArray) = any(_has_nan, xs)
_has_nan(law::UnivariateDistribution) = _has_nan(params(law))
_has_nan(::Tuple{}) = false
_has_nan(xs::Tuple) = _has_nan(first(xs)) || _has_nan(Base.tail(xs))
_has_nan(x) = false

const _ROOT_2PI = sqrt(2π)

# The ends of some laws are a whole number or `Inf`, so they are only compared.
_can_be(law, value) = minimum(law) <= value <= maximum(law)
