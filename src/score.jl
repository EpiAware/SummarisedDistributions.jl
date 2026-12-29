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

A median and quartiles need no large ``n``.
Each is a quantile at ``p``, at position ``1 + (n - 1)p`` with the values in order.
That is the default in Julia and in R, and other software can differ for a small ``n``.

For a law on whole numbers, such as a count or a delay recorded in days, weeks or months, the score is the exact log chance of what was reported.
Where the position is between two people, every pair of values that gives the reported one counts.

For other laws, the score is the density of the quantiles at those positions.
It is that of `JointOrderStatistics` from Distributions.jl where each is the value of a person, and the same formula at a position between two.
In simulations of 6 to 40 people, estimates from many studies were off by at most a tenth of the error of one study.

A mean and sd cannot be scored with quantiles from the same study, as they are not independent.
Give the ones that say most about the law, and `missing` for the others.
Quantiles are the only option for a law without a mean and variance in Distributions.jl, such as a truncated log normal, gamma, Weibull, negative binomial or Poisson.

The spread of a log normal is hard to learn from a mean and an sd unless thousands of people are behind them.
A few long values set its sd, so a much wider law can give the same one.
Give the spread a prior, or use quantiles.
With fewer than 100 people, expect intervals for it that are somewhat too narrow.

The mean and sd are scored as in the [epidist](https://epidist.epinowcast.org/) R package, by Adam Howes, Sang Woo Park and Sam Abbott, with Sebastian Funk.

# Arguments
- `s`: from [`summarised`](@ref).
- `study`: what was reported, by name, such as `(mean = 3.2, sd = 1.7)`.
  Other names are ignored, such as `n` or `author`, and so is a value of `missing`.
  A common name for one of the five, such as `std` or `Q1`, stops with an error if the right one is not there.
  For a table of studies, give a vector for each name, as a named tuple or a data frame.

# Returns
The log density, summed over the studies.

It is `-Inf` for a value that the law cannot give at these parameters.
It is also `-Inf` for a law with no spread, and for one without a finite moment that the score needs, such as the sd of a `TDist(3)`.
The gradient can be NaN there.
A value that no parameters could give is an error that names the study, such as a median of 2.3 from whole numbers, or two equal quartiles from a law that is not on whole numbers.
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

julia> quartiles = (q25 = 1.6, median = 2.5, q75 = 4.1);

julia> logpdf(summarised(law; n = 41), quartiles) ≈
           logpdf(JointOrderStatistics(law, 41, [11, 21, 31]), [1.6, 2.5, 4.1])
true
```

For whole numbers it is a chance.
Of 3 people with values of 0 or 1, the median is 1 if 2 or 3 of them have a 1.

```jldoctest
julia> using SummarisedDistributions, Distributions

julia> chance = exp(logpdf(summarised(Bernoulli(0.4); n = 3), (; median = 1)));

julia> chance ≈ 3 * 0.4^2 * 0.6 + 0.4^3
true
```

# See also
- [`summarised`](@ref): build `s`, and what it assumes.
"""
function logpdf(s::Summarised, study)
    _check_names(study)
    values = map(name -> _reported(s.n, study, name), _NAMES)
    _check_reported(s.law, s.n, values...)
    return _score(s.law, _each(s.n), values...)
end

const _NAMES = (:mean, :sd, :q25, :median, :q75)

# One study is scored as a table with one row.
_each(n::Integer) = (n,)
_each(n::AbstractVector) = n

# What papers and other software call these, with the name to use here.
const _OTHER_NAMES = Dict(
    other => name for (name, others) in (
            :mean => (:Mean, :MEAN, :average, :avg, :mu),
            :sd => (
                :Sd, :SD, :std, :Std, :STD, :stdev, :stddev, :std_dev,
                :standard_deviation,
            ),
            :q25 => (:Q25, :q1, :Q1, :p25, :lower_quartile),
            :median => (:Median, :MEDIAN, :med, :q50, :Q50, :q2, :Q2),
            :q75 => (:Q75, :q3, :Q3, :p75, :upper_quartile),
        ) for other in others
)

# The first such name with the right one missing, or `nothing`.
function _find_misnamed(names)
    for other in names
        name = get(_OTHER_NAMES, other, nothing)
        name === nothing || name in names || return other => name
    end
    return nothing
end
_misnamed(study) = _find_misnamed(propertynames(study))
# The names of a named tuple are known when compiling, so the search is free.
@generated function _misnamed(::NamedTuple{names}) where {names}
    return QuoteNode(_find_misnamed(names))
end

function _check_names(study)
    misnamed = _misnamed(study)
    misnamed === nothing || _throw_other_name(misnamed...)
    any(name -> hasproperty(study, name), _NAMES) || throw(
        ArgumentError(
            "nothing to score: name what was reported `mean`, `sd`, " *
                "`median`, `q25` or `q75`, such as `(mean = 3.2, sd = 1.7)`; " *
                "got a $(typeof(study))"
        )
    )
    return nothing
end

@noinline function _throw_other_name(other, name)
    throw(
        ArgumentError(
            "`$other` would not be scored; call it `$name`, or leave it out " *
                "if it is something else"
        )
    )
end

@doc raw"""
Stop at a study that cannot be scored whatever the parameters are, and say which it is.
"""
function _check_reported(laws, n, means, sds, q25s, medians, q75s)
    for i in eachindex(_each(n))
        sd = _at(sds, i)
        !ismissing(sd) && sd < 0 && _throw_negative_sd(n, i, sd)
        quantiles = (
            _or_nan(_at(q25s, i)), _or_nan(_at(medians, i)),
            _or_nan(_at(q75s, i)),
        )
        all(isnan, quantiles) && continue
        ismissing(_at(means, i)) && ismissing(sd) || _throw_both_kinds(n, i)
        _check_quantiles(_law(laws, i), n, i, quantiles)
    end
    return nothing
end

# Neighbouring quantiles need people of their own, and in order.
function _check_quantiles(law, n, i, quantiles)
    people, whole = _each(n)[i], law isa DiscreteUnivariateDistribution
    # Only a record of zeros is let through to score `-Inf`: no study reports
    # one, but some backends prepare a gradient with the data set to zero.
    blank = all(value -> isnan(value) || iszero(value), quantiles)
    last, last_value = 0, -Inf
    for (quarter, value) in enumerate(quantiles)
        isnan(value) && continue
        # Four times the number of people between the first and this one.
        steps = (people - 1) * quarter
        whole && !_can_be_whole(steps, value) &&
            _throw_not_a_quantile(n, i, _QUANTILES[quarter], value)
        if last > 0
            before = (people - 1) * last
            shared = whole ? fld(steps, 4) == fld(before, 4) :
                steps - before < 4
            names = (_QUANTILES[last], _QUANTILES[quarter])
            shared && _throw_too_few(n, i, names...)
            value < last_value && _throw_not_in_order(n, i, names...)
            !whole && !blank && value == last_value &&
                steps - before > 4 && _throw_equal(n, i, names...)
        end
        last, last_value = quarter, value
    end
    return nothing
end

const _QUANTILES = (:q25, :median, :q75)

# On a person a quantile is whole, halfway between two it can end in a half, and
# at any other position in a quarter.
_can_be_whole(steps, value) = isinteger(4 * value / gcd(steps, 4))

_study_name(::Integer, i) = "the study"
_study_name(n::AbstractVector, i) = "study $i, of $(n[i]) people,"

@noinline function _throw_negative_sd(n, i, sd)
    throw(ArgumentError("$(_study_name(n, i)) has an sd of $sd, below zero"))
end
@noinline function _throw_both_kinds(n, i)
    throw(
        ArgumentError(
            "$(_study_name(n, i)) has a mean or sd and a median or " *
                "quartile, which cannot be scored together; score one kind, " *
                "such as `(; study.mean, study.sd)` or " *
                "`(; study.q25, study.median, study.q75)`"
        )
    )
end
@noinline function _throw_not_a_quantile(n, i, name, value)
    throw(
        ArgumentError(
            "$(_study_name(n, i)) has a `$name` of $value, which that many " *
                "people with whole numbers cannot give. If it was rounded, " *
                "give the value before rounding. If people can have other " *
                "values, such as half days, change the unit so that they " *
                "are whole"
        )
    )
end
@noinline function _throw_too_few(n, i, first, second)
    throw(
        ArgumentError(
            "$(_study_name(n, i)) has too few people for both a `$first` " *
                "and a `$second`, as they come from the same person; make " *
                "one of them `missing`"
        )
    )
end
@noinline function _throw_not_in_order(n, i, first, second)
    throw(
        ArgumentError(
            "$(_study_name(n, i)) has a `$second` below its `$first`"
        )
    )
end
@noinline function _throw_equal(n, i, first, second)
    throw(
        ArgumentError(
            "$(_study_name(n, i)) has the same `$first` and `$second`, which " *
                "needs people with the same value; use a law on whole " *
                "numbers, such as a delay in whole days"
        )
    )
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

function _score(law::UnivariateDistribution, n, values::Vararg{Any, 5})
    return _again_on_replay(_table, law, n, values...)
end

# The moments and the choice between a finite score and `-Inf` are worked out in
# one call, which a compiled ReverseDiff tape makes again on every replay. A law
# held in plain bits is not on a tape, and is faster to differentiate directly.
function _again_on_replay(f::F, law, n, values::Vararg{Any, 5}) where {F}
    isbits(law) && return f(law, n, values...)
    return forward_differentiated(
        f, law, Constant(n), map(Constant, values)...
    )
end

# A plain loop, as strict Enzyme rejects a closure that holds the laws, which
# are fitted, next to the data.
function _score(laws::AbstractVector, n, values::Vararg{Any, 5})
    total = _score_row(laws, n, 1, values...)
    for i in 2:length(laws)
        total += _score_row(laws, n, i, values...)
    end
    return total
end
function _score_row(laws, n, i, means, sds, q25s, medians, q75s)
    return _again_on_replay(
        _row, laws[i], n[i], _at(means, i), _at(sds, i), _at(q25s, i),
        _at(medians, i), _at(q75s, i)
    )
end

# One law for all of the studies. Its moments are worked out once, and only if a
# study needs them, as some laws do not have them.
function _table(law, n, means, sds, q25s, medians, q75s)
    total = _nothing_scored(law)
    if !(_all_missing(means) && _all_missing(sds))
        total += _moments_total(law, n, means, sds)
    end
    if !(_all_missing(q25s) && _all_missing(medians) && _all_missing(q75s))
        for i in eachindex(n)
            total += _quantiles(
                law, n[i], _at(q25s, i), _at(medians, i), _at(q75s, i)
            )
        end
    end
    return total
end

function _row(law, n, mean, sd, q25, median, q75)
    ismissing(mean) && ismissing(sd) &&
        return _quantiles(law, n, q25, median, q75)
    return _moments(law, n, mean, sd)
end

_nothing_scored(law) = zero(float(safe_partype(law)))

_at(::Nothing, i) = missing
_at(values, i) = values[i]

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
