# The median and quartiles, scored as the values of people at given ranks.

@doc raw"""
The score of the quantiles that one study reports, for a law that is not on whole numbers.

It is the density of `JointOrderStatistics`, written out so that nothing is allocated and strict Enzyme meets no array of data next to the law.
With ``x_j`` the value of the person at rank ``r_j``, it is

```math
n! \prod_j f(x_j) \prod_j \frac{\left(F(x_j) - F(x_{j-1})\right)^{r_j - r_{j-1} - 1}}{(r_j - r_{j-1} - 1)!},
```

where the second product also has the people below the first quantile and above the last.
"""
function _quantiles(
        law::ContinuousUnivariateDistribution, n, q25, median, q75
    )
    none = _nothing_scored(law)
    start = (none + loggamma(n + 1), 0, 0.0, none)
    first = _add_person(law, n, 0.25, q25, start...)
    second = _add_person(law, n, 0.5, median, first...)
    total, rank, last, _ = _add_person(law, n, 0.75, q75, second...)
    rank == 0 && return none
    rank < n && (total += _between(n - rank, logccdf_ad_safe(law, last)))
    return isfinite(total) ? total : _no_score(law, none)
end

# Add the person whose value is the quantile at `p`, and those between them and
# the last one, at `rank` with the value `last` and the log cdf `below`.
function _add_person(law, n, p, value, total, rank, last, below)
    ismissing(value) && return total, rank, last, below
    person, x = _nearest_person(n, p), Float64(value)
    person > rank || _throw_same_person(n)
    upto = logcdf_ad_safe(law, x)
    people = person - rank - 1
    if rank > 0 && x < last
        total = oftype(total, -Inf)
    elseif people > 0
        mass = rank == 0 ? upto : _log_interval(law, last, x, below, upto)
        total += _between(people, mass)
    end
    return total + logpdf_ad_safe(law, x), person, x, upto
end

# The log mass between two values with log cdfs `below` and `upto`, from the
# tail that has not rounded to one.
function _log_interval(law, from, to, below, upto)
    larger, smaller = below < -log(2) ? (upto, below) :
        (logccdf_ad_safe(law, from), logccdf_ad_safe(law, to))
    return larger + log(-expm1(smaller - larger))
end

_between(people, mass) = people * mass - loggamma(people + 1)

function _quantiles(law, n, q25, median, q75)
    ismissing(q25) && ismissing(median) && ismissing(q75) &&
        return _nothing_scored(law)
    throw(
        ArgumentError(
            "a median or quartile can only be scored for a law that is not " *
                "on whole numbers, and a $(nameof(typeof(law))) is; score " *
                "the mean and sd, with `(; study.mean, study.sd)`"
        )
    )
end

_nearest_person(n, p) = round(Int, 1 + (n - 1) * p)

@noinline function _throw_same_person(n)
    throw(
        ArgumentError(
            "two of the quantiles of $n people are the value of the same " *
                "person; score one of them and leave the others `missing`"
        )
    )
end
