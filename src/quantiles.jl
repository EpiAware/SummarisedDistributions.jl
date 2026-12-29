# The median and quartiles of laws that are not on whole numbers, scored at
# their positions among the people in order.

@doc raw"""
The score of the quantiles that one study reports, for a law that is not on whole numbers.

The quantile at ``p`` is at position ``h = 1 + (n - 1)p``, with the values in order.
With ``x_j`` the quantile at position ``h_j``, and ``h_0 = 0``, the score is the log of

```math
\Gamma(n + 1) \prod_j f(x_j) \prod_j \frac{\left(F(x_j) - F(x_{j-1})\right)^{h_j - h_{j-1} - 1}}{\Gamma(h_j - h_{j-1})},
```

where the second product also has the people above the last quantile.
Where each position is that of a person, this is the density of `JointOrderStatistics`.
Between two people it is the same formula at the position itself.
Taking the nearest person puts estimates off in the same direction for every study of the same size, and pooling studies does not average that out.
"""
function _quantiles(
        law::ContinuousUnivariateDistribution, n, q25, median, q75
    )
    # Written out, and not a call to `JointOrderStatistics`, for two reasons
    # besides the positions between people. Strict Enzyme rejects that call, as
    # it puts data next to the fitted law. And for a law cut on both sides, far
    # from the data, it loses digits or gives `Inf`.
    none = _nothing_scored(law)
    start = (none + loggamma(n + 1), 0.0, 0.0, none)
    first = _add_quantile(law, n, 0.25, q25, start...)
    second = _add_quantile(law, n, 0.5, median, first...)
    total, position, last, _ = _add_quantile(law, n, 0.75, q75, second...)
    position == 0 && return none
    if position < n
        total += _between(n - position, logccdf_ad_safe(law, last))
    end
    return isfinite(total) ? total : _no_score(law, none)
end

# Add the quantile at `p`, and the people between it and the last one, which is
# at `position` with the value `last` and the log cdf `below`.
function _add_quantile(law, n, p, value, total, position, last, below)
    ismissing(value) && return total, position, last, below
    here, x = 1 + (n - 1) * p, Float64(value)
    people = here - position - 1
    people >= 0 || _throw_same_person(n)
    upto = logcdf_ad_safe(law, x)
    if position > 0 && x < last
        total = oftype(total, -Inf)
    elseif people > 0
        mass = position == 0 ? upto : _log_interval(law, last, x, below, upto)
        total += _between(people, mass)
    end
    return total + logpdf_ad_safe(law, x), here, x, upto
end

# The log mass between two values with log cdfs `below` and `upto`, from the
# tail that has not rounded to one.
function _log_interval(law, from, to, below, upto)
    larger, smaller = below < -log(2) ? (upto, below) :
        (logccdf_ad_safe(law, from), logccdf_ad_safe(law, to))
    return larger + log(-expm1(smaller - larger))
end

_between(people, mass) = people * mass - loggamma(people + 1)

@noinline function _throw_same_person(n)
    throw(
        ArgumentError(
            "two of the quantiles of $n people come from the same " *
                "person; score one of them and leave the others `missing`"
        )
    )
end
