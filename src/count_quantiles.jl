# The median and quartiles of laws on whole numbers, where people share values.

# A quantile that is the value of person `rank`, or lies `quarters / 4` of the
# way from them to the next one. `fourfold` is four times the reported value.
struct _Reported
    rank::Int
    quarters::Int
    fourfold::Int
end

@doc raw"""
The log chance of the quantiles that one study reports, for a law on whole numbers.

It goes up through the values a person can have, and keeps the log chance of each number of people so far.
At each value some more people are added, in any number that agrees with what was reported.
A quantile between two people can come from several pairs of values, such as a median of 3 from 3 and 3 or from 2 and 4, and all of them count.

A gradient goes forward through it with the law, as strict Enzyme cannot go back.
"""
function _quantiles(
        law::DiscreteUnivariateDistribution, n, q25, median, q75
    )
    none = _nothing_scored(law)
    ismissing(q25) && ismissing(median) && ismissing(q75) && return none
    return forward_differentiated(
        _count_quantiles, law, Constant(n), Constant(_or_nan(q25)),
        Constant(_or_nan(median)), Constant(_or_nan(q75))
    )
end

# NaN for one not reported, so that the score has one type whichever are given.
_or_nan(x) = ismissing(x) ? NaN : Float64(x)

function _count_quantiles(law, n, q25, median, q75)
    lowest = _lowest(law)
    # The number type of a score, which `partype` does not give for a law that
    # holds a chance for each value.
    none = zero(logpdf_ad_safe(law, lowest))
    reported = _Reported[]
    for (quarter, value) in ((1, q25), (2, median), (3, q75))
        isnan(value) && continue
        rank, quarters = fldmod((n - 1) * quarter, 4)
        push!(reported, _Reported(rank + 1, quarters, Int(4 * value)))
    end
    total = _climb(law, n, reported, lowest, none)
    isnan(total) && return total
    return isfinite(total) ? total : _no_score(law, none)
end

# The ends of a law can carry a derivative, so they are read as plain numbers.
function _lowest(law)
    lowest = primal(minimum(law))
    isfinite(lowest) || _throw_no_lowest(law)
    isinteger(lowest) || _throw_not_whole(law)
    return Int(lowest)
end

function _climb(law, n, reported, lowest, none)
    final = last(reported)
    top = fld(final.fourfold, 4)
    top >= lowest || return oftype(none, -Inf)
    impossible = oftype(none, -Inf)
    log_factorial = cumsum([0.0; log.(1:n)])
    # The log chance of `m` people so far, at `m + 1`, up to a factor that is
    # put in at the end.
    sofar = fill(impossible, n + 1)
    sofar[1] = none
    # For a quantile between two people, the log chance that the lower one, and
    # nobody after them so far, has each value.
    split = [fill(impossible, max(top - lowest + 1, 0)) for _ in reported]
    total = impossible
    held = 0.0
    for value in lowest:top
        log_mass = _log_chance(law, value)
        held += exp(primal(log_mass))
        total = _add_value!(
            sofar, split, law, n, reported, value, lowest, log_mass,
            log_factorial, total
        )
    end
    above = logccdf_ad_safe(law, top)
    _whole(held, above, law, none) || return oftype(none, NaN)
    final.quarters == 0 && return total + log_factorial[n + 1]
    # Only the upper person of the last quantile is left to place.
    people = n - final.rank
    likeliest = maximum(primal, last(split))
    value = top
    # This ends at the last value of a law, as nothing is left above it.
    while true
        value += 1
        lower = _lower(final, value)
        lower === nothing || lower >= lowest || break
        bound = likeliest + people * primal(above) - log_factorial[people + 1]
        bound > primal(total) - 45 || break
        log_mass = _log_chance(law, value)
        beyond = _log_less(above, log_mass)
        if lower !== nothing && _possible(log_mass)
            # Everyone left is at or above `value`, and one or more is at it.
            each = _log_less(people * above, people * beyond)
            total = _log_add(
                total, last(split)[lower - lowest + 1] + each -
                    log_factorial[people + 1]
            )
        end
        above = beyond
    end
    return total + log_factorial[n + 1]
end

# The log chance of one value. The `pdf` of an interval censored law is that of
# the interval a value is in, whichever of its values has it all, so its chance
# is the rise of the cdf there. Others keep their `pdf`, which is faster.
function _log_chance(law, value)
    _takes_between(law, value) || return logpdf_ad_safe(law, value)
    # Not the next number down, which these laws round up to `value`.
    before = value - 1.0e-6
    below = logcdf_ad_safe(law, before)
    larger, smaller = below < -log(2) ? (logcdf_ad_safe(law, value), below) :
        (logccdf_ad_safe(law, before), logccdf_ad_safe(law, value))
    return _log_less(larger, smaller)
end

# Whether the law takes values between whole numbers, as interval censored ones
# do. Their type cannot be asked for: it is a `DiscreteUnivariateDistribution`,
# as a Poisson is, and its own name is in a package that this one does not load.
_takes_between(law, value) =
    insupport(law, value - 0.5) || insupport(law, value + 0.5)
# A mixture says that it does not, whatever it is made of.
_takes_between(law::UnivariateMixture, value) =
    any(part -> _takes_between(part, value), components(law))
_takes_between(law::Truncated, value) = _takes_between(law.untruncated, value)

# Whether whole numbers hold all of the law: `held` is their chance up to some
# value and `above` the log chance beyond it. It stops if they do not. In a
# forward pass a value equal to a bound of the law can fall on the wrong side of
# it, and the NaN that `false` leads to makes the rule take each input on its
# own.
function _whole(held, above, law, none)
    abs(held + exp(primal(above)) - 1) > 1.0e-6 || return true
    none isa AbstractFloat && _throw_not_whole(law)
    return false
end

# Add the people whose value is `value`, and return `total` with the chance of
# the studies that are complete with them.
function _add_value!(
        sofar, split, law, n, reported, value, lowest, log_mass, log_factorial,
        total
    )
    # The numbers of people before (`from`) and after (`to`) that can agree with
    # the quantiles below this value, at it and above it.
    first_from, last_from, first_to, last_to = 0, n, 0, n
    at_one = false
    for r in reported
        if r.fourfold < 4 * value
            first_from = r.rank
        elseif r.fourfold == 4 * value
            at_one = true
            last_from = min(last_from, r.rank - 1)
            first_to = r.rank + (r.quarters > 0)
        else
            last_to = min(last_to, r.quarters > 0 ? r.rank : r.rank - 1)
        end
    end
    complete = last(reported).fourfold == 4 * value
    after = complete ? logccdf_ad_safe(law, value) : zero(log_mass)
    for to in last_to:-1:max(first_to, first_from + 1)
        # Nobody has this value, unless a quantile says that someone does.
        chance = at_one ? oftype(total, -Inf) : sofar[to + 1]
        ending = findfirst(
            r -> r.quarters > 0 && r.rank == to && r.fourfold > 4 * value,
            reported
        )
        ending === nothing || (chance = oftype(total, -Inf))
        if _possible(log_mass)
            for from in first_from:min(to - 1, last_from)
                before = _before(sofar, split, reported, from, value, lowest)
                _possible(before) || continue
                chance = _log_add(
                    chance, before + (to - from) * log_mass -
                        log_factorial[to - from + 1]
                )
            end
        end
        if complete
            to == n || (chance += (n - to) * after)
            total = _log_add(total, chance - log_factorial[n - to + 1])
        elseif ending === nothing
            sofar[to + 1] = chance
        else
            split[ending][value - lowest + 1] = chance
        end
    end
    return total
end

# The log chance of `from` people below `value`. If a quantile lies between
# them and the next person, who is at `value`, the last of them has the one
# value that gives what was reported.
function _before(sofar, split, reported, from, value, lowest)
    for (i, r) in enumerate(reported)
        r.quarters > 0 && r.rank == from && r.fourfold < 4 * value || continue
        lower = _lower(r, value)
        (lower === nothing || lower < lowest) && return oftype(sofar[1], -Inf)
        return split[i][lower - lowest + 1]
    end
    return sofar[from + 1]
end

# The value of the lower person of a quantile, if the upper one has `upper`.
function _lower(r, upper)
    lower, rest = fldmod(r.fourfold - r.quarters * upper, 4 - r.quarters)
    return rest == 0 ? lower : nothing
end

# A forward pass compares the derivatives of two equal numbers, by which one
# `-Inf` is above another, so only their values are compared.
_possible(log_chance) = primal(log_chance) > -Inf

# `log(exp(a) + exp(b))` and `log(exp(a) - exp(b))`, where either can be `-Inf`.
function _log_add(a, b)
    larger, smaller = primal(a) > primal(b) ? (a, b) : (b, a)
    _possible(smaller) || return larger
    return larger + log1p(exp(smaller - larger))
end
function _log_less(a, b)
    _possible(b) || return a
    return primal(a) > primal(b) ? a + log(-expm1(b - a)) : oftype(a, -Inf)
end

@noinline function _throw_not_whole(law)
    throw(
        ArgumentError(
            "quantiles are scored for laws on whole numbers, and this " *
                "$(nameof(typeof(law))) can take other values; change the " *
                "unit, such as from days to hours, so that they are whole"
        )
    )
end

@noinline function _throw_no_lowest(law)
    throw(
        ArgumentError(
            "a $(nameof(typeof(law))) has no lowest value, so its quantiles " *
                "cannot be scored; score the mean and sd, with " *
                "`(; study.mean, study.sd)`"
        )
    )
end
