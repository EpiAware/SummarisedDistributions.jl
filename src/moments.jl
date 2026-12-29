# The mean and the sd, scored from the moments of the law.

# The moments are worked out once. Those for the sd are left out when no study
# has one.
function _moments_total(law, n, means, sds)
    # The shape comes first, as its error is the clearer one.
    _all_missing(sds) &&
        return _total(law, _location(law), nothing, n, means, nothing)
    shape = _shape(law)
    return _total(law, _location(law), shape, n, means, sds)
end
function _total(law, location, shape, n, means, sds)
    total = zero(location.sd)
    for i in eachindex(n)
        total += _study(law, location, shape, n[i], _at(means, i), _at(sds, i))
    end
    return total
end

function _moments(law, n, mean, sd)
    ismissing(sd) && return _study(law, _location(law), nothing, n, mean, sd)
    shape = _shape(law)
    return _study(law, _location(law), shape, n, mean, sd)
end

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

const _ROOT_2PI = sqrt(2π)

# The ends of some laws are a whole number or `Inf`, so they are only compared.
_can_be(law, value) = minimum(law) <= value <= maximum(law)
