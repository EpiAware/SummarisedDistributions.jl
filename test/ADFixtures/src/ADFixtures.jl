# PACKAGE-OWNED — scaffold writes this once and never overwrites it.
#
# AD-fixture registry implementing the EpiAwarePackageTools `ADRegistry`
# contract: scenarios (each with a ForwardDiff reference), a backend list,
# and broken/skip bookkeeping, consumed by the shared harness
# (`test/ad/setup.jl`).
module ADFixtures

using ADTypes: AutoForwardDiff, AutoReverseDiff, AutoEnzyme, AutoMooncake,
    AutoMooncakeForward
using DifferentiationInterface: DifferentiationInterface, Constant
import DifferentiationInterfaceTest as DIT
import ForwardDiff, ReverseDiff, Enzyme, Mooncake
using CensoredDistributions: double_interval_censored
using Distributions: DiscreteNonParametric, Gamma, LogNormal, MixtureModel,
    NegativeBinomial, Poisson, TDist, Uniform, Weibull, logpdf
using EpiAwareADTools: truncated_ad_safe
using SummarisedDistributions: summarised

export scenarios, backends, broken_scenario_names,
    backend_broken_scenarios, backend_skip_scenarios, reference_skip_scenarios

# ForwardDiff reference gradient for a scenario function.
function _reference(f, θ, contexts)
    return DifferentiationInterface.gradient(
        f, AutoForwardDiff(), θ, contexts...
    )
end

const PEOPLE = [40, 80, 25, 60]
# Studies that give both, a mean alone, an sd alone and neither.
const TABLE = (
    mean = [3.2, 2.9, missing, missing], sd = [1.7, missing, 2.1, missing],
)

_mean(θ, m) = logpdf(
    summarised(LogNormal(θ[1], exp(θ[2])); n = 40), (; mean = m)
)
_sd(θ, s) = logpdf(
    summarised(Gamma(exp(θ[1]), exp(θ[2])); n = 40), (; sd = s)
)
_both(θ, m, s) = logpdf(
    summarised(LogNormal(θ[1], exp(θ[2])); n = 40), (mean = m, sd = s)
)
function _counts(θ, m, s)
    law = NegativeBinomial(exp(θ[1]), 1 / (1 + exp(-θ[2])))
    return logpdf(summarised(law; n = PEOPLE), (mean = m, sd = s))
end
_spread_alone(θ, m, s) = logpdf(
    summarised(LogNormal(1.0, exp(θ[1])); n = PEOPLE), (mean = m, sd = s)
)
_gaps(θ) = logpdf(summarised(LogNormal(θ[1], exp(θ[2])); n = PEOPLE), TABLE)

const QUARTILES = (
    q25 = [2.0, missing, 1.8, missing], median = [2.9, 2.7, missing, missing],
    q75 = [4.1, missing, 3.9, missing],
)

_quartiles(θ, low, mid, high) = logpdf(
    summarised(LogNormal(θ[1], exp(θ[2])); n = 40),
    (q25 = low, median = mid, q75 = high)
)
_quartile_table(θ) = logpdf(
    summarised(Gamma(exp(θ[1]), exp(θ[2])); n = PEOPLE), QUARTILES
)
_shape_alone(θ) = logpdf(
    summarised(Weibull(exp(θ[1]), 3.0); n = PEOPLE), QUARTILES
)
# A compiled ReverseDiff tape cannot replay a law cut with `truncated`.
function _cut(θ)
    law = truncated_ad_safe(LogNormal(θ[1], exp(θ[2])); upper = 9.0)
    return logpdf(summarised(law; n = PEOPLE), QUARTILES)
end

# Studies that differ in what they report.
const MIXED = (
    mean = [3.2, missing, missing, 3.0], sd = [1.7, missing, missing, missing],
    q25 = [missing, 2.0, missing, missing],
    median = [missing, 2.9, 2.7, missing],
    q75 = [missing, 4.1, missing, missing],
)

# Counts and whole days, where quantiles fall on people and between them.
const WHOLE = (
    q25 = [1.0, missing, 1.0, missing], median = [2.0, 2.5, missing, missing],
    q75 = [4.75, missing, 3.0, missing],
)
_count_quartiles(θ) = logpdf(
    summarised(
        NegativeBinomial(exp(θ[1]), 1 / (1 + exp(-θ[2]))); n = PEOPLE
    ), WHOLE
)
_few_people(θ, low, mid, high) = logpdf(
    summarised(Poisson(exp(θ[1])); n = 10),
    (q25 = low, median = mid, q75 = high)
)
# So far apart that most ways to give them have no chance.
_far_apart(θ) = logpdf(
    summarised(Poisson(exp(θ[1])); n = 6), (median = 0.0, q75 = 6.0)
)
function _count_mixture(θ)
    law = MixtureModel([Poisson(exp(θ[1])), Poisson(exp(θ[2]))], [0.4, 0.6])
    return logpdf(summarised(law; n = PEOPLE), WHOLE)
end
function _whole_days(θ)
    law = double_interval_censored(
        LogNormal(θ[1], exp(θ[2])), Uniform(0.0, 1.0); interval = 1.0
    )
    return logpdf(summarised(law; n = PEOPLE), WHOLE)
end
# A chance for each value, which the law holds in an array.
const FEW_PEOPLE = [10, 25]
const FEW = (q25 = [1.0, 1.0], median = [1.5, missing], q75 = [2.75, 3.0])
function _chances(θ)
    w = exp.(θ)
    law = DiscreteNonParametric(0:4, w ./ sum(w))
    return logpdf(summarised(law; n = FEW_PEOPLE), FEW)
end
function _cut_counts(θ)
    law = truncated_ad_safe(Poisson(exp(θ[1])); lower = 1, upper = 14)
    return logpdf(summarised(law; n = PEOPLE), WHOLE)
end
# Recorded in weeks, and cut where one starts.
function _weeks(θ)
    law = double_interval_censored(
        LogNormal(θ[1], exp(θ[2])), Uniform(0.0, 7.0); interval = 7, upper = 70
    )
    return logpdf(
        summarised(law; n = FEW_PEOPLE),
        (q25 = [8.75, 7.0], median = [14.0, 14.0], q75 = [21.0, 28.0])
    )
end
# A law for each study, with one that reports a mean and sd.
function _count_laws(θ)
    laws = [NegativeBinomial(exp(θ[1]), 1 / (1 + exp(-z))) for z in θ[2:end]]
    return logpdf(summarised(laws; n = PEOPLE), WHOLE) +
        logpdf(summarised(laws; n = PEOPLE), TABLE)
end

# Everything a model can estimate: a location for each study around a shared
# one, how far they vary, and a shared spread.
function _everything(θ)
    laws = [LogNormal(θ[1] + exp(θ[2]) * z, exp(θ[3])) for z in θ[4:end]]
    return logpdf(summarised(laws; n = PEOPLE), TABLE) +
        logpdf(summarised(laws; n = PEOPLE), MIXED) - sum(abs2, θ) / 2
end

@doc raw"""
Models that score `-Inf` at some parameters and not at others: a mean outside the law, moments that overflow, moments that are not defined, and quartiles outside the law.
"""
function impossible_scores()
    both = (mean = 3.2, sd = 1.7)
    outside(θ) = logpdf(
        summarised(Uniform(θ[1], θ[1] + exp(θ[2])); n = 40), both
    )
    overflows(θ) = logpdf(
        summarised(LogNormal(θ[1], exp(θ[2])); n = 40), both
    )
    undefined(θ) = logpdf(
        summarised(θ[1] + θ[2] * TDist(θ[3]); n = PEOPLE), TABLE
    )
    quartiles(θ) = logpdf(
        summarised(Uniform(θ[1], θ[1] + exp(θ[2])); n = PEOPLE), QUARTILES
    )
    return (
        (model = outside, impossible = [4.0, 0.5], possible = [0.5, 1.7]),
        (model = overflows, impossible = [1.0, 4.0], possible = [1.0, -0.7]),
        (
            model = undefined, impossible = [3.0, 1.0, 2.5],
            possible = [3.0, 1.0, 6.0],
        ),
        (model = quartiles, impossible = [2.5, 0.5], possible = [0.5, 1.7]),
    )
end

@doc raw"""
    scenarios(; with_reference = false, category = :marginal)

The AD gradient scenarios. Each is a `DIT.Scenario{:gradient, :out}` whose
`res1` carries a ForwardDiff reference when `with_reference = true`. What the
studies report is given as `Constant` contexts, or held outside the model.
"""
function scenarios(; with_reference::Bool = false, category::Symbol = :marginal)
    out = DIT.Scenario{:gradient, :out}[]
    category === :marginal || return out
    means = (Constant([2.3, 1.9, 2.6, 2.0]), Constant([3.1, 2.2, 3.5, 2.8]))
    for (name, f, θ, contexts) in (
            ("mean", _mean, [1.0, -0.7], (Constant(3.2),)),
            ("sd", _sd, [0.7, 0.4], (Constant(1.7),)),
            (
                "mean and sd", _both, [1.0, -0.7],
                (Constant(3.2), Constant(1.7)),
            ),
            ("counts", _counts, [0.1, -0.5], means),
            ("spread alone", _spread_alone, [-0.7], means),
            ("table with gaps", _gaps, [1.0, -0.7], ()),
            (
                "quartiles", _quartiles, [1.0, -0.7],
                (Constant(2.0), Constant(2.9), Constant(4.1)),
            ),
            ("table of quartiles", _quartile_table, [0.7, 0.4], ()),
            ("shape alone from quartiles", _shape_alone, [0.4], ()),
            ("quartiles of a cut law", _cut, [1.0, -0.7], ()),
            ("quartiles of counts", _count_quartiles, [0.1, -1.0], ()),
            (
                "quartiles of few counts", _few_people, [1.6],
                (Constant(3.25), Constant(5.0), Constant(6.75)),
            ),
            ("quartiles of counts far apart", _far_apart, [1.0], ()),
            ("quartiles of a mixture", _count_mixture, [0.4, 1.2], ()),
            ("quartiles in whole days", _whole_days, [0.8, -0.4], ()),
            ("quartiles in weeks", _weeks, [2.5, -0.5], ()),
            (
                "quartiles from a chance for each value", _chances,
                [0.1, 0.3, 0.2, -0.2, -0.5], (),
            ),
            ("quartiles of cut counts", _cut_counts, [1.2], ()),
            (
                "a law for each study of counts", _count_laws,
                [0.1, -1.0, -0.6, -1.2, -0.8], (),
            ),
            (
                "every parameter at once", _everything,
                [1.0, -1.2, -0.7, 0.3, -0.4, 0.1, 0.8], (),
            ),
        )
        push!(
            out,
            DIT.Scenario{:gradient, :out}(
                f, θ, contexts...; name,
                res1 = with_reference ? _reference(f, θ, contexts) : nothing
            )
        )
    end
    return out
end

@doc raw"""
    backends()

The AD backends to test, as `(; name, backend)` named tuples. Seeded to match
every backend `test/ad/scenarios.jl` emits a testitem for, so a fresh package
passes its AD suite out of the box; trim to the subset the package actually
supports.
"""
function backends()
    return [
        (name = "ForwardDiff", backend = AutoForwardDiff()),
        (
            name = "ReverseDiff (tape)",
            backend = AutoReverseDiff(compile = false),
        ),
        (
            name = "ReverseDiff (compiled)",
            backend = AutoReverseDiff(compile = true),
        ),
        (name = "Enzyme forward", backend = AutoEnzyme(mode = Enzyme.Forward)),
        (name = "Enzyme reverse", backend = AutoEnzyme(mode = Enzyme.Reverse)),
        (name = "Mooncake reverse", backend = AutoMooncake(config = nothing)),
        (name = "Mooncake forward", backend = AutoMooncakeForward()),
    ]
end

@doc raw"""
Scenarios broken on every backend, as `name => reason`.

Every entry states its cause, and a scenario that starts passing fails the
suite until it is removed from here.
"""
broken_scenario_names() = Dict{String, String}()

@doc raw"""
Per-backend broken scenarios, as `backend => Dict(scenario => reason)`, for
example `Dict("Enzyme reverse" => Dict("AR" => "needs runtime activity"))`.
"""
backend_broken_scenarios() = Dict{String, Dict{String, String}}()

@doc raw"""
Per-backend scenarios too unstable to run at all, in the same shape, with the
reason each cannot run.
"""
backend_skip_scenarios() = Dict{String, Dict{String, String}}()

# Optional, so it is not defined here: define `benchmark_scenario_names()` in
# this module to return the scenario names the docs benchmark page measures,
# when the full registry makes that build too slow. The managed page reads it
# when it exists.

@doc raw"""
Scenarios whose ForwardDiff reference is not cross-checked against finite
differences (non-smooth ones), as `name => reason`.
"""
reference_skip_scenarios() = Dict{String, String}()

end # module ADFixtures
