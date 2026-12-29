@doc raw"""
The law of what a published study reports, such as a mean and a standard
deviation from `n` people, built from Distributions.jl objects.

# Examples

```julia
using SummarisedDistributions, Distributions
studies = summarised(LogNormal(1.0, 0.5); n = [40, 80])
logpdf(studies, (mean = [3.2, 2.9], sd = [1.7, missing]))
```
"""
module SummarisedDistributions

# Module-scope `using` and `import` statements live here, not in the
# included files.
import Base: rand
import Distributions: logpdf
using Distributions: ContinuousUnivariateDistribution,
    DiscreteUnivariateDistribution, Gamma, LogNormal, Poisson,
    Truncated, UnivariateDistribution, UnivariateMixture, components,
    insupport, kurtosis, params, skewness
using EpiAwareADTools: Constant, forward_differentiated, logccdf_ad_safe,
    logcdf_ad_safe, logpdf_ad_safe, primal, safe_partype
using PrecompileTools: @compile_workload, @setup_workload
using Random: AbstractRNG, Xoshiro, default_rng
using SpecialFunctions: loggamma
using Statistics: mean, quantile, std, var
using DocStringExtensions: @template, DOCSTRING, EXPORTS, IMPORTS,
    TYPEDEF, TYPEDFIELDS, TYPEDSIGNATURES

# Register the standard EpiAware docstring conventions before any
# docstrings are defined (see src/docstrings.jl).
include("docstrings.jl")

export summarised
public Summarised

include("summarised.jl")
include("score.jl")
include("moments.jl")
include("quantiles.jl")
include("count_quantiles.jl")
include("rand.jl")
include("precompile.jl")

end # module SummarisedDistributions
