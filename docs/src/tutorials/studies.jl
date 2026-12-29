# # [Estimating a delay from published studies](@id studies)
#
# Published studies often give the mean and standard deviation of a delay, and
# not the delay of each person.
# This tutorial estimates the delay from a table of them.

using SummarisedDistributions, Distributions, Random
using DistributionsInference, Wren, ForwardDiff
using DistributionsInference: from_inference, to_wren
using AlgebraOfGraphics, CairoMakie, DataFramesMeta

# Besides SummarisedDistributions, this page loads:
#
# - Distributions, for the delays.
# - DistributionsInference, Wren and ForwardDiff, to fit them.
# - AlgebraOfGraphics, CairoMakie and DataFramesMeta, for the plots.
#
# [Set up](@ref setup) shows how to get them.

# ## A table of studies
#
# `rand` makes up what eight studies report, each of 25 to 200 people, when a
# delay has a median of 3 days.
# Two of them give no standard deviation.

law = LogNormal(log(3.0), 0.5)
people = [40, 80, 25, 200, 60, 35, 120, 50]
drawn = rand(Xoshiro(1), summarised(law; n = people))

studies = DataFrame(
    study = string.("Study ", 1:8), n = people, mean = drawn.mean,
    sd = allowmissing(drawn.sd)
)
studies.sd[[3, 6]] .= missing
draw(
    data(studies) * mapping(:mean, :study; markersize = :n => "People") *
        visual(Scatter) +
        data((; mean = [mean(law)])) * mapping(:mean) *
        visual(VLines, linestyle = :dash),
    scales(MarkerSize = (; sizerange = (8, 24)));
    axis = (xlabel = "Reported mean (days)", ylabel = "")
)

# The reported means lie around the true one, the dashed line.
# The largest study is close to it, and the two furthest away are small.

# ## Fit the delay
#
# `with_priors` marks what to estimate, and `loglik` says how to score the table
# under a delay.
# The spread of a log normal needs a prior that rules out very large values, as
# a mean and an sd say little against them.

prior = with_priors(
    LogNormal(1.0, 0.5);
    mu = Normal(1.0, 0.5), sigma = LogNormal(-0.7, 0.4)
)
score(law, studies) = logpdf(summarised(law; n = studies.n), studies)
table = (; studies.n, studies.mean, studies.sd)
model = to_wren(prior, table; loglik = score)
chain = Wren.nuts(
    Xoshiro(1), model, 500, 1;
    adtype = Wren.AutoForwardDiff(), progress = false
);

# `from_inference` gives a delay for each draw.

ts = 0.0:0.1:12.0
fits = from_inference(prior, chain; each = true)
at = [pdf(fit, t) for t in ts, fit in fits]
band = DataFrame(
    t = ts, lower = quantile.(eachrow(at), 0.05),
    upper = quantile.(eachrow(at), 0.95)
)
draw(
    data(band) * mapping(:t, :lower, :upper) * visual(Band, alpha = 0.5) +
        data((t = ts, density = pdf.(law, ts))) * mapping(:t, :density) *
        visual(Lines, linestyle = :dash);
    axis = (xlabel = "Delay (days)", ylabel = "Density")
)

# The band holds 90% of the draws, and the dashed line is the delay the studies
# were made with.
# The table alone is enough to find its shape.
