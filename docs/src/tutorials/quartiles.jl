# # [Quartiles, or a mean and an sd?](@id quartiles)
#
# Some studies report a median and quartiles, and others a mean and a standard
# deviation.
# This tutorial scores each from the same people, to show how much they say
# about a delay with a long tail.

using SummarisedDistributions, Distributions
using AlgebraOfGraphics, CairoMakie, DataFramesMeta

# Besides SummarisedDistributions, this page loads Distributions, and
# AlgebraOfGraphics, CairoMakie and DataFramesMeta for the plots.
# [Set up](@ref setup) shows how to get them.

# ## One study, reported in two ways
#
# A study of 400 people has just the summaries to expect when a delay is log
# normal, with a median of 3 days and a spread of 0.5.

law = LogNormal(log(3.0), 0.5)
quartiles = (
    q25 = quantile(law, 0.25), median = median(law), q75 = quantile(law, 0.75),
)
mean_sd = (mean = mean(law), sd = std(law))
map(x -> round(x; digits = 1), merge(quartiles, mean_sd))

# ## What each says about the spread
#
# `best_score` tries many medians for a given spread, and keeps the best score.

function best_score(spread, reported)
    return maximum(0.5:0.02:8.0) do m
        logpdf(summarised(LogNormal(log(m), spread); n = 400), reported)
    end
end

spreads = 0.2:0.01:1.4
scores = DataFrame(
    [
        (; spread, reported, score = best_score(spread, values))
            for spread in spreads for (reported, values) in
            ("Median and quartiles" => quartiles, "Mean and sd" => mean_sd)
    ]
)
below_best = @transform(
    groupby(scores, :reported), :score = :score .- maximum(:score)
)
draw(
    data(@subset(below_best, :score .> -8)) *
        mapping(:spread, :score; color = :reported => "Reported") *
        visual(Lines, linewidth = 2) +
        data((; spread = [0.5])) * mapping(:spread) *
        visual(VLines, linestyle = :dash);
    axis = (
        xlabel = "Spread of the log normal", ylabel = "Score below the best",
    ),
    legend = (position = :bottom,)
)

# Both are best at the true spread, the dashed line, and equally sharp around
# it.
# Far above it they part: quartiles rule those spreads out, but the mean and sd
# have a second, lower peak at more than twice the true spread.
# A much wider law also predicts a far less certain sd, so the reported one does
# not look so odd.
#
# So when a study gives both kinds, score the quartiles for a delay with a long
# tail.
# With only a mean and an sd, give the spread a prior that rules out very wide
# laws.
#
# Quartiles are the only option for some laws.
# Distributions.jl has no mean for a log normal, gamma or Weibull that is cut
# with `truncated`, so only quartiles can be scored for those.
