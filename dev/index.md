# SummarisedDistributions.jl

Scores the summary statistics that published studies report.

## Why SummarisedDistributions?
- Studies often publish a mean and a standard deviation, or a median and quartiles, and not the value for each person.

- Say what one person's value follows and how many people a study had, and get the law of what the study reports.

- Score a mean, a standard deviation, a median or quartiles, and estimate a distribution from them.

- A study of 200 people counts for more than one of 20, as it should.

- Studies can report different things, and gaps are left out.

- The score goes into your own model, as gradients work with the main automatic differentiation packages.

## Installation

```julia
using Pkg
Pkg.add("SummarisedDistributions")
```

## Getting started

The example below also uses Distributions, AlgebraOfGraphics and CairoMakie.

Three studies report an incubation period, in days, and the second gives no standard deviation.

```julia
using SummarisedDistributions, Distributions

studies = summarised(LogNormal(1.0, 0.5); n = [40, 80, 25])
reported = (mean = [3.4, 3.0, 3.5], sd = [1.8, missing, 2.0])
logpdf(studies, reported)
```

```ansi
0.06059524152171736
```

`summarised` takes the law of one person's incubation period and the number of people in each study. `logpdf` scores what they reported under that law, and is higher for a law that agrees better with the studies. Here it is for a range of laws:

```julia
using AlgebraOfGraphics, CairoMakie

medians = 2.0:0.02:4.0
scores = [
    logpdf(summarised(LogNormal(log(m), 0.5); n = [40, 80, 25]), reported)
        for m in medians
]
draw(
    data((median = medians, score = scores)) * mapping(:median, :score) *
        visual(Lines);
    axis = (xlabel = "Median incubation period (days)", ylabel = "Score")
)
```

![](geqmxjl.png){width=600px height=450px}

The studies agree best with a median of about 2.8 days, and rule out one of 2 or 4. Their means are higher, as a few people have long incubation periods.

A median and quartiles go in by name too, as `median`, `q25` and `q75`:

```julia
study = summarised(LogNormal(1.0, 0.5); n = 60)
logpdf(study, (q25 = 2.0, median = 2.8, q75 = 3.9))
```

```ansi
1.8544187338323326
```

For counts, or delays in whole days, use a law on whole numbers. Its median and quartiles are then scored exactly, however few people there are.

`reported` can be any table with columns by these names, such as a data frame. Studies in one table can report different things, with `missing` for what they leave out. If the studies differ, give a vector with a law for each. `rand` draws what studies like these would report.

The [tutorials](/tutorials/index#tutorials) fit a delay to a table of studies, and compare quartiles with a mean and standard deviation.

## What it assumes
- The people in a study are independent, and all follow the law.

- The standard deviation is of the people, and not the standard error of the mean.

- Studies are large enough for a mean and a standard deviation to be close to normal. The more skewed the law, the more people that takes.

- Medians and quartiles are interpolated between people as Julia and R do by default.

## Related packages
- [epidist](https://epidist.epinowcast.org/) is the R package, by Adam Howes, Sang Woo Park and Sam Abbott, with Sebastian Funk, whose model for published estimates this follows.

- [DistributionsInference.jl](https://distributionsinference.epiaware.org/dev/) fits a distribution, with the score from here as its likelihood.

- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/stable/) is for data with a row for each person, with events known only to the day.

## Where to learn more
- [GitHub Repository](https://github.com/EpiAware/SummarisedDistributions.jl)

## Contributing

We welcome contributions and new contributors! Please open an issue or pull request on [GitHub](https://github.com/EpiAware/SummarisedDistributions.jl). This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use SummarisedDistributions in your work, please cite it. Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/SummarisedDistributions.jl).

## Code of conduct

Please note that the SummarisedDistributions project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md). By contributing, you agree to abide by its terms.
