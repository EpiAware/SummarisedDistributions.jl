<!-- badges:start -->
| **Documentation** | **Build Status** | **Code Quality** | **License & DOI** | **Downloads** |
|:-----------------:|:----------------:|:----------------:|:-----------------:|:-------------:|
| [![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://summariseddistributions.epiaware.org/stable/) [![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://summariseddistributions.epiaware.org/dev/) | [![Test](https://github.com/EpiAware/SummarisedDistributions.jl/actions/workflows/test.yaml/badge.svg?branch=main)](https://github.com/EpiAware/SummarisedDistributions.jl/actions/workflows/test.yaml) [![codecov](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl/graph/badge.svg)](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl) [![AD](https://github.com/EpiAware/SummarisedDistributions.jl/actions/workflows/ad.yaml/badge.svg?branch=main)](https://github.com/EpiAware/SummarisedDistributions.jl/actions/workflows/ad.yaml) | [![code style: runic](https://img.shields.io/badge/code_style-%E1%9A%B1%E1%9A%A2%E1%9A%BE%E1%9B%81%E1%9A%B2-black)](https://github.com/fredrikekre/Runic.jl) [![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl) [![JET](https://img.shields.io/badge/%E2%9C%88%EF%B8%8F%20tested%20with%20-%20JET.jl%20-%20red)](https://github.com/aviatesk/JET.jl) | [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT) | [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Ftotal_downloads%2FSummarisedDistributions&query=total_requests&label=Downloads)](https://juliapkgstats.com/pkg/SummarisedDistributions) [![Downloads](https://img.shields.io/badge/dynamic/json?url=http%3A%2F%2Fjuliapkgstats.com%2Fapi%2Fv1%2Fmonthly_downloads%2FSummarisedDistributions&query=total_requests&suffix=%2Fmonth&label=Downloads)](https://juliapkgstats.com/pkg/SummarisedDistributions) |

| ForwardDiff | ReverseDiff (tape) | ReverseDiff (compiled) | Enzyme forward | Enzyme reverse | Mooncake reverse | Mooncake forward |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| [![cov ForwardDiff](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl/graph/badge.svg?flag=ad-forwarddiff)](https://app.codecov.io/gh/EpiAware/SummarisedDistributions.jl?flags%5B0%5D=ad-forwarddiff) | [![cov ReverseDiff](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl/graph/badge.svg?flag=ad-reversediff)](https://app.codecov.io/gh/EpiAware/SummarisedDistributions.jl?flags%5B0%5D=ad-reversediff) | [![cov ReverseDiff compiled](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl/graph/badge.svg?flag=ad-reversediff-compiled)](https://app.codecov.io/gh/EpiAware/SummarisedDistributions.jl?flags%5B0%5D=ad-reversediff-compiled) | [![cov Enzyme forward](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl/graph/badge.svg?flag=ad-enzyme-forward)](https://app.codecov.io/gh/EpiAware/SummarisedDistributions.jl?flags%5B0%5D=ad-enzyme-forward) | [![cov Enzyme reverse](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl/graph/badge.svg?flag=ad-enzyme-reverse)](https://app.codecov.io/gh/EpiAware/SummarisedDistributions.jl?flags%5B0%5D=ad-enzyme-reverse) | [![cov Mooncake reverse](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl/graph/badge.svg?flag=ad-mooncake-reverse)](https://app.codecov.io/gh/EpiAware/SummarisedDistributions.jl?flags%5B0%5D=ad-mooncake-reverse) | [![cov Mooncake forward](https://codecov.io/gh/EpiAware/SummarisedDistributions.jl/graph/badge.svg?flag=ad-mooncake-forward)](https://app.codecov.io/gh/EpiAware/SummarisedDistributions.jl?flags%5B0%5D=ad-mooncake-forward) |
<!-- badges:end -->

# SummarisedDistributions.jl <picture><source media="(prefers-color-scheme: dark)" srcset="docs/src/assets/logo-dark.svg"><img src="docs/src/assets/logo.svg" width="150" alt="SummarisedDistributions logo" align="right"></picture>

Scores the means, standard deviations, medians and quartiles that published studies report, so that you can estimate a distribution from them.

## Why SummarisedDistributions?

- Studies often publish a mean and a standard deviation, or a median and quartiles, and not the value for each person.
- Say what one person's value follows and how many people a study had, and get the law of what the study reports.
- A study of 200 people counts for more than one of 20, as it should.
- Studies can report different things, and gaps are left out.
- The score goes into your own model, as gradients work with the main automatic differentiation packages.

## Installation

The example below also uses Distributions, and AlgebraOfGraphics and CairoMakie for the plot.
With Julia 1.13 or later:

```julia
using Pkg
Pkg.add(url = "https://github.com/EpiAware/SummarisedDistributions.jl")
Pkg.add(["Distributions", "AlgebraOfGraphics", "CairoMakie"])
```

With Julia 1.12, or to run the tutorials, clone the repository and use its docs environment, which has every package that the README and tutorials load:

```sh
git clone https://github.com/EpiAware/SummarisedDistributions.jl
cd SummarisedDistributions.jl
julia --project=docs -e 'using Pkg; Pkg.instantiate()'
julia --project=docs
```

## Getting started

Three studies report an incubation period, in days, and the second gives no standard deviation.

```julia
using SummarisedDistributions, Distributions

studies = summarised(LogNormal(1.0, 0.5); n = [40, 80, 25])
reported = (mean = [3.4, 3.0, 3.5], sd = [1.8, missing, 2.0])
logpdf(studies, reported)
```

`summarised` takes the law of one person's incubation period and the number of people in each study.
`logpdf` scores what they reported under that law, and is higher for a law that agrees better with the studies.
Here it is for a range of laws:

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

The studies agree best with a median of about 2.8 days, and rule out one of 2 or 4.
Their means are higher, as a few people have long incubation periods.

A median and quartiles go in by name too, as `median`, `q25` and `q75`:

```julia
study = summarised(LogNormal(1.0, 0.5); n = 60)
logpdf(study, (q25 = 2.0, median = 2.8, q75 = 3.9))
```

For counts, or delays in whole days, use a law on whole numbers.
Its median and quartiles are then scored exactly, however few people there are.

`reported` can be any table with columns by these names, such as a data frame.
Studies in one table can report different things, with `missing` for what they leave out.
If the studies differ, give a vector with a law for each.
`rand` draws what studies like these would report.

The [tutorials](https://summariseddistributions.epiaware.org/dev/tutorials/) fit a delay to a table of studies, and compare quartiles with a mean and standard deviation.

## What it assumes

- The people in a study are independent, and all follow the law.
- The standard deviation is of the people, and not the standard error of the mean.
- Studies are large enough for a mean and a standard deviation to be close to normal.
  The more skewed the law, the more people that takes.
- Medians and quartiles are interpolated between people as Julia and R do by default.

## Related packages

- [epidist](https://epidist.epinowcast.org/) is the R package, by Adam Howes, Sang Woo Park and Sam Abbott, with Sebastian Funk, whose model for published estimates this follows.
- [DistributionsInference.jl](https://distributionsinference.epiaware.org/dev/) fits a distribution, with the score from here as its likelihood.
- [CensoredDistributions.jl](https://censoreddistributions.epiaware.org/stable/) is for data with a row for each person, with events known only to the day.

## Where to learn more

- [GitHub Repository](https://github.com/EpiAware/SummarisedDistributions.jl)

<!-- standard-sections:start -->
<!-- MANAGED by EpiAwarePackageTools.scaffold — do not edit between the
     markers. These standard sections are re-rendered on every update;
     edit the package-owned sections outside them, or CITATION.cff. -->

## Contributing

We welcome contributions and new contributors!
Please open an issue or pull request on [GitHub](https://github.com/EpiAware/SummarisedDistributions.jl).
This package follows [ColPrac](https://github.com/SciML/ColPrac) and is formatted with [Runic](https://github.com/fredrikekre/Runic.jl).

## How to cite

If you use SummarisedDistributions in your work, please cite it.
Citation metadata lives in `CITATION.cff` in the repository root, which GitHub renders as a "Cite this repository" button on the [repository page](https://github.com/EpiAware/SummarisedDistributions.jl).

## Code of conduct

Please note that the SummarisedDistributions project is released with a [Contributor Code of Conduct](https://github.com/EpiAware/.github/blob/main/CODE_OF_CONDUCT.md).
By contributing, you agree to abide by its terms.
<!-- standard-sections:end -->
