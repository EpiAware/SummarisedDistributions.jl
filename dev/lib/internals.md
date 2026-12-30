# Internal Documentation

Documentation for `SummarisedDistributions`'s internal interface.

## Contents
- [Internal Documentation](internals#Internal-Documentation)
    - [Contents](internals#contents)
    - [Index](internals#index)
    - [Internal API](internals#Internal-API)

## Index
- [`Base.rand`](#Base.rand-Tuple{Random.AbstractRNG,%20SummarisedDistributions.Summarised})
- [`Distributions.logpdf`](#Distributions.logpdf-Tuple{SummarisedDistributions.Summarised,%20Any})
- [`SummarisedDistributions._check_people`](#SummarisedDistributions._check_people)
- [`SummarisedDistributions._check_reported`](#SummarisedDistributions._check_reported)
- [`SummarisedDistributions._quantiles`](#SummarisedDistributions._quantiles)
- [`SummarisedDistributions._reported`](#SummarisedDistributions._reported)
- [`SummarisedDistributions._study`](#SummarisedDistributions._study)

## Internal API

SummarisedDistributions._check_people

```julia
_check_people(n::Integer)

```

Stop unless every number of people is a whole number of at least 2.

SummarisedDistributions._check_reported

```julia
_check_reported(laws, n, means, sds, q25s, medians, q75s)

```

Stop at a study that cannot be scored whatever the parameters are, and say which it is.

SummarisedDistributions._quantiles

```julia
_quantiles(
    law::Distributions.Distribution{Distributions.Univariate, Distributions.Continuous},
    n,
    q25,
    median,
    q75
) -> Any

```

The score of the quantiles that one study reports, for a law that is not on whole numbers.

The quantile at $p$ is at position $h = 1 + (n - 1)p$, with the values in order. With $x_j$ the quantile at position $h_j$, and $h_0 = 0$, the score is the log of

$$\Gamma(n + 1) \prod_j f(x_j) \prod_j \frac{\left(F(x_j) - F(x_{j-1})\right)^{h_j - h_{j-1} - 1}}{\Gamma(h_j - h_{j-1})},$$

where the second product also has the people above the last quantile. Where each position is that of a person, this is the density of `JointOrderStatistics`. Between two people it is the same formula at the position itself. Taking the nearest person puts estimates off in the same direction for every study of the same size, and pooling studies does not average that out.

```julia
_quantiles(
    law::Distributions.Distribution{Distributions.Univariate, Distributions.Discrete},
    n,
    q25,
    median,
    q75
) -> Any

```

The log chance of the quantiles that one study reports, for a law on whole numbers.

It goes up through the values a person can have, and keeps the log chance of each number of people so far. At each value some more people are added, in any number that agrees with what was reported. A quantile between two people can come from several pairs of values, such as a median of 3 from 3 and 3 or from 2 and 4, and all of them count.

A gradient goes forward through it with the law, as strict Enzyme cannot go back.

SummarisedDistributions._reported

```julia
_reported(
    n,
    study,
    name
) -> Union{Nothing, Tuple{Any}, AbstractVector}

```

The values reported under `name`, one for each study, or `nothing` where there are none.

SummarisedDistributions._study

```julia
_study(
    law,
    location,
    shape,
    n,
    reported_mean,
    reported_sd
) -> Any

```

The score of one study, as that of the mean times that of the sd given the mean.

With $u = \sqrt{n}\,(\text{mean} - \mu) / \sigma$ and $w = 2\sqrt{n}\,(\text{sd} - \sigma) / \sigma$, the joint normal is $u \sim \operatorname{Normal}(0, 1)$ and $w \mid u \sim \operatorname{Normal}(\gamma u, \sqrt{q - \gamma^2})$. Without a mean, $w \sim \operatorname{Normal}(0, \sqrt{q})$.

Distributions.logpdf

```julia
logpdf(s::SummarisedDistributions.Summarised, study) -> Any

```

Score what a study, or each study in a table, reports.

With $\mu$, $\sigma$, $\gamma$ and $k$ the mean, sd, skewness and kurtosis of the law ($k = 3$ for a normal), a study of $n$ people reports

$$\begin{aligned}
\text{mean} &\sim \operatorname{Normal}\left(\mu,\; \frac{\sigma}{\sqrt{n}}\right), \\
\text{sd} &\sim \operatorname{Normal}\left(\sigma,\; \sigma \sqrt{\frac{q}{4n}}\right),
\quad q = k - \frac{n - 3}{n - 1}.
\end{aligned}$$

The two are jointly normal with correlation $\gamma / \sqrt{q}$, as a skewed law gives a high mean and a high sd together. These hold for large $n$, and need a larger $n$ the more skewed the law is.

A median and quartiles need no large $n$. Each is a quantile at $p$, at position $1 + (n - 1)p$ with the values in order. That is the default in Julia and in R, and other software can differ for a small $n$.

For a law on whole numbers, such as a count or a delay recorded in days, weeks or months, the score is the exact log chance of what was reported. Where the position is between two people, every pair of values that gives the reported one counts.

For other laws, the score is the density of the quantiles at those positions. It is that of `JointOrderStatistics` from Distributions.jl where each is the value of a person, and the same formula at a position between two. In simulations of 6 to 40 people, estimates from many studies were off by at most a tenth of the error of one study.

A mean and sd cannot be scored with quantiles from the same study, as they are not independent. Give the ones that say most about the law, and `missing` for the others. Quantiles are the only option for a law without a mean and variance in Distributions.jl, such as a truncated log normal, gamma, Weibull, negative binomial or Poisson.

The spread of a log normal is hard to learn from a mean and an sd unless thousands of people are behind them. A few long values set its sd, so a much wider law can give the same one. Give the spread a prior, or use quantiles. With fewer than 100 people, expect intervals for it that are somewhat too narrow.

The mean and sd are scored as in the [epidist](https://epidist.epinowcast.org/) R package, by Adam Howes, Sang Woo Park and Sam Abbott, with Sebastian Funk.

**Arguments**
- `s`: from [`summarised`](/lib/public#SummarisedDistributions.summarised).

- `study`: what was reported, by name, such as `(mean = 3.2, sd = 1.7)`. Other names are ignored, such as `n` or `author`, and so is a value of `missing`. A common name for one of the five, such as `std` or `Q1`, stops with an error if the right one is not there. For a table of studies, give a vector for each name, as a named tuple or a data frame.

**Returns**

The log density, summed over the studies.

It is `-Inf` for a value that the law cannot give at these parameters. It is also `-Inf` for a law with no spread, and for one without a finite moment that the score needs, such as the sd of a `TDist(3)`. The gradient can be NaN there. A value that no parameters could give is an error that names the study, such as a median of 2.3 from whole numbers, or two equal quartiles from a law that is not on whole numbers. A parameter that is NaN gives NaN.

**Examples**

```julia
julia> using SummarisedDistributions, Distributions

julia> law = Gamma(2.0, 1.5);

julia> logpdf(summarised(law; n = 40), (; mean = 3.2)) ≈
           logpdf(Normal(mean(law), std(law) / sqrt(40)), 3.2)
true

julia> logpdf(summarised(law; n = 40), (; mean = -1.0))
-Inf

julia> quartiles = (q25 = 1.6, median = 2.5, q75 = 4.1);

julia> logpdf(summarised(law; n = 41), quartiles) ≈
           logpdf(JointOrderStatistics(law, 41, [11, 21, 31]), [1.6, 2.5, 4.1])
true
```

For whole numbers it is a chance. Of 3 people with values of 0 or 1, the median is 1 if 2 or 3 of them have a 1.

```julia
julia> using SummarisedDistributions, Distributions

julia> chance = exp(logpdf(summarised(Bernoulli(0.4); n = 3), (; median = 1)));

julia> chance ≈ 3 * 0.4^2 * 0.6 + 0.4^3
true
```

**See also**
- [`summarised`](/lib/public#SummarisedDistributions.summarised): build `s`, and what it assumes.

Base.rand

```julia
rand(
    rng::Random.AbstractRNG,
    s::SummarisedDistributions.Summarised
) -> NamedTuple{(:mean, :sd, :median, :q25, :q75), <:NTuple{5, Any}}

```

Draw what each study reports: its mean, sd, median and quartiles.

It draws a value for each person from the law and summarises them, so it makes no use of a normal approximation. Quantiles are those of `quantile` in Statistics, which is also the default in R.

**Arguments**
- `rng`: the random number generator, or none for the default.

- `s`: from [`summarised`](/lib/public#SummarisedDistributions.summarised).

**Returns**

A named tuple of `mean`, `sd`, `median`, `q25` and `q75`. For a table of studies, each is a vector with a value for each study.

**Examples**

```julia
julia> using SummarisedDistributions, Distributions, Random

julia> studies = summarised(Poisson(2.0); n = [40, 80, 20]);

julia> drawn = rand(Xoshiro(1), studies);

julia> keys(drawn)
(:mean, :sd, :median, :q25, :q75)

julia> length(drawn.mean)
3
```

**See also**
- `logpdf(s, study)`: score what was reported.
